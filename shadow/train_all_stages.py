import torch
import torch.nn as nn
from torch.autograd import Variable
import os
import argparse
from datetime import datetime
from lib.polyp_segformer import PolypSegFormer
from utils.dataloader import get_loader, test_dataset
from utils.utils import clip_gradient, adjust_lr, AvgMeter
import torch.nn.functional as F
import numpy as np
import logging
import matplotlib.pyplot as plt
from dotenv import load_dotenv

load_dotenv()

BASE_PATH = os.getenv("BASE_PATH")

class LossWeighting(nn.Module):
    def __init__(self, n_losses=3, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.linear = nn.Linear(n_losses, 1, bias=False)
        with torch.no_grad():
            self.linear.weight.data.fill_(1.0 / n_losses)

    def forward(self, l1, l2, l3):
        losses = torch.stack([l1, l2, l3])
        W = self.linear.weight
        posW = F.softplus(W)
        posW = posW / (posW.sum(dim=1, keepdim=True) + self.eps)
        total = (posW.squeeze(0)[0] * l1 + posW.squeeze(0)[1] * l2 + posW.squeeze(0)[2] * l3)
        return total


def structure_loss(pred, mask):
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)

    return (wbce + wiou).mean()


def test(model, path, dataset):
    data_path = os.path.join(path, dataset)
    image_root = '{}/images/'.format(data_path)
    gt_root = '{}/masks/'.format(data_path)
    model.eval()
    
    # Check if folder exists
    if not os.path.exists(gt_root):
        return 0.0, 1.0 # Return poor scores if missing
        
    num1 = len(os.listdir(gt_root))
    test_loader = test_dataset(image_root, gt_root, 352)

    F_measure = 0.0
    MAE = 0.0
    
    # Beta^2 value often used in Salient Object / Polyp Detection to weigh precision over recall
    beta2 = 0.3 

    for i in range(num1):
        image, gt, name = test_loader.load_data()
        gt = np.asarray(gt, np.float32)
        gt /= (gt.max() + 1e-8)
        image = image.cuda()

        with torch.no_grad():
            res, res1, _, _ = model(image)

        # Eval uses sum of res and res1
        res = F.interpolate(res + res1, size=gt.shape, mode='bilinear', align_corners=False)
        res = res.sigmoid().data.cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)

        # ---- Mean Absolute Error (M) ----
        mae = np.mean(np.abs(res - gt))
        MAE += mae

        # ---- F-measure (F_beta) ----
        # Threshold the prediction to compute precision and recall
        pred_binary = (res >= 0.5).astype(np.float32)
        
        intersection = (pred_binary * gt).sum()
        precision = (intersection + 1e-8) / (pred_binary.sum() + 1e-8)
        recall = (intersection + 1e-8) / (gt.sum() + 1e-8)
        
        f_score = ((1 + beta2) * precision * recall) / (beta2 * precision + recall + 1e-8)
        F_measure += f_score

    return F_measure / num1, MAE / num1


def train_one_epoch(train_loader, model, optimizer, epoch, loss_weighter, opt):
    model.train()
    size_rates = [0.75, 1.0, 1.25]
    loss_record = AvgMeter()
    total_step = len(train_loader)

    for i, pack in enumerate(train_loader, start=1):
        # Expecting 4 items: images, gts, depths, sam_masks
        if len(pack) == 4:
            images, gts, depths, sam_masks = pack
        else:
            raise ValueError(f"Expected 4 items from dataloader, got {len(pack)}")

        images = images.cuda()
        gts = gts.cuda()
        depths = depths.cuda()
        sam_masks = sam_masks.cuda()

        for rate in size_rates:
            optimizer.zero_grad()
            trainsize = int(round(opt.trainsize * rate / 32) * 32)
            if rate != 1:
                images_r = F.interpolate(images, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                gts_r = F.interpolate(gts, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                depths_r = F.interpolate(depths, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                sam_r = F.interpolate(sam_masks, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
            else:
                images_r, gts_r, depths_r, sam_r = images, gts, depths, sam_masks

            # Run backbone once to obtain features
            images_with_depth = torch.cat([images_r, depths_r], dim=1)
            feats = model.backbone(images_with_depth)

            # Forward using precomputed backbone features
            out = model(images_r, features=feats, depth=depths_r, sam_mask=sam_r)

            if len(out) >= 4:
                P1, P2, z_seg, z_sam = out[0], out[1], out[2], out[3]
            else:
                P1, P2 = out[0], out[1]
                z_seg, z_sam = None, None

            loss_P1 = structure_loss(P1, gts_r)
            loss_P2 = structure_loss(P2, gts_r)

            if (z_seg is not None) and (z_sam is not None):
                Lguide = F.mse_loss(z_seg, z_sam, reduction='mean')
            else:
                Lguide = torch.tensor(0.0, device=loss_P1.device)

            loss = loss_weighter(loss_P1, loss_P2, Lguide)

            loss.backward()
            clip_gradient(optimizer, opt.clip)
            optimizer.step()

            if rate == 1:
                loss_record.update(loss_P2.item(), opt.batchsize)

        if i % 20 == 0 or i == total_step:
            print(f'Epoch [{epoch:03d}/{opt.epoch:03d}], Step [{i:04d}/{total_step:04d}], '
                  f'Loss: {loss_record.show():0.4f}, Guide: {Lguide.item():0.6f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, default=100, help='epoch number')
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
    parser.add_argument('--optimizer', type=str, default='AdamW', help='choosing optimizer AdamW or SGD')
    parser.add_argument('--batchsize', type=int, default=25, help='training batch size')
    parser.add_argument('--trainsize', type=int, default=352, help='training dataset size')
    parser.add_argument('--clip', type=float, default=0.5, help='gradient clipping margin')
    
    # Configured defaults for the requested directories
    parser.add_argument('--train_path_root', type=str, 
                        default='/home/pkc/MM/SAMEG-Polyp-Segmentation/dataset/Blur/',
                        help='root path to train datasets')
    parser.add_argument('--test_path', type=str, 
                        default='/home/pkc/MM/SAMEG-Polyp-Segmentation/dataset/Blur/', 
                        help='path to testing dataset')
    parser.add_argument('--save_root', type=str, 
                        default='/home/pkc/MM/SAMEG-Polyp-Segmentation/model_pth/PolypPVT_AllStages/DBD/',
                        help='Save path for all_stages gastronet mode')
    opt = parser.parse_args()

    # Dynamically find the datasets inside the provided directory
    if not os.path.exists(opt.train_path_root):
        raise FileNotFoundError(f"Training path {opt.train_path_root} does not exist.")
        
    TARGET_DATASETS = [d for d in os.listdir(opt.train_path_root) if os.path.isdir(os.path.join(opt.train_path_root, d))]
    
    if len(TARGET_DATASETS) == 0:
        raise ValueError(f"No dataset directories found in {opt.train_path_root}")

    # Track results
    final_report = {}

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("=" * 70)
    print("GASTRONET ALL-STAGES MODE TRAINING")
    print("Refines ALL 4 stages (stage1, stage2, stage3, stage4)")
    print("Maximum GastroNet refinement with highest computational cost")
    print(f"Metrics: F-measure, MAE")
    print(f"Datasets Found: {TARGET_DATASETS}")
    print("=" * 70)

    # --- OUTER LOOP: TRAIN ONE MODEL PER DATASET ---
    for train_ds_name in TARGET_DATASETS:
        print(f"\n{'=' * 10} Training Model on Dataset: {train_ds_name} {'=' * 10}")

        current_train_path = os.path.join(opt.train_path_root, train_ds_name)

        save_path = os.path.join(opt.save_root, train_ds_name)
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        # 2. Initialize FRESH Model & Optimizer
        # GASTRONET MODE: all_stages
        weights_path = os.path.join(os.path.dirname(__file__), "weights", "gastronet", "dinov2.pth")
        model = PolypSegFormer(
            use_gastronet=True, 
            freeze_gastronet=True,
            gastronet_weights=weights_path,
            gastronet_mode='all_stages' 
        ).to(device)
        
        print(f"✓ Model initialized with GastroNet mode: all_stages")
        print(f"  - Refines ALL 4 stages")
        print(f"  - Maximum domain-specific refinement")
        
        loss_weighter = LossWeighting().to(device)

        params = list(model.parameters()) + list(loss_weighter.parameters())
        if opt.optimizer == 'AdamW':
            optimizer = torch.optim.AdamW(params, opt.lr, weight_decay=1e-4)
        else:
            optimizer = torch.optim.SGD(params, opt.lr, weight_decay=1e-4, momentum=0.9)

        # 3. Load Data
        image_root = os.path.join(current_train_path, 'images')
        gt_root = os.path.join(current_train_path, 'masks')
        sam_root = os.path.join(current_train_path, 'sam_masks')
        depth_root = os.path.join(current_train_path, 'depths')

        train_loader = get_loader(
            image_root=image_root,
            gt_root=gt_root,
            sam_root=sam_root,
            depth_root=depth_root, 
            batchsize=opt.batchsize,
            trainsize=opt.trainsize,
            num_workers=2
        )

        # 4. Tracking Best Scores for THIS model (Higher F_Measure is better, Lower MAE is better)
        best_metrics = {ds: {'f_measure': 0.0, 'mae': 1.0, 'epoch': 0} for ds in TARGET_DATASETS}

        # --- INNER LOOP: EPOCHS ---
        for epoch in range(1, opt.epoch + 1):
            adjust_lr(optimizer, opt.lr, epoch, 0.1, 200)

            # Train
            train_one_epoch(train_loader, model, optimizer, epoch, loss_weighter, opt)

            # Test against ALL datasets
            print(f"--- Validating Model ({train_ds_name}) at Epoch {epoch} ---")
            
            # Cross-evaluating on all dynamically found datasets
            for test_ds in TARGET_DATASETS:  
                f_measure, mae = test(model, opt.test_path, test_ds)

                # Check if this is the best score for this specific test dataset
                if f_measure > best_metrics[test_ds]['f_measure']:
                    best_metrics[test_ds]['f_measure'] = f_measure
                    best_metrics[test_ds]['mae'] = mae
                    best_metrics[test_ds]['epoch'] = epoch

                    # Save checkpoint if it's the best on the exact dataset we trained on
                    if test_ds == train_ds_name:
                        torch.save(model.state_dict(), os.path.join(save_path, 'PolypPVT_best_self.pth'))

                print(f"  [{test_ds}] F-measure: {f_measure:.4f}, MAE: {mae:.4f}")

            # Save latest
            torch.save(model.state_dict(), os.path.join(save_path, f'latest_PolypPVT.pth'))

        # Store final bests for this model
        final_report[train_ds_name] = best_metrics
        print(f"Finished training model on {train_ds_name}.\n")

    # --- FINAL SUMMARY ---
    print("\n" + "=" * 65)
    print("FINAL RESULTS SUMMARY (Best F-measure achieved across epochs)")
    print("GASTRONET MODE: all_stages")
    print("=" * 65)

    headers = ["Model(Train)", "TestSet", "Best F-measure", "Best MAE", "At Epoch"]
    print(f"{headers[0]:<20} {headers[1]:<20} {headers[2]:<15} {headers[3]:<10} {headers[4]:<10}")

    for model_name, metrics in final_report.items():
        for test_name, scores in metrics.items():
            if scores['f_measure'] > 0:  
                print(
                    f"{model_name:<20} {test_name:<20} {scores['f_measure']:.4f}          {scores['mae']:.4f}     {scores['epoch']:<10}")
        print("-" * 75)
