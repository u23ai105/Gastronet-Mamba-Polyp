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
import json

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
    num1 = len(os.listdir(gt_root))
    test_loader = test_dataset(image_root, gt_root, 352)

    DSC = 0.0
    IOU = 0.0

    for i in range(num1):
        image, gt, name = test_loader.load_data()
        gt = np.asarray(gt, np.float32)
        gt /= (gt.max() + 1e-8)
        image = image.cuda()

        with torch.no_grad():
            res, res1, _, _ = model(image)

        res = F.interpolate(res + res1, size=gt.shape, mode='bilinear', align_corners=False)
        res = res.sigmoid().data.cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)

        input_flat = np.reshape(res, (-1))
        target_flat = np.reshape(gt, (-1))

        intersection = (input_flat * target_flat).sum()

        # Dice
        smooth = 1
        dice = (2 * intersection + smooth) / (res.sum() + gt.sum() + smooth)
        DSC += dice

        # IoU
        union = res.sum() + gt.sum() - intersection
        iou = (intersection + smooth) / (union + smooth)
        IOU += iou

    return DSC / num1, IOU / num1


def train_one_epoch(train_loader, model, optimizer, epoch, loss_weighter, opt):
    model.train()
    size_rates = [0.75, 1.0, 1.25]
    loss_record = AvgMeter()
    total_step = len(train_loader)

    for i, pack in enumerate(train_loader, start=1):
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

            images_with_depth = torch.cat([images_r, depths_r], dim=1)
            feats = model.backbone(images_with_depth)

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


def train_single_variant(variant_mode, opt, device, weights_path, TARGET_DATASETS):
    """Train a single GastroNet variant"""
    
    print("\n" + "=" * 80)
    print(f"STARTING VARIANT: {variant_mode.upper()}")
    print("=" * 80)
    
    variant_results = {}
    
    # Set save path based on variant
    if variant_mode == 'last_only':
        save_root = './model_pth/gastronet_last_only/'
        description = "Refines only stage4 (lightweight)"
    elif variant_mode == 'first_last':
        save_root = './model_pth/gastronet_first_last/'
        description = "Refines stage1 and stage4 (balanced)"
    else:  # all_stages
        save_root = './model_pth/gastronet_all_stages/'
        description = "Refines all 4 stages (maximum refinement)"
    
    print(f"Mode: {variant_mode}")
    print(f"Description: {description}")
    print(f"Save path: {save_root}")
    
    # Train on each dataset
    for train_ds_name in TARGET_DATASETS:
        print(f"\n{'-' * 40}")
        print(f"Training on: {train_ds_name}")
        print(f"{'-' * 40}")
        
        current_train_path = os.path.join(opt.train_path_root, train_ds_name)
        
        if not os.path.exists(os.path.join(current_train_path, 'images')):
            print(f"Skipping {train_ds_name}, path not found")
            continue
        
        save_path = os.path.join(save_root, train_ds_name)
        os.makedirs(save_path, exist_ok=True)
        
        # Initialize model with specific variant
        model = PolypSegFormer(
            use_gastronet=True,
            freeze_gastronet=True,
            gastronet_weights=weights_path,
            gastronet_mode=variant_mode
        ).to(device)
        
        loss_weighter = LossWeighting().to(device)
        
        params = list(model.parameters()) + list(loss_weighter.parameters())
        if opt.optimizer == 'AdamW':
            optimizer = torch.optim.AdamW(params, opt.lr, weight_decay=1e-4)
        else:
            optimizer = torch.optim.SGD(params, opt.lr, weight_decay=1e-4, momentum=0.9)
        
        # Load data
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
        
        # Track best metrics
        best_metrics = {ds: {'dice': 0.0, 'iou': 0.0, 'epoch': 0} for ds in TARGET_DATASETS + ['test']}
        
        # Training loop
        for epoch in range(1, opt.epoch + 1):
            adjust_lr(optimizer, opt.lr, epoch, 0.1, 200)
            train_one_epoch(train_loader, model, optimizer, epoch, loss_weighter, opt)
            
            # Validation
            print(f"Validating epoch {epoch}...")
            for test_ds in TARGET_DATASETS + ['test']:
                if test_ds == 'test' and not os.path.exists(os.path.join(opt.test_path, 'test')):
                    continue
                
                mean_dice, mean_iou = test(model, opt.test_path, test_ds)
                
                if mean_dice > best_metrics[test_ds]['dice']:
                    best_metrics[test_ds]['dice'] = mean_dice
                    best_metrics[test_ds]['iou'] = mean_iou
                    best_metrics[test_ds]['epoch'] = epoch
                    
                    if test_ds == train_ds_name:
                        torch.save(model.state_dict(), os.path.join(save_path, 'PolypPVT_best_self.pth'))
                
                print(f"[{test_ds}] Dice: {mean_dice:.4f}, IoU: {mean_iou:.4f}")
            
            # Save latest
            torch.save(model.state_dict(), os.path.join(save_path, 'latest_PolypPVT.pth'))
        
        variant_results[train_ds_name] = best_metrics
        print(f"Completed training on {train_ds_name}")
    
    return variant_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, default=100, help='epoch number')
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
    parser.add_argument('--optimizer', type=str, default='AdamW', help='choosing optimizer AdamW or SGD')
    parser.add_argument('--batchsize', type=int, default=16, help='training batch size')
    parser.add_argument('--trainsize', type=int, default=352, help='training dataset size')
    parser.add_argument('--clip', type=float, default=0.5, help='gradient clipping margin')
    parser.add_argument('--train_path_root', type=str, default='./dataset/TrainDataset/')
    parser.add_argument('--test_path', type=str, default='./dataset/TestDataset/')
    opt = parser.parse_args()
    
    TARGET_DATASETS = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    weights_path = os.path.join(os.path.dirname(__file__), "weights", "gastronet", "dinov2.pth")
    
    print("=" * 80)
    print("COMPREHENSIVE GASTRONET VARIANTS COMPARISON")
    print("Training ALL three variants for complete ablation study")
    print("=" * 80)
    print(f"\nVariants to train:")
    print("  2. first_last  - Refines stage1 + stage4 (balanced)")
    print("  3. all_stages  - Refines all 4 stages (maximum)")
    print(f"\nDatasets: {', '.join(TARGET_DATASETS)}")
    print(f"Epochs per variant: {opt.epoch}")
    print(f"Batch size: {opt.batchsize}")
    
    # Store all results
    all_results = {}
    
    # Train all three variants
    variants = [ 'first_last', 'all_stages']
    
    for variant in variants:
        results = train_single_variant(variant, opt, device, weights_path, TARGET_DATASETS)
        all_results[variant] = results
    
    # === COMPREHENSIVE COMPARISON SUMMARY ===
    print("\n" + "=" * 80)
    print("FINAL COMPREHENSIVE COMPARISON")
    print("=" * 80)
    
    # Create comparison table
    print("\nBest Dice Scores Comparison:")
    print("-" * 80)
    
    header = f"{'Train Dataset':<20} {'Test Dataset':<20} {'last_only':<12} {'first_last':<12} {'all_stages':<12}"
    print(header)
    print("-" * 80)
    
    for train_ds in TARGET_DATASETS:
        for test_ds in TARGET_DATASETS + ['test']:
            scores = []
            for variant in variants:
                if train_ds in all_results[variant] and test_ds in all_results[variant][train_ds]:
                    dice = all_results[variant][train_ds][test_ds]['dice']
                    scores.append(f"{dice:.4f}")
                else:
                    scores.append("N/A")
            
            if any(s != "N/A" for s in scores):
                print(f"{train_ds:<20} {test_ds:<20} {scores[0]:<12} {scores[1]:<12} {scores[2]:<12}")
        print("-" * 80)
    
    # Save results to JSON
    results_file = 'gastronet_variants_comparison.json'
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n✅ All training complete!")
    print(f"📊 Detailed results saved to: {results_file}")
    print(f"\n🎯 Model checkpoints saved to:")
    print(f"   - ./model_pth/PolypPVT_LastOnly/")
    print(f"   - ./model_pth/PolypPVT_FirstLast/")
    print(f"   - ./model_pth/PolypPVT_AllStages/")
