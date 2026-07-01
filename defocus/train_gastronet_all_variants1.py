import torch
import torch.nn as nn
from torch.autograd import Variable
import os
import argparse
from datetime import datetime
from lib.polyp_segformer import PolypSegFormer
from utils.dataloader1 import get_loader, test_dataset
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


def test(model, image_root, gt_root):
    model.eval()
    
    # Check if folders exist
    if not os.path.exists(gt_root) or not os.path.exists(image_root):
        print(f"    [Warning] Test GT or Image path not found: {image_root} or {gt_root}")
        return 0.0, 1.0 # Return poor scores if missing

    # Initialize dataloader FIRST
    test_loader = test_dataset(image_root, gt_root, 352)

    # ---> THE FIX: Extract the actual number of valid images loaded <---
    if hasattr(test_loader, 'size'):
        num1 = test_loader.size
    elif hasattr(test_loader, 'images'):
        num1 = len(test_loader.images)
    else:
        num1 = len(os.listdir(gt_root)) # Fallback
        
    if num1 == 0:
        print(f"    [Warning] No valid images found by dataloader in: {image_root}")
        return 0.0, 1.0

    F_measure = 0.0
    MAE = 0.0
    
    # Beta^2 value often used in Salient Object / Polyp Detection
    beta2 = 0.3 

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

        # ---- Mean Absolute Error (M) ----
        mae = np.mean(np.abs(res - gt))
        MAE += mae

        # ---- F-measure (F_beta) ----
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


def train_single_variant(variant_mode, opt, device, weights_path, datasets_config):
    """Train a single GastroNet variant on one dataset, test on multiple"""
    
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
    
    # ------------------ Train Configuration ------------------
    train_config = datasets_config['train']
    train_ds_name = train_config['name']
    
    print(f"\n{'-' * 40}")
    print(f"Training on: {train_ds_name}")
    print(f"{'-' * 40}")
    
    # Update paths using config variables
    image_root = os.path.join(opt.train_path_root, train_config['base'], train_config['image'])
    gt_root = os.path.join(opt.train_path_root, train_config['base'], train_config['gt'])
    sam_root = os.path.join(opt.train_path_root, train_config['base'], train_config['sam_masks'])
    depth_root = os.path.join(opt.train_path_root, train_config['base'], train_config['depths'])
    
    if not os.path.exists(image_root):
        print(f"Skipping {train_ds_name}, path not found: {image_root}")
        return {}
    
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
    train_loader = get_loader(
        image_root=image_root,
        gt_root=gt_root,
        sam_root=sam_root,
        depth_root=depth_root,
        batchsize=opt.batchsize,
        trainsize=opt.trainsize,
        num_workers=2
    )
    
    # ------------------ Test Configuration ------------------
    test_configs = datasets_config['test']
    
    # Track best metrics for each test dataset (Higher F_Measure is better, Lower MAE is better)
    best_metrics = {ds: {'f_measure': 0.0, 'mae': 1.0, 'epoch': 0} for ds in test_configs.keys()}
    
    # Training loop
    for epoch in range(1, opt.epoch + 1):
        adjust_lr(optimizer, opt.lr, epoch, 0.1, 200)
        train_one_epoch(train_loader, model, optimizer, epoch, loss_weighter, opt)
        
        # Validation across all test datasets
        print(f"Validating epoch {epoch}...")
        for test_ds_name, test_config in test_configs.items():
            test_img_root = os.path.join(opt.test_path, test_config['base'], test_config['image'])
            test_gt_root = os.path.join(opt.test_path, test_config['base'], test_config['gt'])
            
            f_measure, mae = test(model, test_img_root, test_gt_root)
            
            # Higher F-measure is better
            if f_measure > best_metrics[test_ds_name]['f_measure']:
                best_metrics[test_ds_name]['f_measure'] = f_measure
                best_metrics[test_ds_name]['mae'] = mae
                best_metrics[test_ds_name]['epoch'] = epoch
                
                # Save distinct best models per test dataset
                torch.save(model.state_dict(), os.path.join(save_path, f'PolypPVT_best_{test_ds_name}.pth'))
            
            print(f"  [{test_ds_name}] F-measure: {f_measure:.4f} (Best: {best_metrics[test_ds_name]['f_measure']:.4f}), MAE: {mae:.4f}")
        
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
    parser.add_argument('--batchsize', type=int, default=25, help='training batch size')
    parser.add_argument('--trainsize', type=int, default=352, help='training dataset size')
    parser.add_argument('--clip', type=float, default=0.5, help='gradient clipping margin')
    
    parser.add_argument('--train_path_root', type=str, 
                        default='/home/pkc/MM/SAMEG-Polyp-Segmentation/dataset/Blur/')
    parser.add_argument('--test_path', type=str, 
                        default='/home/pkc/MM/SAMEG-Polyp-Segmentation/dataset/Blur/')
    opt = parser.parse_args()
    
    # ---------------------------------------------------------
    # NEW DATASET CONFIGURATION: 1 Train Dataset, 2 Test Datasets
    # ---------------------------------------------------------
    DATASETS_CONFIG = {
        'train': {
            'name': 'Combined_Train',
            'base': 'Train',
            'image': 'image',
            'gt': 'gt',
            'depths': 'depths',
            'sam_masks': 'sam_masks'
        },
        'test': {
            'CAMO': {
                'base': 'BlurDatasetImage',
                'image': 'image',
                'gt': 'gt',
                'depths': 'depths',
                'sam_masks': 'sam_masks'
            },
            'COD10K': {
                'base': 'EBD_blur',
                'image': 'image',
                'gt': 'gt',
                'depths': 'depths',
                'sam_masks': 'sam_masks'
            }
        }
    }
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    weights_path = os.path.join(os.path.dirname(__file__), "weights", "gastronet", "dinov2.pth")
    
    print("=" * 80)
    print("COMPREHENSIVE GASTRONET VARIANTS COMPARISON")
    print("Training variants for ablation study")
    print("=" * 80)
    print(f"\nVariants to train:")
    print("  1. first_last  - Refines stage1 + stage4 (balanced)")
    print("  2. all_stages  - Refines all 4 stages (maximum)")
    print(f"\nTrain Dataset: {DATASETS_CONFIG['train']['name']}")
    print(f"Test Datasets: {', '.join(DATASETS_CONFIG['test'].keys())}")
    print(f"Metrics: F-measure (Higher is better), MAE (Lower is better)")
    print(f"Epochs per variant: {opt.epoch}")
    print(f"Batch size: {opt.batchsize}")
    
    # Store all results
    all_results = {}
    
    # Train variants
    variants = ['first_last', 'all_stages']
    
    for variant in variants:
        results = train_single_variant(variant, opt, device, weights_path, DATASETS_CONFIG)
        all_results[variant] = results
    
    # === COMPREHENSIVE COMPARISON SUMMARY ===
    print("\n" + "=" * 80)
    print("FINAL COMPREHENSIVE COMPARISON")
    print("=" * 80)
    
    train_ds = DATASETS_CONFIG['train']['name']
    test_datasets = list(DATASETS_CONFIG['test'].keys())
    
    # Create comparison table dynamically based on variants list
    print("\nBest F-measure Scores Comparison:")
    print("-" * 80)
    
    header = f"{'Train Dataset':<20} {'Test Dataset':<20} " + " ".join([f"{v:<15}" for v in variants])
    print(header)
    print("-" * 80)
    
    for test_ds in test_datasets:
        scores = []
        for variant in variants:
            if variant in all_results and train_ds in all_results[variant] and test_ds in all_results[variant][train_ds]:
                f_measure = all_results[variant][train_ds][test_ds]['f_measure']
                scores.append(f"{f_measure:.4f}")
            else:
                scores.append("N/A")
        
        if any(s != "N/A" for s in scores):
            row = f"{train_ds:<20} {test_ds:<20} " + " ".join([f"{s:<15}" for s in scores])
            print(row)
    print("-" * 80)
    
    # Save results to JSON
    results_file = 'gastronet_variants_comparison.json'
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n✅ All training complete!")
    print(f"📊 Detailed results saved to: {results_file}")
    print(f"\n🎯 Model checkpoints saved to:")
    print(f"   - ./model_pth/gastronet_first_last/")
    print(f"   - ./model_pth/gastronet_all_stages/")
