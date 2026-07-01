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
        return 100.0 # Return poor BER score (100%) if missing

    # Initialize dataloader
    test_loader = test_dataset(image_root, gt_root, 352)

    if hasattr(test_loader, 'size'):
        num1 = test_loader.size
    elif hasattr(test_loader, 'images'):
        num1 = len(test_loader.images)
    else:
        num1 = len(os.listdir(gt_root)) # Fallback
        
    if num1 == 0:
        print(f"    [Warning] No valid images found by dataloader in: {image_root}")
        return 100.0

    total_ber = 0.0

    for i in range(num1):
        image, gt, name = test_loader.load_data()
        gt = np.asarray(gt, np.float32)
        gt /= (gt.max() + 1e-8)
        image = image.cuda()

        with torch.no_grad():
            # Use AMP in testing for faster inference
            with torch.cuda.amp.autocast():
                res, res1, _, _ = model(image)

        res = F.interpolate(res + res1, size=gt.shape, mode='bilinear', align_corners=False)
        res = res.sigmoid().data.cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)

        # ---- Balanced Error Rate (BER) ----
        pred_binary = (res >= 0.5).astype(np.float32)
        gt_binary = (gt >= 0.5).astype(np.float32)
        
        tp = np.sum(pred_binary * gt_binary)
        tn = np.sum((1 - pred_binary) * (1 - gt_binary))
        fp = np.sum(pred_binary * (1 - gt_binary))
        fn = np.sum((1 - pred_binary) * gt_binary)

        # Handle division by zero
        pos_acc = tp / (tp + fn) if (tp + fn) > 0 else 0
        neg_acc = tn / (tn + fp) if (tn + fp) > 0 else 0

        # BER Formula
        ber = 1.0 - 0.5 * (pos_acc + neg_acc)
        total_ber += (ber * 100.0)  # Percentage

    return total_ber / num1


def train_one_epoch(train_loader, model, optimizer, epoch, loss_weighter, opt, scaler):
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
            # Faster gradient zeroing
            optimizer.zero_grad(set_to_none=True)
            
            trainsize = int(round(opt.trainsize * rate / 32) * 32)
            if rate != 1:
                images_r = F.interpolate(images, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                gts_r = F.interpolate(gts, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                depths_r = F.interpolate(depths, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                sam_r = F.interpolate(sam_masks, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
            else:
                images_r, gts_r, depths_r, sam_r = images, gts, depths, sam_masks

            # Automatic Mixed Precision (AMP) block for faster forward pass
            with torch.cuda.amp.autocast():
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

            # AMP backwards pass and optimizer stepping
            scaler.scale(loss).backward()
            
            # Unscale before gradient clipping
            scaler.unscale_(optimizer)
            clip_gradient(optimizer, opt.clip)
            
            scaler.step(optimizer)
            scaler.update()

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
    
    # Initialize Gradient Scaler for AMP
    scaler = torch.cuda.amp.GradScaler()
    
    # Set absolute save path based on variant
    base_save_dir = '/home/pkc/MM/SAMEG-Polyp-Segmentation/cam-OD/model_pth/'
    
    if variant_mode == 'last_only':
        save_root = os.path.join(base_save_dir, 'gastronet_last_only/')
    elif variant_mode == 'first_last':
        save_root = os.path.join(base_save_dir, 'gastronet_first_last/')
    else:  # all_stages
        save_root = os.path.join(base_save_dir, 'gastronet_all_stages/')
    
    # ------------------ Train Configuration ------------------
    train_config = datasets_config['train']
    train_ds_name = train_config['name']
    
    print(f"\n{'-' * 40}")
    print(f"Training on: {train_ds_name}")
    print(f"{'-' * 40}")
    
    image_root = os.path.join(opt.data_root, train_config['base'], train_config['image'])
    gt_root = os.path.join(opt.data_root, train_config['base'], train_config['gt'])
    sam_root = os.path.join(opt.data_root, train_config['base'], train_config['sam_masks'])
    depth_root = os.path.join(opt.data_root, train_config['base'], train_config['depths'])
    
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
    
    # Load data (Optimized with high num_workers and pin_memory)
    train_loader = get_loader(
        image_root=image_root,
        gt_root=gt_root,
        sam_root=sam_root,
        depth_root=depth_root,
        batchsize=opt.batchsize,
        trainsize=opt.trainsize,
        num_workers=opt.num_workers,
        pin_memory=True
    )
    
    # ------------------ Test Configuration ------------------
    test_configs = datasets_config['test']
    
    # Track best metrics for each test dataset independently (LOWER BER IS BETTER, init to 100.0)
    best_metrics = {ds: {'ber': 100.0, 'epoch': 0} for ds in test_configs.keys()}
    
    # Training loop
    for epoch in range(1, opt.epoch + 1):
        adjust_lr(optimizer, opt.lr, epoch, 0.1, 200)
        
        # Pass the scaler into the training loop
        train_one_epoch(train_loader, model, optimizer, epoch, loss_weighter, opt, scaler)
        
        # Validation across all test datasets
        print(f"Validating epoch {epoch}...")
        for test_ds_name, test_config in test_configs.items():
            test_img_root = os.path.join(opt.data_root, test_config['base'], test_config['image'])
            test_gt_root = os.path.join(opt.data_root, test_config['base'], test_config['gt'])
            
            ber = test(model, test_img_root, test_gt_root)
            
            # LOWER BER IS BETTER
            if ber < best_metrics[test_ds_name]['ber']:
                best_metrics[test_ds_name]['ber'] = ber
                best_metrics[test_ds_name]['epoch'] = epoch
                
                # Save distinct best models per test dataset (e.g. PolypPVT_best_CAMO.pth)
                torch.save(model.state_dict(), os.path.join(save_path, f'PolypPVT_best_{test_ds_name}.pth'))
            
            print(f"  [{test_ds_name}] BER: {ber:.2f}% (Best: {best_metrics[test_ds_name]['ber']:.2f}%)")
        
        # Save latest
        torch.save(model.state_dict(), os.path.join(save_path, 'latest_PolypPVT.pth'))
    
    variant_results[train_ds_name] = best_metrics
    print(f"Completed training on {train_ds_name}")
    
    return variant_results


if __name__ == '__main__':
    # Enable cuDNN auto-tuner for convolution performance
    torch.backends.cudnn.benchmark = True
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, default=100, help='epoch number')
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
    parser.add_argument('--optimizer', type=str, default='AdamW', help='choosing optimizer AdamW or SGD')
    parser.add_argument('--batchsize', type=int, default=25, help='training batch size')
    parser.add_argument('--trainsize', type=int, default=352, help='training dataset size')
    parser.add_argument('--clip', type=float, default=0.5, help='gradient clipping margin')
    
    # Expose num_workers to command line (default 8 to speed up CPU loading)
    parser.add_argument('--num_workers', type=int, default=8, help='Number of dataloader workers')
    
    # Root path containing BOTH SBU-shadow and istd-shadow folders
    parser.add_argument('--data_root', type=str, 
                        default='/home/pkc/MM/SAMEG-Polyp-Segmentation/dataset/cam-OD/')
    opt = parser.parse_args()
    
    # ---------------------------------------------------------
    # NEW DATASET CONFIGURATION: 1 Train Dataset, 2 Test Datasets
    # ---------------------------------------------------------
    # Note: Ensure the "base" path for your training dataset matches your actual folder name
    DATASETS_CONFIG = {
        'train': {
            'name': 'Combined_Train',       # Feel free to rename this (e.g. 'CAMO_Train')
            'base': 'Train', # UPDATE THIS to your actual single train folder path
            'image': 'image',
            'gt': 'gt',
            'depths': 'depths',
            'sam_masks': 'sam_masks'
        },
        'test': {
            'CAMO': {
                'base': 'CAMO/test',
                'image': 'image',
                'gt': 'gt',
                'depths': 'depths',
                'sam_masks': 'sam_masks'
            },
            'COD10K': {
                'base': 'COD10K/test',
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
    print("Training variants for shadow detection ablation study")
    print("=" * 80)
    print(f"\nTrain Dataset: {DATASETS_CONFIG['train']['name']}")
    print(f"Test Datasets: {', '.join(DATASETS_CONFIG['test'].keys())}")
    print(f"Metrics: Balanced Error Rate (BER) - Lower is better")
    print(f"Epochs per variant: {opt.epoch}")
    print(f"Batch size: {opt.batchsize}")
    print(f"Dataloader Workers: {opt.num_workers}")
    print(f"AMP Enabled: Yes (Speed optimized)")
    
    all_results = {}
    variants = ['first_last', 'all_stages']
    
    for variant in variants:
        results = train_single_variant(variant, opt, device, weights_path, DATASETS_CONFIG)
        all_results[variant] = results
    
    # === COMPREHENSIVE COMPARISON SUMMARY ===
    print("\n" + "=" * 80)
    print("FINAL COMPREHENSIVE COMPARISON")
    print("=" * 80)
    
    print("\nBest BER Scores Comparison (Lower is Better %):")
    print("-" * 80)
    
    train_ds = DATASETS_CONFIG['train']['name']
    test_datasets = list(DATASETS_CONFIG['test'].keys())
    
    header = f"{'Train Dataset':<20} {'Test Dataset':<20} " + " ".join([f"{v:<15}" for v in variants])
    print(header)
    print("-" * 80)
    
    for test_ds in test_datasets:
        scores = []
        for variant in variants:
            # Check if variant trained properly and has results for our single train dataset
            if variant in all_results and train_ds in all_results[variant] and test_ds in all_results[variant][train_ds]:
                ber = all_results[variant][train_ds][test_ds]['ber']
                scores.append(f"{ber:.2f}%")
            else:
                scores.append("N/A")
        
        if any(s != "N/A" for s in scores):
            row = f"{train_ds:<20} {test_ds:<20} " + " ".join([f"{s:<15}" for s in scores])
            print(row)
    print("-" * 80)
    
    # ---------------------------------------------------------
    # Save the JSON results exactly into the /cam-OD/ directory
    # ---------------------------------------------------------
    output_dir = '/home/pkc/MM/SAMEG-Polyp-Segmentation/cam-OD'
    os.makedirs(output_dir, exist_ok=True)
    
    results_file = os.path.join(output_dir, 'gastronet_variants_comparison_shadow.json')
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n✅ All training complete!")
    print(f"📊 Detailed results saved to: {results_file}")
