"""
test_sameg.py
=============
Inference / evaluation script for the trained SAMEG model.

Usage:
    python test_sameg.py \
        --checkpoint ./model_pth/SAMEG/SAMEG_best_Kvasir.pth \
        --test_path  ./dataset/TestDataset \
        --save_path  ./results/SAMEG \
        --testsize   352
"""

# ── sys.path fix ─────────────────────────────────────────────────────────────
import sys, os as _os
_THIS_DIR   = _os.path.dirname(_os.path.abspath(__file__))
_PARENT_DIR = _os.path.dirname(_THIS_DIR)
for _p in (_THIS_DIR, _PARENT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# ─────────────────────────────────────────────────────────────────────────────

import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import cv2

from sameg import SAMEG
from dataloader import test_dataset


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(pred: np.ndarray, gt: np.ndarray):
    """Compute Dice and IoU from probability maps."""
    smooth = 1.0
    pred_flat = pred.flatten()
    gt_flat   = gt.flatten()
    inter     = (pred_flat * gt_flat).sum()
    dice = (2 * inter + smooth) / (pred_flat.sum() + gt_flat.sum() + smooth)
    union = pred_flat.sum() + gt_flat.sum() - inter
    iou  = (inter + smooth) / (union + smooth)
    return dice, iou


def infer_and_save(model, loader, save_dir, device, testsize):
    """Run inference on all images in loader, save prediction PNGs, return metrics."""
    os.makedirs(save_dir, exist_ok=True)
    n    = len(loader.images)
    DSC  = IOU = 0.0

    for i in range(n):
        image, gt, name = loader.load_data()
        gt_np = np.asarray(gt, np.float32)
        gt_np = gt_np / (gt_np.max() + 1e-8)

        image = image.to(device)

        with torch.no_grad():
            pred_mask = model.predict_masks(
                image,
                output_size=(gt_np.shape[0], gt_np.shape[1]),
                best_mask_only=True,
            )  # [1, 1, H, W]

        pred = pred_mask.squeeze().cpu().numpy()
        pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)

        dice, iou = compute_metrics(pred, gt_np)
        DSC += dice
        IOU += iou

        # Save
        save_name = name if name.endswith(".png") else name.split(".")[0] + ".png"
        cv2.imwrite(
            os.path.join(save_dir, save_name),
            (pred * 255).astype(np.uint8)
        )

    return DSC / n, IOU / n


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(opt):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Build model
    model = SAMEG(
        embed_dim         = opt.embed_dim,
        num_heads         = opt.num_heads,
        sam_checkpoint    = opt.sam_checkpoint   if opt.sam_checkpoint   != "" else None,
        gastronet_weights = opt.gastronet_weights if opt.gastronet_weights != "" else None,
        image_size        = opt.testsize,
    ).to(device)

    # Load checkpoint
    if opt.checkpoint and os.path.exists(opt.checkpoint):
        print(f"Loading checkpoint: {opt.checkpoint}")
        state = torch.load(opt.checkpoint, map_location=device)
        model.load_state_dict(state, strict=False)
    else:
        print("No valid checkpoint provided – running with random weights.")

    model.eval()

    TARGET_DATASETS = [
        "CVC-300", "CVC-ClinicDB", "Kvasir", "CVC-ColonDB", "ETIS-LaribPolypDB"
    ]

    results = {}
    print("\n" + "=" * 55)
    print(f"{'Dataset':<25}  {'Dice':>8}  {'IoU':>8}")
    print("=" * 55)

    for ds in TARGET_DATASETS:
        img_root = os.path.join(opt.test_path, ds, "images")
        gt_root  = os.path.join(opt.test_path, ds, "masks")
        if not os.path.exists(img_root):
            print(f"  [Skip] {ds} – path not found")
            continue

        loader   = test_dataset(img_root, gt_root, opt.testsize)
        save_dir = os.path.join(opt.save_path, ds)

        dice, iou = infer_and_save(model, loader, save_dir, device, opt.testsize)
        results[ds] = (dice, iou)
        print(f"  {ds:<23}  {dice:>8.4f}  {iou:>8.4f}")

    print("=" * 55)
    if results:
        mean_dice = np.mean([v[0] for v in results.values()])
        mean_iou  = np.mean([v[1] for v in results.values()])
        print(f"  {'Mean':<23}  {mean_dice:>8.4f}  {mean_iou:>8.4f}")
    print(f"\nPrediction masks saved to: {opt.save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test/evaluate SAMEG")
    parser.add_argument("--checkpoint",        type=str, default="",
                        help="Path to trained SAMEG checkpoint .pth")
    parser.add_argument("--test_path",         type=str, default="./dataset/TestDataset")
    parser.add_argument("--save_path",         type=str, default="./results/SAMEG")
    parser.add_argument("--testsize",          type=int, default=352)
    parser.add_argument("--embed_dim",         type=int, default=256)
    parser.add_argument("--num_heads",         type=int, default=8)
    parser.add_argument("--sam_checkpoint",    type=str, default="")
    parser.add_argument("--gastronet_weights", type=str, default="")
    opt = parser.parse_args()
    main(opt)
