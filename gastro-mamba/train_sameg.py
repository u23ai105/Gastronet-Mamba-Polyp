"""
train_sameg.py
==============
Training script for SAMEG: Foundation-Model Guided SAM Adaptation Framework
for Colonoscopy Polyp Segmentation.

Usage:
    python train_sameg.py \
        --train_path ./dataset/TrainDataset/Kvasir \
        --test_path  ./dataset/TestDataset \
        --sam_checkpoint ./weights/sam_vit_h_4b8939.pth \
        --gastronet_weights ./weights/gastronet/dinov2.pth \
        --save_path ./model_pth/SAMEG/ \
        --epoch 100 --batchsize 8 --trainsize 352

Only the Cross-Attention Adapter, Mamba Block, and Mask Decoder are trained.
All three foundation model encoders (SAM, GenstoNet, DINOv2) stay frozen.
"""

# ── sys.path fix ─────────────────────────────────────────────────────────────
# Allows this script to be launched from ANY directory while still being able
# to import dataloader.py and utils.py from the project tree.
import sys, os as _os
_THIS_DIR   = _os.path.dirname(_os.path.abspath(__file__))          # gastromamba/
_PARENT_DIR = _os.path.dirname(_THIS_DIR)                            # project root
for _p in (_THIS_DIR, _PARENT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# ─────────────────────────────────────────────────────────────────────────────

import os
import argparse
import logging

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from sameg import SAMEG

# ── Bulletproof dataloader import ────────────────────────────────────────────
# Tries normal import first; if that fails, loads dataloader.py by absolute
# path so this works even if PYTHONPATH is not set on the remote server.
try:
    from dataloader import get_loader, test_dataset
except ModuleNotFoundError:
    import importlib.util as _ilu
    # Search both this dir and the parent (project root)
    _candidates = [
        _os.path.join(_THIS_DIR,   "dataloader.py"),
        _os.path.join(_PARENT_DIR, "dataloader.py"),
    ]
    _dl_path = next((p for p in _candidates if _os.path.exists(p)), None)
    if _dl_path is None:
        raise FileNotFoundError(
            "Cannot find dataloader.py. Searched:\n" + "\n".join(_candidates)
        )
    _spec = _ilu.spec_from_file_location("dataloader", _dl_path)
    _dl   = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_dl)
    get_loader   = _dl.get_loader
    test_dataset = _dl.test_dataset
    print(f"[INFO] dataloader loaded from: {_dl_path}")
# ─────────────────────────────────────────────────────────────────────────────

# ── Inline utilities (avoids depending on utils.py which imports thop) ───────
def clip_gradient(optimizer, grad_clip):
    for group in optimizer.param_groups:
        for param in group['params']:
            if param.grad is not None:
                param.grad.data.clamp_(-grad_clip, grad_clip)


class AvgMeter:
    def __init__(self, num=40):
        self.num = num
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0
        self.losses = []

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
        self.losses.append(float(val))

    def show(self):
        recent = self.losses[max(len(self.losses) - self.num, 0):]
        return sum(recent) / len(recent) if recent else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Loss Functions
# ─────────────────────────────────────────────────────────────────────────────

def structure_loss(pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Weighted BCE + weighted IoU loss (same as PolypPVT baseline)."""
    weit = 1 + 5 * torch.abs(
        F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask
    )
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction="none")
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred_sig = torch.sigmoid(pred)
    inter = ((pred_sig * mask) * weit).sum(dim=(2, 3))
    union = ((pred_sig + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)

    return (wbce + wiou).mean()


def iou_loss(pred_iou: torch.Tensor, pred_mask: torch.Tensor,
             gt_mask: torch.Tensor) -> torch.Tensor:
    """
    Regress the predicted IoU token toward the actual IoU of the best mask.
    pred_iou:  [B, K]
    pred_mask: [B, K, H, W]   (logits)
    gt_mask:   [B, 1, H, W]
    """
    with torch.no_grad():
        pred_bin = (torch.sigmoid(pred_mask) > 0.5).float()  # [B, K, H, W]
        gt_exp   = gt_mask.expand_as(pred_bin)
        inter    = (pred_bin * gt_exp).sum(dim=(2, 3))        # [B, K]
        union    = (pred_bin + gt_exp - pred_bin * gt_exp).sum(dim=(2, 3))
        true_iou = (inter + 1) / (union + 1)                  # [B, K]

    return F.mse_loss(pred_iou, true_iou)


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model: SAMEG, path: str, dataset: str,
             testsize: int = 352, device: str = "cuda") -> tuple:
    """
    Returns (mean_dice, mean_iou) on a test dataset.
    Self-contained: does NOT depend on any dataloader class.
    """
    from PIL import Image as _PIL_Image
    import torchvision.transforms as _T

    data_path  = os.path.join(path, dataset)
    # Try both with and without trailing slash for robustness
    image_root = os.path.join(data_path, "images")
    gt_root    = os.path.join(data_path, "masks")

    # ── Existence checks with clear messages ─────────────────────────────────
    if not os.path.exists(image_root):
        logging.warning(f"  [SKIP] images dir not found: {image_root}")
        return 0.0, 0.0
    if not os.path.exists(gt_root):
        logging.warning(f"  [SKIP] masks dir not found: {gt_root}")
        return 0.0, 0.0

    valid_exts = ('.jpg', '.jpeg', '.png', '.tif', '.bmp')

    def _img_match_key(filename: str) -> str:
        """
        Strip the leading '{6digit_index}_' prefix that dataset_creator.py
        prepends to image filenames but NOT to mask filenames.
        e.g.  '000940_cju8brv16rx7f0818uf5n89pv.png'  →  'cju8brv16rx7f0818uf5n89pv'
              '000002_151.png'                          →  '151'
        Falls back to the full basename when no such prefix exists.
        """
        base = os.path.splitext(filename)[0]
        if '_' in base:
            prefix, rest = base.split('_', 1)
            if prefix.isdigit() and len(prefix) == 6:
                return rest
        return base

    # ── Find all image files ──────────────────────────────────────────────────
    img_files = sorted([
        f for f in os.listdir(image_root)
        if f.lower().endswith(valid_exts)
    ])

    # ── Build GT map: base_name → full gt path ───────────────────────────────
    gt_map = {
        os.path.splitext(f)[0]: os.path.join(gt_root, f)
        for f in os.listdir(gt_root)
        if f.lower().endswith(valid_exts)
    }

    # ── Match images to GTs ───────────────────────────────────────────────────
    # Strategy 1: direct match  (training set – same names)
    # Strategy 2: strip prefix  (test set – image has {6digits}_ prefix)
    pairs = []
    for f in img_files:
        direct_key = os.path.splitext(f)[0]
        strip_key  = _img_match_key(f)
        key = direct_key if direct_key in gt_map else (strip_key if strip_key in gt_map else None)
        if key is not None:
            pairs.append((os.path.join(image_root, f), gt_map[key]))

    if not pairs:
        logging.warning(
            f"  [SKIP] {dataset}: found {len(img_files)} images and "
            f"{len(gt_map)} masks but ZERO matched pairs. "
            f"Sample images: {img_files[:3]}  "
            f"Sample masks:  {list(gt_map.keys())[:3]}"
        )
        return 0.0, 0.0

    # ── Image transform (same as dataloader2) ────────────────────────────────
    img_transform = _T.Compose([
        _T.Resize((testsize, testsize)),
        _T.ToTensor(),
        _T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    model.eval()
    DSC = IOU = 0.0

    for img_path, gt_path in pairs:
        # Load image
        with open(img_path, "rb") as f:
            image = _PIL_Image.open(f).convert("RGB")
        image_t = img_transform(image).unsqueeze(0).to(device)  # [1, 3, H, W]

        # Load GT
        with open(gt_path, "rb") as f:
            gt = _PIL_Image.open(f).convert("L")
        gt_np = np.asarray(gt, np.float32)
        gt_np = gt_np / (gt_np.max() + 1e-8)

        # Predict
        pred = model.predict_masks(
            image_t,
            output_size=(gt_np.shape[0], gt_np.shape[1]),
            best_mask_only=True,
        )  # [1, 1, H, W]

        res = pred.squeeze().cpu().numpy()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)

        flat_r  = res.flatten()
        flat_gt = gt_np.flatten()
        inter   = (flat_r * flat_gt).sum()
        smooth  = 1.0
        DSC += (2 * inter + smooth) / (flat_r.sum() + flat_gt.sum() + smooth)
        union = flat_r.sum() + flat_gt.sum() - inter
        IOU  += (inter + smooth) / (union + smooth)

    n = len(pairs)
    model.train()
    return DSC / n, IOU / n



# ─────────────────────────────────────────────────────────────────────────────
# Training Loop
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(
    loader, model: SAMEG, optimizer: torch.optim.Optimizer,
    epoch: int, opt, device: str
):
    model.train()
    loss_meter = AvgMeter()
    total_step  = len(loader)
    size_rates  = [0.75, 1.0, 1.25]

    for step, pack in enumerate(loader, start=1):
        if len(pack) == 4:
            images, gts, depths, sam_masks = pack
        elif len(pack) == 3:
            images, gts, sam_masks = pack
            depths = None
        else:
            raise ValueError(f"Unexpected dataloader output length: {len(pack)}")

        images = images.to(device)
        gts    = gts.to(device)

        for rate in size_rates:
            optimizer.zero_grad()
            trainsize = int(round(opt.trainsize * rate / 32) * 32)

            if rate != 1.0:
                imgs = F.interpolate(images, size=(trainsize, trainsize),
                                      mode="bilinear", align_corners=True)
                gt_r = F.interpolate(gts,    size=(trainsize, trainsize),
                                      mode="bilinear", align_corners=True)
            else:
                imgs, gt_r = images, gts

            # ── Forward pass ────────────────────────────────────────────────
            masks_logits, iou_pred = model(imgs)
            # masks_logits: [B, K, H', W']  where H',W' ≈ trainsize/8

            # Resize GT to match mask resolution
            gt_small = F.interpolate(gt_r, size=masks_logits.shape[2:],
                                      mode="bilinear", align_corners=False)

            # Structure loss on each mask token, take mean
            seg_loss = torch.stack([
                structure_loss(masks_logits[:, k:k+1], gt_small)
                for k in range(masks_logits.shape[1])
            ]).mean()

            # IoU regression loss
            iou_l = iou_loss(iou_pred, masks_logits, gt_small)

            loss = seg_loss + 0.1 * iou_l
            loss.backward()
            clip_gradient(optimizer, opt.clip)
            optimizer.step()

            if rate == 1.0:
                loss_meter.update(loss.item(), opt.batchsize)

        if step % 20 == 0 or step == total_step:
            logging.info(
                f"Epoch [{epoch:03d}/{opt.epoch:03d}] "
                f"Step [{step:04d}/{total_step:04d}] "
                f"Loss: {loss_meter.show():.4f}"
            )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(opt):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(opt.save_path, "train_sameg.log"), mode="a"),
        ],
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Device: {device}")

    # ── Build Model ──────────────────────────────────────────────────────────
    model = SAMEG(
        embed_dim        = opt.embed_dim,
        num_heads        = opt.num_heads,
        sam_checkpoint   = opt.sam_checkpoint   if opt.sam_checkpoint   != "" else None,
        gastronet_weights= opt.gastronet_weights if opt.gastronet_weights != "" else None,
        dinov2_img_size  = 224,
        gastronet_img_size = 336,
        image_size       = opt.trainsize,
        mamba_d_state    = 16,
        mamba_expand     = 2,
        decoder_depth    = 2,
        num_mask_tokens  = 4,
    ).to(device)

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"Total params: {total:,}  |  Trainable: {trainable:,}  |  Frozen: {total-trainable:,}")

    # ── Optimizer – only trainable params ───────────────────────────────────
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=opt.lr,
        weight_decay=1e-4,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=opt.epoch, eta_min=opt.lr * 0.01)

    # ── Data ─────────────────────────────────────────────────────────────────
    image_root = os.path.join(opt.train_path, "images")
    gt_root    = os.path.join(opt.train_path, "masks")
    sam_root   = os.path.join(opt.train_path, "sam_masks")
    depth_root = os.path.join(opt.train_path, "depths")
    depth_root = depth_root if os.path.exists(depth_root) else None

    train_loader = get_loader(
        image_root  = image_root,
        gt_root     = gt_root,
        sam_root    = sam_root,
        batchsize   = opt.batchsize,
        trainsize   = opt.trainsize,
        num_workers = opt.num_workers,
        depth_root  = depth_root,
    )

    TARGET_DATASETS = ["CVC-300", "CVC-ClinicDB", "Kvasir", "CVC-ColonDB", "ETIS-LaribPolypDB"]
    best_dice = {ds: 0.0 for ds in TARGET_DATASETS}

    os.makedirs(opt.save_path, exist_ok=True)

    # ── Training loop ────────────────────────────────────────────────────────
    for epoch in range(1, opt.epoch + 1):
        train_one_epoch(train_loader, model, optimizer, epoch, opt, device)
        scheduler.step()

        # Validate
        if epoch % opt.eval_every == 0 or epoch == opt.epoch:
            logging.info(f"── Validation at epoch {epoch} ──")
            for ds in TARGET_DATASETS:
                ds_path = os.path.join(opt.test_path, ds, "images")
                if not os.path.exists(ds_path):
                    continue
                dice, iou = evaluate(model, opt.test_path, ds,
                                      testsize=opt.trainsize, device=str(device))
                logging.info(f"  [{ds}] Dice={dice:.4f}  IoU={iou:.4f}")

                if dice > best_dice[ds]:
                    best_dice[ds] = dice
                    ckpt = os.path.join(opt.save_path, f"SAMEG_best_{ds}.pth")
                    torch.save(model.state_dict(), ckpt)
                    logging.info(f"  ★ New best for {ds} → saved to {ckpt}")

        # Save latest checkpoint every epoch
        torch.save(model.state_dict(), os.path.join(opt.save_path, "SAMEG_latest.pth"))

    logging.info("Training complete.")
    logging.info("Best Dice scores:")
    for ds, d in best_dice.items():
        logging.info(f"  {ds}: {d:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SAMEG for polyp segmentation")

    # Paths
    parser.add_argument("--train_path",       type=str, default="./dataset/TrainDataset/Kvasir")
    parser.add_argument("--test_path",        type=str, default="./dataset/TestDataset")
    parser.add_argument("--save_path",        type=str, default="./model_pth/SAMEG/")
    parser.add_argument("--sam_checkpoint",   type=str, default="",
                        help="Path to SAM ViT-H checkpoint. Leave empty to use placeholder.")
    parser.add_argument("--gastronet_weights",type=str, default="",
                        help="Path to GenstoNet DINOv2 weights. Leave empty to use random init.")

    # Model
    parser.add_argument("--embed_dim",  type=int, default=256)
    parser.add_argument("--num_heads",  type=int, default=8)

    # Training
    parser.add_argument("--epoch",      type=int,   default=100)
    parser.add_argument("--batchsize",  type=int,   default=8)
    parser.add_argument("--trainsize",  type=int,   default=352)
    parser.add_argument("--lr",         type=float, default=1e-4)
    parser.add_argument("--clip",       type=float, default=0.5)
    parser.add_argument("--num_workers",type=int,   default=4)
    parser.add_argument("--eval_every", type=int,   default=5,
                        help="Run validation every N epochs")

    opt = parser.parse_args()
    os.makedirs(opt.save_path, exist_ok=True)
    main(opt)
