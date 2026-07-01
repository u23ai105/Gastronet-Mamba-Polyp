import os
import argparse
import numpy as np
import cv2
from tqdm import tqdm
import torch

from segment_anything import sam_model_registry, SamAutomaticMaskGenerator


def save_mask(mask, out_path, save_mode="npy"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if save_mode == "npy":
        np.save(out_path, mask)
    elif save_mode == "png":
        cv2.imwrite(out_path, (mask * 255).astype(np.uint8))


def generate_masks_for_folder(image_dir, out_dir, mask_generator, save_mode="npy", batch_size=8):
    os.makedirs(out_dir, exist_ok=True)
    all_image_files = sorted([f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

    # ---------------------------------------------------------
    # RESUME LOGIC: Filter out images that already have a mask
    # ---------------------------------------------------------
    pending_files = []
    ext = ".npy" if save_mode == "npy" else ".png"
    
    for f in all_image_files:
        expected_mask_name = os.path.splitext(f)[0] + ext
        expected_mask_path = os.path.join(out_dir, expected_mask_name)
        
        # Only add to the processing list if the mask DOES NOT exist
        if not os.path.exists(expected_mask_path):
            pending_files.append(f)

    if len(pending_files) == 0:
        print(f"✅ All {len(all_image_files)} masks already exist in {out_dir}. Skipping generation.")
        return

    already_done = len(all_image_files) - len(pending_files)
    if already_done > 0:
        print(f"🔄 Resuming... Skipped {already_done} existing masks. Processing remaining {len(pending_files)} images.")
    # ---------------------------------------------------------

    for i in tqdm(range(0, len(pending_files), batch_size), desc=f"Processing {image_dir}"):
        batch_files = pending_files[i:i + batch_size]
        images = []
        valid_files = []
        
        for f in batch_files:
            img_path = os.path.join(image_dir, f)
            image = cv2.imread(img_path)
            if image is None:
                print(f"⚠️  Warning: Could not read {img_path}")
                continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            images.append(image)
            valid_files.append(f)
            
        if not images:
            continue

        batch_masks_list = [mask_generator.generate(img) for img in images]

        for f, masks, image in zip(valid_files, batch_masks_list, images):
            out_path = os.path.join(out_dir, os.path.splitext(f)[0] + (".npy" if save_mode == "npy" else ".png"))
            mask_union = np.zeros(image.shape[:2], dtype=np.uint8)
            for m in masks:
                mask_union = np.logical_or(mask_union, m["segmentation"]).astype(np.uint8)
            save_mask(mask_union, out_path, save_mode)


def sort_folder(folder):
    """Sort all files in a folder alphabetically, avoiding double-renaming."""
    files = sorted(os.listdir(folder))
    for idx, filename in enumerate(files):
        # Prevent double-renaming (e.g., if a file is already named 000000_image.png)
        if len(filename) > 7 and filename[:6].isdigit() and filename[6] == '_':
            continue
            
        src = os.path.join(folder, filename)
        dst = os.path.join(folder, f"{idx:06d}_{filename}")
        os.rename(src, dst)


def main(args):
    sam = sam_model_registry[args.model_type](checkpoint=args.checkpoint)
    sam.to(device=args.device)
    mask_generator = SamAutomaticMaskGenerator(sam)

    datasets = [
       #"SBU-shadow",
       # "ISTD_Dataset"
       # "CVC-300",
       # "CVC-ColonDB",
       # "ETIS-LaribPolypDB"
       # "COD10K"
        "CAMO"
    ]
    levels = [
         "train",
       #  "test"
    ]

    for dataset_name in datasets:
      for level in levels:
        img_dir = os.path.join(args.dataset_root, "cam-OD", dataset_name, level, "image")
        out_dir = os.path.join(args.dataset_root, "cam-OD", dataset_name, level, "sam_masks")

        if os.path.exists(img_dir):
            print(f"🟢 Generating SAM masks for {dataset_name} ({level}) ...")
            generate_masks_for_folder(img_dir, out_dir, mask_generator, args.save_mode, args.batch_size)

            # Sort images and masks
            print(f"🔹 Sorting images and masks for {dataset_name} ({level}) ...")
            sort_folder(img_dir)
            sort_folder(out_dir)
        else:
            print(f"⚠️  Folder {img_dir} not found.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=str, default="/home/pkc/MM/SAMEG-Polyp-Segmentation/dataset/",
                        help="Root folder containing TestDataset subfolders")
    parser.add_argument("--model_type", type=str, default="vit_b", choices=["vit_b", "vit_l", "vit_h"])
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to SAM .pth checkpoint")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--save_mode", type=str, default="npy", choices=["npy", "png"],
                        help="Save masks as npy (for training) or png (for visualization)")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Number of images to process in a batch")
    args = parser.parse_args()
    main(args)
