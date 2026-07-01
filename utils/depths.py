import os
import cv2
import torch
import numpy as np
import glob
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from PIL import Image
from dotenv import load_dotenv

load_dotenv()

# --- Configuration ---
# Match these paths to your existing dataset structure
#TRAIN_ROOT = '/home/pkc/MM/SAMEG-Polyp-Segmentation/dataset/shadow/'
TEST_ROOT = '/home/pkc/MM/SAMEG-Polyp-Segmentation/dataset/cam-OD/'

# Sub-datasets in TestDataset (based on your code)
#TEST_SUBSETS = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']
#TEST_SUBSETS=['BlurDatasetImage','EBD_blur']
#TEST_SUBSETS=['SBU-shadow']
TEST_SUBSETS=['CAMO']

# Model Checkpoint
MODEL_ID = "depth-anything/Depth-Anything-V2-Large-hf"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def setup_model():
    print(f"Loading Depth-Anything-V2 from {MODEL_ID} to {DEVICE}...")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).to(DEVICE)
    model.eval()
    return processor, model


def process_and_save(image_path, save_path, processor, model):
    """
    Reads an image, infers depth, normalizes it to 0-255, and saves as PNG.
    """
    try:
        # 1. Load Image
        # Open with PIL to handle RGB correctly for transformers
        image = Image.open(image_path).convert("RGB")

        # 2. Preprocess
        inputs = processor(images=image, return_tensors="pt").to(DEVICE)

        # 3. Inference
        with torch.no_grad():
            outputs = model(**inputs)
            predicted_depth = outputs.predicted_depth

        # 4. Interpolate to original size
        # prediction is usually smaller; resize back to original image dims
        prediction = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=image.size[::-1],  # PIL is (W, H), torch interpolate needs (H, W)
            mode="bicubic",
            align_corners=False,
        )

        # 5. Normalize (0-255) for saving as grayscale image
        depth_tensor = prediction.squeeze().cpu().numpy()

        # Min-Max Normalization: 0 = Furthest, 255 = Closest
        depth_min = depth_tensor.min()
        depth_max = depth_tensor.max()

        # Avoid division by zero
        if depth_max - depth_min > 1e-8:
            depth_normalized = (depth_tensor - depth_min) / (depth_max - depth_min)
        else:
            depth_normalized = np.zeros_like(depth_tensor)

        depth_uint8 = (depth_normalized * 255.0).astype(np.uint8)

        # 6. Save
        # Ensure directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cv2.imwrite(save_path, depth_uint8)

    except Exception as e:
        print(f"Error processing {image_path}: {e}")


def main():
    processor, model = setup_model()

    # --- 1. Process TrainDataset ---
    # Structure: ./dataset/TrainDataset/images/*.png
   # train_img_dir = os.path.join(TRAIN_ROOT, 'images')
   # train_depth_dir = os.path.join(TRAIN_ROOT, 'depths')  # We create this folder

   # if os.path.exists(train_img_dir):
   #     print(f"\nProcessing Train Dataset: {train_img_dir}")
   #     images = glob.glob(os.path.join(train_img_dir, '*.*'))  # png, jpg, etc.

   #     for img_path in tqdm(images):
   #         # Construct save path
   #         filename = os.path.basename(img_path)
   #        save_path = os.path.join(train_depth_dir, filename)

   #       # Skip if already exists (optional, saves time on restart)
   #         if not os.path.exists(save_path):
   #             process_and_save(img_path, save_path, processor, model)
   # else:
     #   print(f"Warning: Train directory not found at {train_img_dir}")

    # --- 2. Process TestDataset ---
    # Structure: ./dataset/TestDataset/<Subset>/images/*.png
    #print(f"\nProcessing Test Datasets...")

    for subset in TEST_SUBSETS:
      for level in ['train','test']:
        subset_img_dir = os.path.join(TEST_ROOT, subset,level, 'image')
        subset_depth_dir = os.path.join(TEST_ROOT, subset,level, 'depths')  # We create this

        if os.path.exists(subset_img_dir):
            print(f"  > Processing subset: {subset}")
            images = glob.glob(os.path.join(subset_img_dir, '*.*'))

            for img_path in tqdm(images, leave=False):
                filename = os.path.basename(img_path)
                save_path = os.path.join(subset_depth_dir, filename)

                if not os.path.exists(save_path):
                    process_and_save(img_path, save_path, processor, model)
        else:
            # Sometmes 'test' folder doesn't exist or specific subsets are missing
            pass

    print("\nDone! All depth maps generated.")


if __name__ == "__main__":
    main()
