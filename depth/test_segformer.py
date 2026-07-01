import torch
import torch.nn.functional as F
import os
import numpy as np
import cv2
from lib.polyp_segformer import PolypSegFormer
from utils.dataloader import test_dataset

# --- CONFIGURATION ---
TARGET_DATASETS = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']
TEST_PATH_ROOT = './dataset/TestDataset/'
SAVE_ROOT = './intermediate_results_baseline'
NUM_SAMPLES = 10 
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- BASELINE MODEL PATHS (without GastroNet) ---
# NOTE: These should be SegFormer baseline weights (use_gastronet=False)
# You need to train these first using train_segformer.py before running this test
# Expected structure: ./model_pth/segformer_baseline/{dataset}/PolypPVT_best_self.pth
MODEL_PATH_ROOT = './model_pth/segformer_baseline'

def save_visual(tensor, path, name, is_rgb=False, normalize=True):
    """Universal saver for tensors of any shape."""
    os.makedirs(path, exist_ok=True)
    t = tensor.detach().cpu()
    
    # Handle Embedding Vectors (1D or 2D non-spatial)
    if len(t.shape) == 2: # [B, C] -> Save as bar chart or text
        np.save(os.path.join(path, f"{name}.npy"), t.numpy())
        return

    # Handle Standard Feature Maps [B, C, H, W]
    if len(t.shape) == 4:
        if is_rgb: # RGB Output [B, 3, H, W]
            img = t.squeeze().permute(1, 2, 0).numpy()
            img = (img - img.min()) / (img.max() - img.min() + 1e-8)
            img = cv2.cvtColor(np.uint8(255 * img), cv2.COLOR_RGB2BGR)
        else: # Heatmap
            # Average across channels
            heatmap = torch.mean(t, dim=1).squeeze()
            # Ensure it's a 2D numpy array
            heatmap = heatmap.cpu().numpy() if heatmap.is_cuda else heatmap.numpy()
            # Ensure 2D shape
            if heatmap.ndim == 0 or heatmap.ndim == 1:
                return  # Skip scalar or 1D tensors
            if normalize:
                heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
            # Convert to uint8 and apply colormap
            heatmap_uint8 = np.uint8(255 * heatmap)
            img = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        
        cv2.imwrite(os.path.join(path, f"{name}.png"), img)

def register_baseline_hooks(model, captured_dict):
    """
    Registers hooks on the baseline model (without GastroNet components).
    Only captures layers that exist in the baseline architecture.
    """
    def get_hook(name):
        def hook(model, input, output):
            captured_dict[name] = output
        return hook

    # --- 1. SEGFORMER BACKBONE ---
    model.backbone.register_forward_hook(get_hook('01_Backbone_Output'))

    # --- 2. ATTENTION & TRANSLAYERS ---
    model.ca.register_forward_hook(get_hook('02a_ChannelAttention_Out'))
    model.sa.register_forward_hook(get_hook('02b_SpatialAttention_Out')) 
    
    model.Translayer2_1.register_forward_hook(get_hook('03a_Translayer_Stage2'))
    model.Translayer3_1.register_forward_hook(get_hook('03b_Translayer_Stage3'))
    model.Translayer4_1.register_forward_hook(get_hook('03c_Translayer_Stage4'))

    # --- 3. CFM INTERNALS (Deep Dive into Fusion) ---
    model.CFM.conv_upsample1.register_forward_hook(get_hook('04a_CFM_Upsample_Stage4'))
    model.CFM.conv_upsample2.register_forward_hook(get_hook('04b_CFM_Upsample_Stage4_x2'))
    model.CFM.conv_concat2.register_forward_hook(get_hook('04c_CFM_Concat_Stage3'))
    model.CFM.conv4.register_forward_hook(get_hook('04d_CFM_Final_Fusion'))

    # --- 4. SAM & PREDICTION HEADS ---
    model.Translayer2_0.register_forward_hook(get_hook('05a_SAM_Input_T2'))
    model.SAM_feature_agg.register_forward_hook(get_hook('05b_SAM_Aggregated'))
    
    model.out_CFM.register_forward_hook(get_hook('06a_Prediction_Head_1'))
    model.out_SAM.register_forward_hook(get_hook('06b_Prediction_Head_2'))

def run_baseline_deep_dive():
    print(f"{'='*30} STARTING BASELINE DEEP DIVE VISUALIZATION {'='*30}")
    
    # Initialize Baseline Model (use_gastronet=False)
    model = PolypSegFormer(use_gastronet=False).to(DEVICE)
    model.eval()

    # Register Hooks
    captured = {}
    register_baseline_hooks(model, captured)

    # Loop through Training Datasets (The 5 individual models)
    for train_ds in TARGET_DATASETS:
        # Construct the specific path to baseline weights
        # Adjust this path based on your actual baseline model storage
        weight_file = os.path.join(MODEL_PATH_ROOT, train_ds, 'PolypPVT_best_self.pth')
        
        if not os.path.exists(weight_file):
            print(f"   [Skipping] Baseline weights not found for: {train_ds}")
            continue

        print(f"\n>>> [Loading] Baseline weights trained on: {train_ds}")
        model.load_state_dict(torch.load(weight_file, map_location=DEVICE))

        # Loop through Test Datasets (Evaluate on everything)
        for test_ds in TARGET_DATASETS:
            img_root = os.path.join(TEST_PATH_ROOT, test_ds, 'images/')
            gt_root = os.path.join(TEST_PATH_ROOT, test_ds, 'masks/')
            if not os.path.exists(img_root): 
                continue

            loader = test_dataset(img_root, gt_root, 352)
            
            # Process strictly NUM_SAMPLES samples
            for i in range(min(NUM_SAMPLES, len(os.listdir(img_root)))):
                image, gt, name = loader.load_data()
                image = image.to(DEVICE)
                img_id = name.split('.')[0]
                
                # Save Path Structure:
                # ./intermediate_results_baseline/CVC-300/Kvasir/image_id/
                save_path = os.path.join(SAVE_ROOT, train_ds, test_ds, img_id)

                with torch.no_grad():
                    # Forward pass triggers hooks
                    p1, p2, _, _ = model(image)

                    # --- SAVE EVERY CAPTURED TENSOR ---
                    
                    # 1. Input & GT
                    os.makedirs(save_path, exist_ok=True)
                    gt.save(os.path.join(save_path, "00_Ground_Truth.png"))
                    
                    # 2. Loop over captured intermediate results
                    for layer_name, tensor in captured.items():
                        if isinstance(tensor, (list, tuple)):
                            for idx, t in enumerate(tensor):
                                if len(t.shape) == 4:
                                    save_visual(t, save_path, f"{layer_name}_idx{idx}")
                        else:
                            save_visual(tensor, save_path, layer_name)
                    
                    # 3. Final Prediction
                    pred = p2.sigmoid().cpu().squeeze().numpy()
                    pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
                    cv2.imwrite(os.path.join(save_path, "07_Final_Prediction.png"), np.uint8(255*pred))

            print(f"   [Processed] {test_ds}: {min(NUM_SAMPLES, len(os.listdir(img_root)))} samples")

    print(f"\n\n[DONE] All baseline intermediate results saved to: {SAVE_ROOT}")

if __name__ == "__main__":
    run_baseline_deep_dive()
