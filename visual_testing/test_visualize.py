import torch
import torch.nn.functional as F
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image
from wavelet_pvt import PolypPVT
from dotenv import load_dotenv

load_dotenv()
BASE_PATH = os.getenv("BASE_PATH")


def save_visualization(vis_dict, save_path):
    """Saves tensors in vis_dict as images to save_path."""
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    for k, v in vis_dict.items():
        if v is None:
            continue

        # Take the first item in batch
        t = v[0].detach().cpu()

        # Handle 3D inputs (Images) vs 3D features
        if k == "01_Input_Image":
            # Denormalize if needed, here just basic saving
            img_np = t.permute(1, 2, 0).numpy()
            img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)
            plt.imsave(os.path.join(save_path, f'{k}.png'), img_np)
        else:
            # For features, average across channels to get a heatmap
            if t.dim() == 3:  # C, H, W
                heatmap = torch.mean(t, dim=0).numpy()
            else:  # H, W (edge maps sometimes)
                heatmap = t.numpy()

            # Normalize to 0-1 for visualization
            heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
            plt.imsave(os.path.join(save_path, f'{k}.png'), heatmap, cmap='jet')


def test_one_image(model, dataset_path, dataset_name, save_root):
    image_root = os.path.join(dataset_path, dataset_name, 'images')
    if not os.path.exists(image_root):
        print(f"Skipping {dataset_name}, path not found: {image_root}")
        return

    images = os.listdir(image_root)
    if len(images) == 0:
        return

    # Select the first image
    img_name = images[0]
    img_path = os.path.join(image_root, img_name)

    # Preprocessing
    transform = transforms.Compose([
        transforms.Resize((352, 352)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    img = Image.open(img_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).cuda()  # Add batch dim

    # Inference with visualization
    print(f"Processing {dataset_name}: {img_name}")
    vis_dict = model(img_tensor, visualize=True)

    # Save results
    save_folder = os.path.join(save_root, dataset_name, img_name.split('.')[0])
    save_visualization(vis_dict, save_folder)
    print(f"Saved visualizations to {save_folder}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_path', type=str, default='./dataset/TestDataset/', help='path to testing dataset')
    parser.add_argument('--pth_path', type=str, default='./model_pth/PolypPVT/PolypPVT_best.pth',
                        help='path to weights')
    parser.add_argument('--save_path', type=str, default='./visual_results/', help='path to save visuals')
    opt = parser.parse_args()

    # Load Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = PolypPVT(channel=32).to(device)

    if os.path.exists(opt.pth_path):
        model.load_state_dict(torch.load(opt.pth_path, map_location=device))
        print(f"Loaded weights from {opt.pth_path}")
    else:
        print("Weight file not found. Running with random weights (for structure testing).")

    model.eval()

    datasets = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']

    with torch.no_grad():
        for dataset in datasets:
            test_one_image(model, opt.test_path, dataset, opt.save_path)

    print("Done.")



# python test_visualize.py --test_path "/home/pkc/MM/SAMEG-Polyp-Segmentation/dataset/TestDatatset" --pth_path "/home/pkc/MM/SAMEG-Polyp-Segmentation/model_pth/wave1/PolypPVT_best.pth" --save_path "/home/pkc/MM/SAMEG-Polyp-Segmentation/results/visual_results/wavelet_after_sobel"
