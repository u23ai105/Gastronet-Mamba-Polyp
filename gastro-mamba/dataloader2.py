import os
from PIL import Image
import torch.utils.data as data
import torchvision.transforms as transforms
import numpy as np
import random
import torch

class test_dataset:
    """
    Test Dataset (Simple: Image, GT, Name)
    Dynamically handles mixed extensions (.jpg, .png, .tif, etc.)
    """
    def __init__(self, image_root, gt_root, testsize):
        self.testsize = testsize
        self.image_root = image_root
        self.gt_root = gt_root

        valid_exts = ('.jpg', '.jpeg', '.png', '.tif', '.bmp')

        def _match_key(filename: str) -> str:
            """Strip {6digit_index}_ prefix from image name to find the matching mask."""
            base = os.path.splitext(filename)[0]
            if '_' in base:
                prefix, rest = base.split('_', 1)
                if prefix.isdigit() and len(prefix) == 6:
                    return rest
            return base

        # Load all valid image files
        self.images = sorted([f for f in os.listdir(image_root) if f.lower().endswith(valid_exts)])

        # Map base filename → actual filename so extensions don't matter
        self.gt_map = {os.path.splitext(f)[0]: f for f in os.listdir(gt_root) if f.lower().endswith(valid_exts)}

        # Match images → GTs: try direct match first, then prefix-strip
        self.valid_pairs = []  # list of (image_filename, gt_filename)
        for img in self.images:
            direct_key = os.path.splitext(img)[0]
            strip_key  = _match_key(img)
            key = direct_key if direct_key in self.gt_map else (strip_key if strip_key in self.gt_map else None)
            if key is not None:
                self.valid_pairs.append((img, self.gt_map[key]))

        self.valid_images = [p[0] for p in self.valid_pairs]  # kept for backward compat

        self.transform = transforms.Compose([
            transforms.Resize((self.testsize, self.testsize)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])])
        self.gt_transform = transforms.ToTensor()
        self.size = len(self.valid_pairs)
        self.index = 0

    def load_data(self):
        img_name, gt_name = self.valid_pairs[self.index]
        base_name = os.path.splitext(img_name)[0]

        image_path = os.path.join(self.image_root, img_name)
        gt_path    = os.path.join(self.gt_root,    gt_name)

        image = self.rgb_loader(image_path)
        image = self.transform(image).unsqueeze(0)
        gt    = self.binary_loader(gt_path)

        self.index += 1
        return image, gt, base_name

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('L')


class PolypDataset(data.Dataset):
    """
    Dataloader for polyp/shadow segmentation tasks.
    Dynamically pairs Image, GT, Depth, and SAM masks regardless of file extension.
    """
    def __init__(self, image_root, gt_root, sam_root, depth_root, trainsize, augmentations):
        self.trainsize = trainsize
        self.augmentations = augmentations
        self.image_root = image_root
        self.gt_root = gt_root
        self.sam_root = sam_root
        self.depth_root = depth_root

        valid_exts = ('.jpg', '.jpeg', '.png', '.tif', '.bmp')

        # 1. Load all valid base images
        self.images = sorted([f for f in os.listdir(image_root) if f.lower().endswith(valid_exts)])

        # 2. Create dictionaries mapping (Base Name -> Actual Filename)
        self.gt_map = {os.path.splitext(f)[0]: f for f in os.listdir(gt_root) if f.lower().endswith(valid_exts)}
        
        self.depth_map = {}
        if os.path.exists(depth_root):
            self.depth_map = {os.path.splitext(f)[0]: f for f in os.listdir(depth_root) if f.lower().endswith(valid_exts)}

        # 3. Filter completely: Only keep images that have BOTH a GT mask and a Depth map
        self.valid_images = []
        for img_name in self.images:
            base_name = os.path.splitext(img_name)[0]
            if base_name in self.gt_map and base_name in self.depth_map:
                self.valid_images.append(img_name)

        self.size = len(self.valid_images)
        if self.size == 0:
            raise ValueError(f"CRITICAL ERROR: No matching Image, GT, and Depth pairs found in {image_root}! Check your filenames.")

        # 4. Define Transforms
        self.img_transform = transforms.Compose([
            transforms.Resize((self.trainsize, self.trainsize)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])])

        self.gt_transform = transforms.Compose([
            transforms.Resize((self.trainsize, self.trainsize)),
            transforms.ToTensor()])

        self.depth_transform = transforms.Compose([
            transforms.Resize((self.trainsize, self.trainsize)),
            transforms.ToTensor()])

    def __getitem__(self, index):
        # A. Safely get base name
        img_name = self.valid_images[index]
        base_name = os.path.splitext(img_name)[0]

        # B. Construct exact paths based on the mapped dictionaries
        image_path = os.path.join(self.image_root, img_name)
        gt_path = os.path.join(self.gt_root, self.gt_map[base_name])
        depth_path = os.path.join(self.depth_root, self.depth_map[base_name])

        # C. Load standard inputs
        image = self.rgb_loader(image_path)
        gt = self.binary_loader(gt_path)
        depth = self.binary_loader(depth_path)

        # D. Load SAM Mask robustly (.npy, .png, or .jpg)
        sam_mask_path_npy = os.path.join(self.sam_root, base_name + '.npy')
        sam_mask_path_png = os.path.join(self.sam_root, base_name + '.png')
        sam_mask_path_jpg = os.path.join(self.sam_root, base_name + '.jpg')

        if os.path.exists(sam_mask_path_npy):
            sam_mask_np = np.load(sam_mask_path_npy)
            if sam_mask_np.ndim == 3 and sam_mask_np.shape[0] == 1:
                sam_mask_np = sam_mask_np[0]
            sam_mask = Image.fromarray(sam_mask_np.astype(np.uint8))
        elif os.path.exists(sam_mask_path_png):
            sam_mask = self.binary_loader(sam_mask_path_png)
        elif os.path.exists(sam_mask_path_jpg):
            sam_mask = self.binary_loader(sam_mask_path_jpg)
        else:
            # Fallback to black mask if no SAM mask exists
            sam_mask = Image.new('L', gt.size, 0)

        # E. Synchronized Augmentation
        if self.augmentations == 'True' or self.augmentations is True:
            if random.random() > 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                gt = gt.transpose(Image.FLIP_LEFT_RIGHT)
                depth = depth.transpose(Image.FLIP_LEFT_RIGHT)
                sam_mask = sam_mask.transpose(Image.FLIP_LEFT_RIGHT)

            if random.random() > 0.5:
                image = image.transpose(Image.FLIP_TOP_BOTTOM)
                gt = gt.transpose(Image.FLIP_TOP_BOTTOM)
                depth = depth.transpose(Image.FLIP_TOP_BOTTOM)
                sam_mask = sam_mask.transpose(Image.FLIP_TOP_BOTTOM)

            if random.random() > 0.5:
                image = image.transpose(Image.ROTATE_90)
                gt = gt.transpose(Image.ROTATE_90)
                depth = depth.transpose(Image.ROTATE_90)
                sam_mask = sam_mask.transpose(Image.ROTATE_90)

        # F. Final Transforms
        image = self.img_transform(image)
        gt = self.gt_transform(gt)
        depth = self.depth_transform(depth)
        sam_mask = self.gt_transform(sam_mask)

        return image, gt, depth, sam_mask

    def filter_files(self):
        pass # The logic is now handled dynamically in __init__ using valid_images

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('L')

    def __len__(self):
        return self.size


def get_loader(image_root, gt_root, sam_root, depth_root, batchsize, trainsize,
               shuffle=True, num_workers=4, pin_memory=True, augmentation=False):

    dataset = PolypDataset(image_root, gt_root, sam_root, depth_root, trainsize, augmentation)

    data_loader = data.DataLoader(dataset=dataset,
                                  batch_size=batchsize,
                                  shuffle=shuffle,
                                  num_workers=num_workers,
                                  pin_memory=pin_memory)
    return data_loader
