import os
from PIL import Image
import torch.utils.data as data
import torchvision.transforms as transforms
import numpy as np
import random
import torch

class PolypDataset(data.Dataset):
    """
    Dataloader for polyp segmentation tasks with precomputed SAM masks and Depth maps.
    Returns: (image, gt, depth, sam_mask)
    """
    def __init__(self, image_root, gt_root, sam_root, depth_root, trainsize, augmentations):
        self.trainsize = trainsize
        self.augmentations = augmentations
        self.sam_root = sam_root
        self.depth_root = depth_root

        # 1. Load file lists
        self.images = sorted([os.path.join(image_root, f) for f in os.listdir(image_root) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
        self.gts = sorted([os.path.join(gt_root, f) for f in os.listdir(gt_root) if f.lower().endswith(('.png', '.jpg'))])
        self.depths = sorted([os.path.join(depth_root, f) for f in os.listdir(depth_root) if f.lower().endswith(('.png', '.jpg'))])
        
        # 2. Filter checks
        self.filter_files()
        self.size = len(self.images)

        # 3. Define Base Transforms (Resize, Tensor, Normalize)
        # Note: We handle random flips/rotations manually in __getitem__ to ensure sync
        self.img_transform = transforms.Compose([
            transforms.Resize((self.trainsize, self.trainsize)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])])

        self.gt_transform = transforms.Compose([
            transforms.Resize((self.trainsize, self.trainsize)),
            transforms.ToTensor()])
            
        # Depth is usually grayscale [0,1], treated like a mask for resizing
        self.depth_transform = transforms.Compose([
            transforms.Resize((self.trainsize, self.trainsize)),
            transforms.ToTensor()])

    def __getitem__(self, index):
        # A. Load Paths
        image_path = self.images[index]
        gt_path = self.gts[index]
        depth_path = self.depths[index]

        # B. Load Images (PIL)
        image = self.rgb_loader(image_path)
        gt = self.binary_loader(gt_path)
        depth = self.binary_loader(depth_path)

        # C. Load SAM Mask (.npy)
        # filename matching: gt filename -> .npy
        gt_filename = os.path.basename(gt_path)
        file_id = os.path.splitext(gt_filename)[0]
        sam_mask_path = os.path.join(self.sam_root, file_id + '.npy')
        
        if os.path.exists(sam_mask_path):
            sam_mask_np = np.load(sam_mask_path)
            # Handle shape (1, H, W) -> (H, W)
            if sam_mask_np.ndim == 3 and sam_mask_np.shape[0] == 1:
                sam_mask_np = sam_mask_np[0]
            sam_mask = Image.fromarray(sam_mask_np.astype(np.uint8))
        else:
            # Fallback if SAM mask missing: black mask
            sam_mask = Image.new('L', gt.size, 0)

        # D. Synchronized Augmentation
        # We apply the same random operations to all 4 inputs
        if self.augmentations == 'True' or self.augmentations is True:
            # Random Horizontal Flip
            if random.random() > 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                gt = gt.transpose(Image.FLIP_LEFT_RIGHT)
                depth = depth.transpose(Image.FLIP_LEFT_RIGHT)
                sam_mask = sam_mask.transpose(Image.FLIP_LEFT_RIGHT)
            
            # Random Vertical Flip
            if random.random() > 0.5:
                image = image.transpose(Image.FLIP_TOP_BOTTOM)
                gt = gt.transpose(Image.FLIP_TOP_BOTTOM)
                depth = depth.transpose(Image.FLIP_TOP_BOTTOM)
                sam_mask = sam_mask.transpose(Image.FLIP_TOP_BOTTOM)
                
            # Random Rotation (90 degrees)
            if random.random() > 0.5:
                image = image.transpose(Image.ROTATE_90)
                gt = gt.transpose(Image.ROTATE_90)
                depth = depth.transpose(Image.ROTATE_90)
                sam_mask = sam_mask.transpose(Image.ROTATE_90)

        # E. Final Transforms (Resize -> Tensor)
        image = self.img_transform(image)
        gt = self.gt_transform(gt)
        depth = self.depth_transform(depth)
        sam_mask = self.gt_transform(sam_mask)

        return image, gt, depth, sam_mask

    def filter_files(self):
        # Basic sanity check
        assert len(self.images) == len(self.gts),f"Mismatch Error: Found {len(self.images)} images but {len(self.gts)} masks!"
        if len(self.depths) > 0:
            assert len(self.images) == len(self.depths), f"Mismatch Error: Found {len(self.images)} images but {len(self.depths)} depths!"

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


class test_dataset:
    """
    Test Dataset (Simple: Image, GT, Name)
    """
    def __init__(self, image_root, gt_root, testsize):
        self.testsize = testsize
        self.images = sorted([os.path.join(image_root, f) for f in os.listdir(image_root) if f.endswith(('.jpg', '.png'))])
        self.gts = sorted([os.path.join(gt_root, f) for f in os.listdir(gt_root) if f.endswith(('.tif', '.png', '.jpg'))])
        
        self.transform = transforms.Compose([
            transforms.Resize((self.testsize, self.testsize)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])])
        self.gt_transform = transforms.ToTensor()
        self.size = len(self.images)
        self.index = 0

    def load_data(self):
        image = self.rgb_loader(self.images[self.index])
        image = self.transform(image).unsqueeze(0)
        gt = self.binary_loader(self.gts[self.index])
        
        name = os.path.basename(self.images[self.index])
        if name.endswith('.jpg'):
            name = name.split('.jpg')[0]
        elif name.endswith('.png'):
            name = name.split('.png')[0]
            
        self.index += 1
        return image, gt, name

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('L')
