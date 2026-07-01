import os
from PIL import Image
import torch.utils.data as data
import torchvision.transforms as transforms
import numpy as np
import random
import torch

class PolypDataset(data.Dataset):
    """
    Dataloader for polyp segmentation tasks with precomputed SAM masks
    """
    def __init__(self, image_root, gt_root, sam_root, trainsize, augmentations, depth_root=None):
        self.trainsize = trainsize
        self.augmentations = augmentations
        self.sam_root = sam_root
        self.depth_root = depth_root

        self.images = [os.path.join(image_root, f) for f in os.listdir(image_root) if f.endswith('.jpg') or f.endswith('.png')]
        self.gts = [os.path.join(gt_root, f) for f in os.listdir(gt_root) if f.endswith('.png')]
        self.images = sorted(self.images)
        self.gts = sorted(self.gts)

        # if self.sam_root:
        #     self.sam_masks = sorted([os.path.join(sam_root, f) for f in os.listdir(sam_root)])
        # else:
        #     self.sam_masks = None

        self.filter_files()
        self.size = len(self.images)

        # transforms
        if self.augmentations == 'True':
            print('Using RandomRotation, RandomFlip')
            self.img_transform = transforms.Compose([
                transforms.RandomRotation(90),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.Resize((self.trainsize, self.trainsize)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])])
            self.gt_transform = transforms.Compose([
                transforms.RandomRotation(90),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.Resize((self.trainsize, self.trainsize)),
                transforms.ToTensor()])
        else:
            print('no augmentation')
            self.img_transform = transforms.Compose([
                transforms.Resize((self.trainsize, self.trainsize)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])])
            self.gt_transform = transforms.Compose([
                transforms.Resize((self.trainsize, self.trainsize)),
                transforms.ToTensor()])

    def __getitem__(self, index):
        image_path = self.images[index]
        gt_path = self.gts[index]

        image = self.rgb_loader(image_path)
        gt = self.binary_loader(gt_path)

        # Load precomputed SAM mask (filename should match gt)
        sam_mask_path = os.path.join(
            self.sam_root,
            os.path.splitext(os.path.basename(gt_path))[0] + '.npy'
        )
        sam_mask = np.load(sam_mask_path)
        if sam_mask.ndim == 3 and sam_mask.shape[0] == 1:
            sam_mask = sam_mask[0]
        sam_mask = Image.fromarray(sam_mask.astype(np.uint8))
        
        # Load Depth Map if available
        if self.depth_root:
             # Assuming depth images have similar naming convention
            depth_path = os.path.join(
                self.depth_root,
                os.path.basename(gt_path) # Assuming png/jpg match
            )
            # Check if extension mismatch (e.g. depth might be jpg while gt is png)
            # For now assuming identical basename. If specific format is needed, adjust here.
            # Assuming depth is grayscale image
            if not os.path.exists(depth_path):
                 # Fallback try changing extension if needed, or error out. 
                 # For safety, let's assume strict naming.
                 pass
            
            depth = self.binary_loader(depth_path)
        else:
            depth = None

        # apply same random seed so augmentations are aligned
        seed = np.random.randint(2147483647)
        random.seed(seed)
        torch.manual_seed(seed)
        image = self.img_transform(image)

        random.seed(seed)
        torch.manual_seed(seed)
        gt = self.gt_transform(gt)

        random.seed(seed)
        torch.manual_seed(seed)
        sam_mask = self.gt_transform(sam_mask)

        if depth is not None:
            random.seed(seed)
            torch.manual_seed(seed)
            depth = self.gt_transform(depth)
            return image, gt, depth, sam_mask
        
        return image, gt, sam_mask

    def filter_files(self):
        assert len(self.images) == len(self.gts)
        images, gts = [], []
        for img_path, gt_path in zip(self.images, self.gts):
            img = Image.open(img_path)
            gt = Image.open(gt_path)
            if img.size == gt.size:
                images.append(img_path)
                gts.append(gt_path)
        self.images = images
        self.gts = gts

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


def get_loader(image_root, gt_root, sam_root, batchsize, trainsize,
               shuffle=True, num_workers=4, pin_memory=True, augmentation=False, depth_root=None):
    dataset = PolypDataset(image_root, gt_root, sam_root, trainsize, augmentation, depth_root=depth_root)
    data_loader = data.DataLoader(dataset=dataset,
                                  batch_size=batchsize,
                                  shuffle=shuffle,
                                  num_workers=num_workers,
                                  pin_memory=pin_memory)
    return data_loader


class test_dataset:
    def __init__(self, image_root, gt_root, testsize):
        self.testsize = testsize
        self.images = [os.path.join(image_root, f) for f in os.listdir(image_root) if f.endswith('.jpg') or f.endswith('.png')]
        self.gts = [os.path.join(gt_root, f) for f in os.listdir(gt_root) if f.endswith('.tif') or f.endswith('.png')]
        self.images = sorted(self.images)
        self.gts = sorted(self.gts)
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
            name = name.split('.jpg')[0] + '.png'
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
