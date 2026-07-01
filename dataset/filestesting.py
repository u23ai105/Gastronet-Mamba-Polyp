import os

images_dir = './TrainDataset/images'
masks_dir = './TrainDataset/masks'
sam_masks_dir = './TrainDataset/sam_masks'

all_status = []

for img_file in os.listdir(images_dir):
    base_name = os.path.splitext(img_file)[0]

    mask_path = os.path.join(masks_dir, base_name + '.png')
    sam_mask_path = os.path.join(sam_masks_dir, base_name + '.npy')

    mask_status = "FOUND" if os.path.exists(mask_path) else "MISSING"
    sam_mask_status = "FOUND" if os.path.exists(sam_mask_path) else "MISSING"

    all_status.append((img_file, mask_status, sam_mask_status))

# Print results
print(f"{'Image':30} {'Mask':10} {'SAM Mask':10}")
print("-" * 55)
for img_file, mask_status, sam_mask_status in all_status:
    print(f"{img_file:30} {mask_status:10} {sam_mask_status:10}")
