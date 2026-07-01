# Camouflage Object Detection (`cam-OD`)

This directory focuses on the **Camouflage Object Detection** task. The objective here is to segment objects that are visually blended into their surroundings, which is notoriously difficult compared to standard salient object detection.

## Architectures Investigated
- **Gastronet Variants (`train_gastronet_all_variants1.py`)**: Uses variations of our core segmentation architecture adapted to pick up highly subtle texture differences rather than strong edge priors.
- **Segformer (`train_segformer.py`)**: A purely transformer-based approach that is known for its strong global context, essential for identifying the entire structure of camouflaged objects.
- **PVTv2**: The Pyramid Vision Transformer provides the backbone for dense predictions.

## Top Results
Based on testing across standard datasets like `CAMO` and `COD10K`, the models optimize for the lowest **Balanced Error Rate (BER)**.

- **Best Logged BER Score**: `33.66%` (Extracted from run `test_gpu_job_output_18642.log`)
