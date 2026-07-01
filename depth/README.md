# Depth Estimation / Integration (`depth`)

This folder manages experiments that either predict depth maps from monocular images or utilize pre-existing depth priors to enhance semantic segmentation.

## Architectures Investigated
- **Segformer**: The `train_segformer.py` script heavily utilizes the hierarchical transformer to process multi-scale features, crucial for interpreting relative object depths.
- **PVTv2**: Baseline hierarchical vision transformer for depth feature extraction.

## Logs & Evaluation
The training evaluations for these models are stored in the `Segformer_logs` and `Segformer_gastronet_test_logs` subdirectories, logging metrics as the network learns 3D spatial representations.
