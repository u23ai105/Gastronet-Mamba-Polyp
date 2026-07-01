# Model Architectures (`scripts_models`)

This directory houses the core vision transformer architectures used as the backbone encoders for our polyp segmentation models.

## Overview of Models

### 1. `pvt.py` (Pyramid Vision Transformer v1)
The standard Pyramid Vision Transformer (PVT) introduces a hierarchical structure to the standard Vision Transformer (ViT). By progressively shrinking the spatial resolution of the feature maps, it inherently extracts multi-scale feature representations. This is crucial for dense prediction tasks like segmentation, where both global context and fine-grained local details are needed to accurately delineate polyp boundaries.

### 2. `pvtv2.py` (Pyramid Vision Transformer v2)
PVTv2 builds upon the original PVT by introducing three key improvements:
- **Overlapping Patch Embedding:** Reduces the loss of local continuity that happens during non-overlapping patch tokenization.
- **Convolutional Feed-Forward Networks:** Enhances the extraction of local features and positional information.
- **Linear Complexity Attention:** Significantly reduces the computational overhead of self-attention mechanisms, making the model faster and less memory-intensive without sacrificing performance.

These backbones act as the primary feature extractors, whose outputs are then passed to specialized decoders (like those in our wavelet experiments) to generate the final segmentation masks.
