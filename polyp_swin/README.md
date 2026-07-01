# Swin Transformer for Polyp Segmentation (`polyp_swin`)

This directory tests the viability of the **Swin Transformer** (Shifted Window Transformer) in place of the PVT for polyp segmentation.

## Key Architectures
- **`swin_backbone.py`**: Implements the hierarchical Swin Transformer. Unlike standard ViTs, Swin computes self-attention within local windows and shifts these windows across layers, giving it linear computational complexity relative to image size.
- **`polyp_swin.py`**: The segmentation head and decoder built on top of the Swin encoder.

## Usage
Run `train.py` or submit `Train.sh` to begin the shifted-window based segmentation optimization.
