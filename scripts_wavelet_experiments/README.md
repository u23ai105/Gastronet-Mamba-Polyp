# Wavelet & Edge-Guidance Experiments (`scripts_wavelet_experiments`)

This directory contains advanced segmentation model definitions that incorporate frequency-domain transformations and explicit boundary priors to improve polyp delineation.

## Core Methodologies

### 1. Topological Loss (Euler Characteristics)
Scripts like **`Wavelet_After_Sobel.py`** calculate the Euler Characteristic Curve (ECC) of the predicted binary masks. By penalizing topological discrepancies between the ground truth and the prediction, the model learns to avoid holes and fragmented predictions, ensuring a single, cohesive polyp structure.

### 2. Edge Guidance (Sobel Filters)
We use a predefined, non-trainable Sobel filter (calculating gradients in the X and Y directions) to generate explicit edge maps from the feature representations.
- **`Wavelet_After_edge_map.py`** and **`Wavelet_After_Edge_Guidance.py`**: These architectures inject these edge maps back into the decoder stages, explicitly forcing the network to pay attention to sharp transitions which generally correspond to the polyp boundaries.

### 3. Discrete Wavelet Transforms (DWT)
Wavelet transforms separate feature maps into low-frequency (structural context) and high-frequency (edge and texture) components. 
- **`Wavelet_Before_Fusion.py`** and **`Wavelet_L2_After_Sobel.py`**: These models apply DWT either before or after edge map generation. By independently processing the high-frequency sub-bands, the network becomes highly sensitive to the fine boundaries of polyps, mitigating the typical boundary-blurring effect seen in standard Convolutional or Transformer-based upsampling.
