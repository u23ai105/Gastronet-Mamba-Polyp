# Advanced Polyp Segmentation Pipeline

This repository hosts an advanced experimental implementation of polyp segmentation architectures. While originally built upon the robust Polyp-PVT architecture, this project has been heavily expanded to include wavelet-based edge guidance, topological loss calculations, and integration with the Segment Anything Model (SAM) for superior boundary delineation.

<img src="https://raw.githubusercontent.com/DengPingFan/Polyp-PVT/main/Figs/visual.gif" width="100%" />

## 1. Project Organization & Codebase

The codebase is modularized to facilitate clear experimentation and development:

- **`scripts_models/`**: Contains the core model definitions, specifically the `pvt.py` and `pvtv2.py` (Pyramid Vision Transformer) which serve as the hierarchical backbones for feature extraction. [Read more](./scripts_models/README.md)
- **`scripts_training/`**: Houses all standard (`Train.py`) and experimental training loops (e.g., `wave_train.py`). These scripts handle data loading, optimization, and multi-stage learning. [Read more](./scripts_training/README.md)
- **`scripts_wavelet_experiments/`**: Contains our novel architectures (e.g., `Wavelet_After_Sobel.py`). These models leverage Sobel edge maps, Discrete Wavelet Transforms (DWT) for high-frequency detail retention, and topological Euler Characteristic losses to prevent fragmented segmentations. [Read more](./scripts_wavelet_experiments/README.md)
- **`logs/`**: Raw standard output logs from training runs. [Read more](./logs/README.md)
- **`scripts_shell/`**: SLURM and bash wrappers used for HPC job scheduling.
- **`project_docs_logs/`**: Evaluative artifacts and raw code dumps.

## 2. Quantitative Results

Based on our extensive experimentation on V100/A100 GPUs, our models incorporating Wavelet Transforms and Sobel Edge Guidance consistently achieve state-of-the-art results. The table below represents the best-performing checkpoints extracted from our logs:

| Model Configuration | Kvasir | CVC-ClinicDB | CVC-300 | CVC-ColonDB | ETIS-LaribPolypDB | **Mean Dice** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wavelet Exp 1** | **0.9784** | **0.8521** | 0.8690 | 0.7501 | 0.6976 | **0.8295** |
| **Wavelet Exp 3** | 0.9803 | 0.8528 | 0.8681 | 0.7284 | **0.7172** | 0.8294 |
| **Wavelet Exp 2** | 0.9740 | 0.8514 | 0.8633 | **0.7556** | 0.7023 | 0.8294 |
| **Wavelet L2 Sobel** | 0.9724 | 0.8463 | **0.8698** | 0.7333 | 0.7229 | 0.8290 |

*(Metrics represent the Dice Coefficient calculated at the epoch with the highest overall Mean Dice Score across validation sets.)*

## 3. Usage & Setup

### 3.1. Environment Setup
It is recommended to use `conda` to create a virtual environment.

```bash
# Clone the repository
git clone <your-github-repo-link>
cd <your-repo-name>

# Create and activate conda environment
conda create -n polyp python=3.8
conda activate polyp

# Install dependencies
pip install torch torchvision
pip install numpy opencv-python matplotlib scipy timm python-dotenv
```

### 3.2. Data Preparation
Organize your datasets (Kvasir-SEG, CVC-ClinicDB, etc.) in the `./dataset/` directory:

```text
./dataset/
├── TrainDataset/
│   ├── images/
│   └── masks/
└── TestDataset/
    ├── Kvasir/
    ├── CVC-ClinicDB/
    └── ...
```

*Note: If utilizing SAM guidance, pre-generate masks using the Segment Anything Model and provide the path to the dataloader in your training script.*

### 3.3. Training
Select the appropriate script from `scripts_training/` depending on your desired architecture.

```bash
# Run baseline training
python scripts_training/Train.py --epoch 100 --batchsize 8 --lr 1e-4

# Run advanced wavelet training
python scripts_training/wave_train1.py --epoch 100 --batchsize 8
```

### 3.4. Testing
Use the testing script to evaluate your trained model checkpoints.

```bash
# Run testing on all datasets
python scripts_training/Test.py --pth_path ./model_pth/PolypPVT_best.pth
```

## 4. Citation and Acknowledgement
This work builds upon the foundational Polyp-PVT architecture. If you use this implementation, please cite the original authors:

```bibtex
@article{dong2021polyp,
  title={Polyp-pvt: Polyp segmentation with pyramid vision transformers},
  author={Dong, Bo and Wang, Wenhai and Li, Jinpeng and Fan, Deng-Ping and Fu, Huazhu and Shao, Ling},
  journal={arXiv preprint arXiv:2108.06932},
  year={2021}
}
```