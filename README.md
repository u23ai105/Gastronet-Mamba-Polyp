This repository presents an experimental implementation that enhances the Polyp-PVT architecture with guidance from the Segment Anything Model (SAM).

Since no official code exists for combining these specific methods, this project was created to provide a functional starting point for researchers interested in exploring this approach. The implementation is built upon the robust and well-established Polyp-PVT architecture.

Core Idea: The model uses Polyp-PVT with a pvt_v2_b0 backbone. During training, a guidance loss is calculated between the model's feature embeddings and feature embeddings derived from pre-computed SAM masks, helping the model learn better representations. During inference, only the lightweight Polyp-PVT model is used.

<img src="https://raw.githubusercontent.com/DengPingFan/Polyp-PVT/main/Figs/visual.gif" width="100%" />

1. Introduction
This work is heavily based on the original Polyp-PVT, a model that uses a Pyramid Vision Transformer (PVT) encoder to learn powerful and robust representations for polyp segmentation. It introduces three key modules:

Cascaded Fusion Module (CFM): Collects semantic and location information from high-level features.

Camouflage Identification Module (CIM): Captures disguised polyp information in low-level features.

Similarity Aggregation Module (SAM): Fuses cross-level features effectively.

This implementation integrates the additional SAM-based guidance mechanism during the training phase to further improve the model's learning process.

2. Framework Overview
The base architecture follows the original Polyp-PVT model. The SAM-guidance is an additional component used only during training to compute a guidance loss and is not part of the model during inference.

3. Usage
3.1. Environment Setup
It is recommended to use conda to create a virtual environment.

Bash

# Clone the repository
git clone <your-github-repo-link>
cd <your-repo-name>

# Create and activate conda environment
conda create -n polyp python=3.8
conda activate polyp

# Install dependencies
pip install torch torchvision
pip install numpy opencv-python matplotlib scipy timm python-dotenv
This project has been tested with Python 3.8 and PyTorch 1.9+.

3.2. Data and Model Preparation
Dataset: Download the required training and testing datasets (e.g., Kvasir-SEG, CVC-ClinicDB, etc.) and organize them in the ./dataset/ directory as follows:

./dataset/
├── TrainDataset/
│   ├── images/
│   │   ├── 1.png
│   │   └── ...
│   └── masks/
│       ├── 1.png
│       └── ...
└── TestDataset/
    ├── Kvasir/
    │   ├── images/
    │   └── masks/
    ├── CVC-ClinicDB/
    │   ├── images/
    │   └── masks/
    └── ...
Pretrained Backbone: Download the pretrained weights for pvt_v2_b0.pth (you can find it from the original PVTv2 repositories) and place the file in the ./pretrained_pth/ directory.

SAM Masks (Optional): To use the guidance loss, you need to pre-generate masks using the Segment Anything Model for your training dataset. Place these masks in a directory and provide the path to the dataloader in Train.py. If this is not provided, the model will train without the guidance loss.

3.3. Training
The training script Train.py can be run directly. You can modify the arguments inside the script or pass them via the command line.

Bash

# Run training with default settings
python Train.py

# Run training with custom settings
python Train.py --epoch 150 --batchsize 8 --lr 1e-4 --train_save ./model_pth/MyPolypModel/
Training logs and model checkpoints will be saved to the directory specified by --train_save.

3.4. Testing
Use the Test.py script to evaluate your trained model. Make sure to update the --pth_path argument to point to your saved model checkpoint (e.g., the _best.pth file).

Bash

# Run testing on all datasets
python Test.py --pth_path ./model_pth/PolypPVT/PolypPVT_best.pth
Prediction maps will be saved in the ./result_map/ directory.

3.5. Evaluation
You can use standard segmentation metrics like Dice Coefficient, IoU, etc., to evaluate the saved prediction maps against the ground truth masks. We recommend using a simple Python-based evaluation script for this purpose.

4. Citation
If you find this code useful in your research, please consider citing the original Polyp-PVT paper. We also ask that you provide a link to this GitHub repository to acknowledge the implementation effort.

Code snippet

@article{dong2021polyp,
  title={Polyp-pvt: Polyp segmentation with pyramid vision transformers},
  author={Dong, Bo and Wang, Wenhai and Li, Jinpeng and Fan, Deng-Ping and Fu, Huazhu and Shao, Ling},
  journal={arXiv preprint arXiv:2108.06932},
  year={2021}
}
5. Acknowledgement
This project is built upon the excellent work from the official Polyp-PVT repository and other foundational projects like PraNet and EAGRNet. We are very grateful for their contributions to the community.

6. License
A license for this project has not yet been selected. All rights are reserved.