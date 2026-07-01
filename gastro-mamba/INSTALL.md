# SAMEG-Polyp-Segmentation Installation Guide

This document provides complete instructions for installing and running SAMEG-Polyp-Segmentation on Linux/HPC systems.

---

# Table of Contents

- System Requirements
- Hardware Requirements
- Software Requirements
- Project Structure
- Clone Repository
- Create Conda Environment
- Install PyTorch
- Install Project Dependencies
- Install Segment Anything
- Install Mamba-SSM
- Compile CUDA Extension
- Verify Installation
- Configure SLURM
- Start Training

---

# 1. System Requirements

The repository has been tested on:

| Component | Version |
|------------|----------|
| Ubuntu | 22.04 / 24.04 |
| Python | 3.10 |
| CUDA Toolkit | 12.8 |
| GCC | 13.x |
| PyTorch | 2.6.0 + CUDA 12.4 |
| GPU | NVIDIA H100 |

---

# 2. Hardware Requirements

Recommended

- NVIDIA GPU (Ampere/Hopper)
- Minimum 24 GB GPU memory
- CUDA-compatible driver
- 16 GB RAM
- Linux operating system

---

# 3. Clone Repository

```bash
git clone <repository-url>

cd SAMEG-Polyp-Segmentation
```

---

# 4. Create Conda Environment

```bash
conda create -n urban_env python=3.10 -y

conda activate urban_env
```

Verify

```bash
python --version
```

Expected

```
Python 3.10.x
```

---

# 5. Install PyTorch

Install

```bash
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0
```

Verify

```bash
python - <<EOF
import torch
print(torch.__version__)
print(torch.version.cuda)
EOF
```

Expected

```
2.6.0+cu124
12.4
```

---

# 6. Install General Dependencies

```bash
pip install \
numpy \
scipy \
opencv-python \
matplotlib \
einops \
timm \
transformers==4.44.2 \
huggingface_hub \
albumentations \
scikit-image \
tensorboardX \
medpy \
pillow \
fvcore \
iopath \
yacs
```

---

# 7. Install Segment Anything

```bash
pip install git+https://github.com/facebookresearch/segment-anything.git
```

Verify

```bash
python - <<EOF
import segment_anything
print("segment_anything OK")
EOF
```

---

# 8. Install Mamba-SSM

Clone

```bash
cd ~

git clone https://github.com/state-spaces/mamba.git

cd mamba

git checkout v2.2.5
```

Compile

```bash
pip install .
```

If compilation succeeds, verify

```bash
python - <<EOF
import mamba_ssm
print("mamba_ssm OK")
EOF
```

---

# 9. Compile selective_scan_cuda

If required

```bash
python setup.py build_ext --inplace
```

Copy generated library

```bash
cp selective_scan_cuda*.so \
$CONDA_PREFIX/lib/python3.10/site-packages/
```

Verify

```bash
python - <<EOF
import selective_scan_cuda
print("selective_scan_cuda OK")
EOF
```

---

# 10. Verify Environment

Run

```bash
python - <<EOF
import torch
import selective_scan_cuda
import mamba_ssm
import timm
import segment_anything

print("Torch:",torch.__version__)
print("CUDA :",torch.version.cuda)

print("Everything OK!")
EOF
```

Expected

```
Torch: 2.6.0+cu124

CUDA : 12.4

Everything OK!
```

---

# 11. HPC Environment

Load modules

```bash
module purge

module load compilers/anaconda3-2024.06

module load libs/cuda-12.8
```

Activate environment

```bash
source /apps/compilers/anaconda3-2024.06/etc/profile.d/conda.sh

conda activate urban_env
```

Ensure Conda Python is used

```bash
export PATH=$CONDA_PREFIX/bin:$(echo $PATH | sed "s#$CONDA_PREFIX/bin:##")

hash -r
```

---

# 12. CUDA Environment Variables

```bash
export CUDA_HOME=/apps/libs/cuda-12.8

export PATH=$CUDA_HOME/bin:$PATH

export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```

---

# 13. Python Path

Because mamba-ssm is compiled locally

```bash
export PYTHONPATH=/home/user1/mamba:$PYTHONPATH
```

---

# 14. Verify Python

```bash
which python

python --version
```

Expected

```
/home/user1/.conda/envs/urban_env/bin/python

Python 3.10.x
```

---

# 15. Dataset Layout

```
dataset/

    TrainDataset/

        images/

        masks/

    TestDataset/

        images/

        masks/
```

---

# 16. Checkpoints

Place

```
sam_vit_b_01ec64.pth
```

inside

```
checkpoints/
```

Place

```
dinov2.pth
```

inside

```
depth/weights/gastronet/
```

---

# 17. Launch Training

```bash
python train_sameg.py \
--train_path ../dataset/TrainDataset \
--test_path ../dataset/TestDataset \
--sam_checkpoint ../checkpoints/sam_vit_b_01ec64.pth \
--gastronet_weights ../depth/weights/gastronet/dinov2.pth \
--epoch 100 \
--batchsize 8
```

---

# 18. Verify GPU

```bash
nvidia-smi
```

Verify PyTorch

```bash
python - <<EOF
import torch

print(torch.cuda.is_available())

print(torch.cuda.get_device_name(0))
EOF
```

---

# 19. Save Environment

```bash
conda env export > environment.yml
```

```bash
pip freeze > requirements.txt
```

---

# 20. Next Steps

If installation succeeds, refer to

```
docs/TROUBLESHOOTING.md
```

for common installation and runtime issues.

For known limitations and frequently encountered problems, see

```
docs/KNOWN_ISSUES.md
```