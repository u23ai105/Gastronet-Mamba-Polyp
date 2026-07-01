# Known Issues

This document summarizes the most common issues encountered while installing or running SAMEG-Polyp-Segmentation and provides quick solutions.

---

# Table of Contents

1. Installation
2. PyTorch
3. CUDA
4. Mamba-SSM
5. Segment Anything
6. timm
7. Transformers
8. SLURM
9. Runtime Errors
10. Training Issues

---

# Installation

---

## Python Version

### Problem

```
Python 3.12 is being used.
```

### Check

```bash
python --version
```

### Expected

```
Python 3.10.x
```

### Fix

```bash
conda activate urban_env

export PATH=$CONDA_PREFIX/bin:$(echo $PATH | sed "s#$CONDA_PREFIX/bin:##")

hash -r
```

---

# PyTorch

---

## Wrong PyTorch Version

### Problem

```
ImportError

undefined symbol
```

### Check

```bash
python - <<EOF
import torch
print(torch.__version__)
print(torch.version.cuda)
EOF
```

### Expected

```
2.6.0+cu124

12.4
```

### Fix

Install the correct PyTorch version.

---

## CUDA Not Available

### Problem

```
torch.cuda.is_available()

False
```

### Check

```bash
python - <<EOF
import torch
print(torch.cuda.is_available())
EOF
```

### Fix

Verify

```
nvidia-smi
```

and load CUDA module.

---

# CUDA

---

## CUDA Version Mismatch

### Error

```
RuntimeError

The detected CUDA version

mismatches the version used to compile PyTorch.
```

### Cause

PyTorch and CUDA Toolkit versions differ.

### Fix

Use a PyTorch build compatible with your CUDA toolkit.

---

## CUDA Libraries Missing

### Error

```
libtorch.so => not found
```

### Fix

```bash
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH
```

Verify

```bash
ldd selective_scan_cuda.so
```

---

# Mamba-SSM

---

## ModuleNotFoundError

### Error

```
No module named mamba_ssm
```

### Cause

Python cannot locate the package.

### Fix

```bash
export PYTHONPATH=/home/user1/mamba:$PYTHONPATH
```

---

## selective_scan_cuda Missing

### Error

```
ModuleNotFoundError

selective_scan_cuda
```

### Fix

Verify

```bash
find ~/mamba -name "selective_scan_cuda*.so"
```

Copy

```bash
cp selective_scan_cuda*.so \
$CONDA_PREFIX/lib/python3.10/site-packages/
```

---

## selective_scan_cuda ImportError

### Error

```
undefined symbol
```

### Cause

Compiled against another PyTorch version.

### Fix

Recompile after installing the final PyTorch version.

---

# Segment Anything

---

## Module Missing

### Error

```
ModuleNotFoundError

segment_anything
```

### Fix

```bash
pip install git+https://github.com/facebookresearch/segment-anything.git
```

---

# timm

---

## Module Missing

### Error

```
ModuleNotFoundError

timm
```

### Fix

```bash
pip install timm
```

---

# Transformers

---

## Version Incompatibility

### Error

```
ImportError

GreedySearchDecoderOnlyOutput
```

### Cause

Unsupported transformers version.

### Fix

```bash
pip install transformers==4.44.2
```

---

# SLURM

---

## Wrong Python Used

### Symptom

```
which python

/apps/compilers/anaconda3...
```

instead of

```
~/.conda/envs/urban_env/bin/python
```

### Fix

```bash
export PATH=$CONDA_PREFIX/bin:$(echo $PATH | sed "s#$CONDA_PREFIX/bin:##")

hash -r
```

---

## Missing Environment Variables

### Symptoms

Random import failures.

### Required

```bash
export CUDA_HOME=/apps/libs/cuda-12.8

export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH

export PYTHONPATH=/home/user1/mamba:$PYTHONPATH
```

---

# Runtime Errors

---

## Shape Mismatch

### Error

```
RuntimeError

tensor a (61)

tensor b (64)
```

### Cause

Sequence length reduced by Conv1D.

### Fix

Use

```python
self.conv1d(x)
```

instead of

```python
F.conv1d(..., padding=0)
```

Crop

```python
x=x[:,:,:L]
```

after convolution.

---

## Placeholder Encoder Used

### Warning

```
Using placeholder encoder
```

### Cause

SAM or timm failed to import.

### Fix

Verify

```python
import segment_anything

import timm
```

---

## DataLoader Warning

### Warning

```
Suggested max worker number
```

### Cause

HPC CPU allocation.

### Fix

Reduce

```
num_workers
```

if necessary.

---

# Dataset

---

## Dataset Not Found

### Error

```
FileNotFoundError
```

### Verify

```
dataset/

TrainDataset/

TestDataset/
```

---

## Missing Images

Verify

```
images/

masks/
```

exist in every split.

---

# Checkpoints

---

## SAM Checkpoint Missing

Expected

```
checkpoints/

sam_vit_b_01ec64.pth
```

---

## DINOv2 Missing

Expected

```
depth/

weights/

gastronet/

dinov2.pth
```

---

# Environment Verification

Run before training

```bash
python - <<EOF
import torch
import selective_scan_cuda
import mamba_ssm
import timm
import segment_anything

print(torch.__version__)
print(torch.version.cuda)
print(torch.cuda.is_available())

print("Environment OK")
EOF
```

---

# Useful Commands

Python

```bash
which python

python --version
```

CUDA

```bash
nvcc --version

nvidia-smi
```

Libraries

```bash
ldd selective_scan_cuda.so
```

Packages

```bash
pip show torch

pip show mamba-ssm
```

Environment

```bash
echo $PATH

echo $LD_LIBRARY_PATH

echo $CUDA_HOME
```

---

# Best Practices

- Always use Python 3.10.
- Always verify `which python`.
- Install PyTorch before compiling `mamba-ssm`.
- Never mix CUDA versions.
- Verify `LD_LIBRARY_PATH`.
- Keep the `mamba` source directory if using `PYTHONPATH`.
- Test imports before running long training jobs.
- Save the environment using `conda env export` and `pip freeze`.