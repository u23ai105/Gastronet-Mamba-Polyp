# SAMEG-Polyp-Segmentation Troubleshooting Guide

This document records every major issue encountered during the installation, compilation, and execution of SAMEG-Polyp-Segmentation on an HPC cluster. It also documents the investigation process and the final solution.

---

# Table of Contents

1. PyTorch Installation Problems
2. CUDA Version Mismatch
3. Mamba-SSM Installation Problems
4. selective_scan_cuda Import Errors
5. Missing Python Dependencies
6. Conda Environment Problems
7. SLURM Environment Problems
8. Dynamic Library Problems
9. Shape Mismatch inside SS2DMamba
10. Useful Debugging Commands
11. Lessons Learned

---

# 1. PyTorch Installation Problems

## Problem

Initially the project was executed using PyTorch 2.12.1.

The environment produced errors such as

```
ImportError:
undefined symbol:
ncclCommResume
```

and

```
ImportError:
c10_cuda_check_implementation
```

---

## Investigation

Checked installed PyTorch version

```bash
pip show torch
```

Checked CUDA version

```bash
python -c "import torch; print(torch.version.cuda)"
```

Output

```
Torch : 2.12.1

CUDA : 13.0
```

---

## Root Cause

The installed PyTorch wheel was compiled for CUDA 13 while the HPC system provided CUDA Toolkit 12.8.

Compiled CUDA extensions were therefore ABI incompatible.

---

## Solution

Removed PyTorch

```bash
pip uninstall torch torchvision torchaudio
```

Installed

```
PyTorch 2.6.0 + CUDA 12.4
```

Verified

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

# 2. CUDA Version Mismatch

## Problem

Installing mamba-ssm produced

```
RuntimeError

The detected CUDA version (12.8)

mismatches the version that was used to compile PyTorch (13.0)
```

---

## Investigation

Checked

```bash
nvcc --version
```

Output

```
CUDA Toolkit 12.8
```

Checked

```python
torch.version.cuda
```

Output

```
13.0
```

---

## Root Cause

PyTorch and CUDA Toolkit were compiled against different CUDA versions.

---

## Solution

Downgraded to PyTorch 2.6.0.

---

# 3. mamba-ssm Installation Problems

## Problem

```
ModuleNotFoundError

mamba_ssm
```

or

```
undefined symbol
```

while importing

```python
import mamba_ssm
```

---

## Investigation

Checked installation

```bash
pip show mamba-ssm
```

Removed previous installations

```bash
pip uninstall mamba-ssm
```

Removed

```
selective_scan_cuda.so
```

Deleted build cache

```
build/

dist/

*.egg-info
```

---

## Solution

Compiled from source.

```bash
git clone https://github.com/state-spaces/mamba.git

git checkout v2.2.5

pip install .
```

---

# 4. selective_scan_cuda Problems

## Problem

```
ModuleNotFoundError

selective_scan_cuda
```

---

## Investigation

Search

```bash
find ~/mamba -name "selective_scan_cuda*.so"
```

Located

```
build/lib.../

selective_scan_cuda.so
```

---

## Solution

Copied compiled library

```bash
cp selective_scan_cuda*.so \
$CONDA_PREFIX/lib/python3.10/site-packages/
```

Verified

```python
import selective_scan_cuda
```

---

# 5. Shared Library Problems

## Problem

```
libtorch.so => not found

libtorch_cpu.so => not found

libc10.so => not found
```

---

## Investigation

Executed

```bash
ldd selective_scan_cuda.so
```

Missing libraries

```
libtorch

libtorch_cpu

libc10
```

---

## Root Cause

Torch library directory was missing from LD_LIBRARY_PATH.

---

## Solution

Added

```bash
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH
```

Verified

```bash
ldd selective_scan_cuda.so
```

All libraries resolved successfully.

---

# 6. Missing Python Packages

Several runtime errors occurred.

---

## Missing

```
einops
```

Installed

```bash
pip install einops
```

---

## Missing

```
huggingface_hub
```

Installed

```bash
pip install huggingface_hub
```

---

## Missing

```
transformers
```

Installed

```bash
pip install transformers==4.44.2
```

---

## Missing

```
timm
```

Installed

```bash
pip install timm
```

---

## Missing

```
segment_anything
```

Installed

```bash
pip install git+https://github.com/facebookresearch/segment-anything.git
```

---

# 7. Conda Environment Problem

## Problem

Even after

```bash
conda activate urban_env
```

the system still used

```
/apps/compilers/anaconda3/bin/python
```

instead of

```
$CONDA_PREFIX/bin/python
```

---

## Investigation

Executed

```bash
which python
```

```
python --version
```

```
echo $PATH
```

---

## Root Cause

The module system inserted the Anaconda module before the Conda environment.

---

## Solution

Forced Conda Python to the front

```bash
export PATH=$CONDA_PREFIX/bin:$(echo $PATH | sed "s#$CONDA_PREFIX/bin:##")
hash -r
```

Verified

```
which python

/home/user1/.conda/envs/urban_env/bin/python
```

---

# 8. SLURM Environment Problem

## Problem

Interactive shell worked.

SLURM job failed.

---

## Investigation

Added

```bash
which python

python --version
```

inside SLURM.

Found

```
Python 3.12
```

instead of

```
Python 3.10
```

---

## Solution

Modified SLURM script to

- activate Conda
- force PATH
- export LD_LIBRARY_PATH
- export CUDA_HOME
- export PYTHONPATH

Added environment verification before training.

---

# 9. PYTHONPATH Problem

## Problem

```
ModuleNotFoundError

mamba_ssm
```

although compilation succeeded.

---

## Root Cause

The package existed only inside

```
~/mamba
```

and was never installed.

---

## Solution

Added

```bash
export PYTHONPATH=/home/user1/mamba:$PYTHONPATH
```

---

# 10. Shape Mismatch

## Problem

```
RuntimeError

The size of tensor a (61)

must match tensor b (64)
```

Occurred during

```python
y = y * F.silu(z.transpose(1,2))
```

---

## Investigation

Inserted debug statements

```python
print(y.shape)

print(z.shape)
```

Observed

```
y

61

z

64
```

---

## Root Cause

Manual Conv1D was executed using

```python
padding=0
```

which shortened sequence length.

```
64

↓

61
```

---

## Solution

Replaced

```python
F.conv1d(...)
```

with

```python
self.conv1d(...)
```

using the module's built-in padding.

After convolution

```python
x=x[:,:,:L]
```

restored original sequence length.

---

# 11. Debugging Commands Used

Python

```bash
which python

python --version

pip show torch

pip show mamba-ssm
```

CUDA

```bash
nvcc --version

nvidia-smi
```

Environment

```bash
echo $PATH

echo $CUDA_HOME

echo $LD_LIBRARY_PATH
```

Shared libraries

```bash
ldd selective_scan_cuda.so
```

Search

```bash
find

grep
```

Compilation

```bash
python setup.py build_ext --inplace
```

Verification

```python
import torch

import selective_scan_cuda

import mamba_ssm

import timm

import segment_anything
```

---

# Lessons Learned

1. Always verify Python version first.

2. Always verify CUDA version before compiling.

3. Never mix different PyTorch CUDA builds.

4. Compile native CUDA extensions after installing the final PyTorch version.

5. Verify shared libraries using

```
ldd
```

6. Test imports individually.

7. Verify SLURM environment separately from the interactive shell.

8. Add environment verification before launching training.

9. Debug tensor shapes before changing model architecture.

10. Save the final Conda environment using

```bash
conda env export > environment.yml
```

and

```bash
pip freeze > requirements.txt
```

to ensure reproducibility.

---

# Final Stable Configuration

| Component | Version |
|------------|----------|
| Python | 3.10.20 |
| CUDA Toolkit | 12.8 |
| PyTorch | 2.6.0+cu124 |
| mamba-ssm | 2.2.5 |
| transformers | 4.44.2 |
| timm | Installed |
| segment_anything | Installed |
| einops | Installed |

The above configuration successfully launches SAMEG training on the target HPC environment.