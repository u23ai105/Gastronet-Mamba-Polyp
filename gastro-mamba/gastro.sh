#!/bin/bash
#SBATCH --job-name=SAMEG-train
#SBATCH --partition=LocalQ
#SBATCH --account=default
#SBATCH --gres=shard:40
#SBATCH --ntasks=1
#SBATCH --output=logs/train_output_%j.log
#SBATCH --error=logs/train_error_%j.log

# Go to submission directory
cd $SLURM_SUBMIT_DIR

# ------------------------------------------------------------------------------
# Project Paths
# ------------------------------------------------------------------------------
PROJECT_ROOT=/home/user1/MM/SAMEG-Polyp-Segmentation
GASTROMAMBA_DIR=${PROJECT_ROOT}/gastromamba
MAMBA_ROOT=/home/user1/mamba

cd ${GASTROMAMBA_DIR}

mkdir -p logs
mkdir -p model_pth/gastromamba

# ------------------------------------------------------------------------------
# Load Modules
# ------------------------------------------------------------------------------
module purge
module load compilers/anaconda3-2024.06
module load libs/cuda-12.8

# ------------------------------------------------------------------------------
# Activate Conda
# ------------------------------------------------------------------------------
source /apps/compilers/anaconda3-2024.06/etc/profile.d/conda.sh
conda activate urban_env

# IMPORTANT: Put the environment Python first
export PATH=$CONDA_PREFIX/bin:$(echo $PATH | sed "s#$CONDA_PREFIX/bin:##")
hash -r

# ------------------------------------------------------------------------------
# CUDA
# ------------------------------------------------------------------------------
export CUDA_HOME=/apps/libs/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# ------------------------------------------------------------------------------
# Python
# ------------------------------------------------------------------------------
export PYTHONPATH=${MAMBA_ROOT}:${PROJECT_ROOT}:${GASTROMAMBA_DIR}:${PYTHONPATH}

# ------------------------------------------------------------------------------
# Environment
# ------------------------------------------------------------------------------
export TF_ENABLE_ONEDNN_OPTS=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

echo "========================================================="
echo "Python      : $(which python)"
echo "Version     : $(python --version)"
echo "Conda Env   : $CONDA_DEFAULT_ENV"
echo "CUDA_HOME   : $CUDA_HOME"
echo "========================================================="

# ------------------------------------------------------------------------------
# Verify Environment
# ------------------------------------------------------------------------------
python - <<EOF
import torch
import selective_scan_cuda
import mamba_ssm
import timm
import segment_anything

print("="*60)
print("Environment OK")
print("Torch:", torch.__version__)
print("CUDA :", torch.version.cuda)
print("CUDA Available:", torch.cuda.is_available())
print("selective_scan_cuda : OK")
print("mamba_ssm          : OK")
print("timm               : OK")
print("segment_anything   : OK")
print("="*60)
EOF

# ------------------------------------------------------------------------------
# Train
# ------------------------------------------------------------------------------
python -u train_sameg.py \
    --train_path        ${PROJECT_ROOT}/dataset/TrainDataset \
    --test_path         ${PROJECT_ROOT}/dataset/TestDataset \
    --sam_checkpoint    ${PROJECT_ROOT}/checkpoints/sam_vit_b_01ec64.pth \
    --gastronet_weights ${PROJECT_ROOT}/depth/weights/gastronet/dinov2.pth \
    --save_path         model_pth/gastromamba/ \
    --epoch             100 \
    --batchsize         8 \
    --trainsize         352 \
    --num_workers       4