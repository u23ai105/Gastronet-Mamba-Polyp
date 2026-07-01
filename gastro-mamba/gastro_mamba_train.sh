#!/bin/bash

#SBATCH --job-name=SAMEG-train
#SBATCH --partition=gpu
#SBATCH --nodelist=node2
#SBATCH --error=/home/pkc/MM/SAMEG-Polyp-Segmentation/gastromamba/logs/train_error_%j.log
#SBATCH --output=/home/pkc/MM/SAMEG-Polyp-Segmentation/gastromamba/logs/train_output_%j.log
#SBATCH --gres=shard:40

# ── Absolute paths ────────────────────────────────────────────────────────────
PROJECT_ROOT=/home/pkc/MM/SAMEG-Polyp-Segmentation
GASTROMAMBA_DIR=${PROJECT_ROOT}/gastromamba

cd ${GASTROMAMBA_DIR}

mkdir -p ${GASTROMAMBA_DIR}/logs
mkdir -p ${GASTROMAMBA_DIR}/model_pth/gastromamba

# ── Load system modules ───────────────────────────────────────────────────────
module load anaconda3-2024.2
module load cuda-12.8

# ── 1. Restore the EXACT path logic that worked previously ────────────────────
# This points back to your ~/.local folder where segment-anything and timm live
export PYTHONPATH=${HOME}/.local/lib/python3.11/site-packages:${PROJECT_ROOT}:${GASTROMAMBA_DIR}:${PYTHONPATH}
export PYTHONUSERBASE=${HOME}/.local

# Confirm which Python / env we're using
echo "[ENV] Python  : $(which python)"

# ── Misc env flags ────────────────────────────────────────────────────────────
export TF_ENABLE_ONEDNN_OPTS=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# ── 5. Launch training ────────────────────────────────────────────────────────
python -u ${GASTROMAMBA_DIR}/train_sameg.py \
    --train_path        ${PROJECT_ROOT}/dataset/TrainDataset \
    --test_path         ${PROJECT_ROOT}/dataset/TestDataset \
    --sam_checkpoint    ${PROJECT_ROOT}/checkpoints/sam_vit_b_01ec64.pth \
    --gastronet_weights ${PROJECT_ROOT}/depth/weights/gastronet/dinov2.pth \
    --save_path         ${GASTROMAMBA_DIR}/model_pth/gastromamba/ \
    --epoch 100 --batchsize 8 --trainsize 352 --num_workers 4
