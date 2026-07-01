#!/bin/bash
#SBATCH --job-name=MM-gpu
#SBATCH --partition=gpu
#SBATCH --nodelist=node1
#SBATCH --error=/home/pkc/MM/SAMEG-Polyp-Segmentation/logs/depth/Segformer_test_logs/test_gpu_error_%j.log
#SBATCH --output=/home/pkc/MM/SAMEG-Polyp-Segmentation/logs/depth/Segformer_test_logs/test_gpu_job_output_%j.log
#SBATCH --gres=shard:15

cd $SLURM_SUBMIT_DIR

module load anaconda3-2024.2  
module load cuda-12.8
# create a fresh virual envi
#python -m venv ~/envs/PM25
#source ~/envs/PM25/bin/activate
#pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
#upgrade pip setuptools wheel
#pip install --upgrade pip setuptoolswheel
#pip uninstall torch
#pip install bert-score
#pip uninstall -y backports
#pip install cupy
#pip install pandas
#pip install matplotlib==3.8.0
#pip install seaborn==0.12.2
#pip install scikit-learn==1.6.1
#pip install scipy==1.11.4
#pip install openpyxl
#pip install numpy==1.26.4
#pip install pytorch_wavelets
#pip install timm
export TF_ENABLE_ONEDNN_OPTS=0
export PYTHONPATH=$PYTHONPATH:.
python depth/test_segformer.py \
  --epoch 100 \
  --batchsize 16 \
  --trainsize 352 \
  --train_path_root /home/pkc/MM/SAMEG-Polyp-Segmentation/dataset/TestDataset/ \
  --test_path /home/pkc/MM/SAMEG-Polyp-Segmentation/dataset/TestDataset/
  --train_save /home/pkc/MM/SAMEG-Polyp-Segmentation/model_pth/Segformer_baseline/
