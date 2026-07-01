# Dichotomous Image Segmentation (`DBD`)

This directory explores binary segmentation (DBD - Dichotomous Image Segmentation) using vision transformer backbones.

## Approach
It leverages the `pvt.py` and `pvtv2.py` transformer backbones along with various custom heads (`train_gastronet_all_variants.py`). The objective is to produce highly accurate foreground/background binary masks for complex objects.

## Usage
Training relies on the `Train.sh` SLURM scripts which call the `train_all_stages.py` pipelines to iteratively refine the object boundaries.
