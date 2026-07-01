# Shadow Detection (`shadow`)

This directory is dedicated to the **Shadow Detection** task, aiming to accurately mask out shadowed regions from natural images. 

## Architectures Investigated
- **PVT / Segformer Pipelines**: The training scripts (e.g. `train_segformer.py`, `train_gastronet_all_variants1.py`) apply the attention-based backbones to separate illumination effects from intrinsic object reflectance.

## Top Results
The evaluation metric for this task is the **Balanced Error Rate (BER)**, where a lower percentage indicates better discrimination between shadow and non-shadow pixels.

- **Best Logged BER Score**: `2.22%` (Extracted from run `test_gpu_job_output_17682.log`)
