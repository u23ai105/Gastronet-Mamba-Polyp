# Training Logs (`logs`)

This directory acts as the central repository for all raw standard output generated during model training and evaluation runs on our GPU clusters. 

## Log Structure
Each `.log` file (e.g., `test_gpu_job_output_wave_train1_7887.log`) contains epoch-by-epoch training records, including:
- Iteration-wise Loss (Structure, Dice, Topological)
- Validation dataset scores (CVC-300, CVC-ClinicDB, Kvasir, CVC-ColonDB, ETIS-LaribPolypDB)
- The overall **Mean Dice Score** calculated at the end of every epoch.

## Top Performing Experiments

Based on an automated parse of these logs, the top 3 highest performing models based on maximum **Mean Dice Score** are:

1. **Wavelet Train Experiment 1** (`test_gpu_job_output_wave_train1_7887.log`)
   - **Mean Dice**: `0.8295`
   - **Kvasir**: `0.9784`
   - **CVC-ClinicDB**: `0.8521`

2. **Wavelet Train Experiment 3** (`test_gpu_job_output_wave_train3_7888.log`)
   - **Mean Dice**: `0.8294`
   - **Kvasir**: `0.9803`
   - **CVC-ClinicDB**: `0.8528`

3. **Wavelet Train Experiment 2** (`test_gpu_job_output_wave_train2_7886.log`)
   - **Mean Dice**: `0.8294`
   - **Kvasir**: `0.9740`
   - **CVC-ClinicDB**: `0.8514`

*Note: Models utilizing wavelet transformations and edge guidance consistently outperform baseline implementations in these recorded logs.*
