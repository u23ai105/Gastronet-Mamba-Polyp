# Defocus Blur Detection (`defocus`)

This directory contains code for **Defocus Blur Detection**, the task of separating in-focus regions from out-of-focus background regions (often caused by shallow depth of field).

## Approach
By leveraging hierarchical transformers (PVTv2, Segformer), the models learn to identify frequency disparities between sharp edges in the focal plane versus the gradual transitions in blurred areas.

## Top Results
The primary optimization metric evaluated here includes **Mean Absolute Error (MAE)**.

- **Best Logged MAE Score**: `0.0299` (Extracted from run `test_gpu_job_output_17537.log`)
