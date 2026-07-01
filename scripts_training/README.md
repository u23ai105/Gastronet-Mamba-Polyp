# Training Pipeline (`scripts_training`)

This directory contains the training and testing scripts necessary to optimize our polyp segmentation models across multiple datasets.

## Key Scripts and Their Roles

### Standard Pipelines
- **`Train.py` & `Test.py`**: The standard entry points for training and evaluating our segmentation models. They handle dataset instantiation, loss computation, and backpropagation over defined epochs.
- **`modified_train.py` & `train_all_stages1.py`**: Variations of the primary training loop designed for multi-stage curriculum learning or specific ablation studies.

### Architecture-Specific Pipelines
- **`mamba_pvt_train.py`**: Specifically tailored for training the Mamba-PVT architecture. This script configures the optimizer and learning rate schedulers optimized for State Space Models (SSMs).
- **`wave_train*.py`**: A suite of training scripts (e.g., `wave_train1.py` through `wave_train5.py`) dedicated to our wavelet-based experiments. These scripts incorporate specialized loss functions such as topological loss (Euler Characteristics) alongside standard Structure/Dice loss to enforce boundary alignment.

## Training Details
- **Loss Functions**: Our robust training loops heavily utilize a combination of Structure Loss, Dice Loss, and BCE (Binary Cross Entropy). Advanced runs additionally incorporate Topological Loss.
- **Optimization**: We predominantly use the AdamW optimizer with a polynomial learning rate decay scheduler to ensure smooth convergence.
