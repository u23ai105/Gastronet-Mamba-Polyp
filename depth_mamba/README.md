# Depth + State Space Models (`depth_mamba`)

This sub-project integrates the linear-complexity **Mamba (State Space Model)** architecture with depth-aware prediction tasks.

## Key Scripts
- **`pvt.py` / `pvtv2.py`**: Custom modifications of the PVT to work seamlessly in tandem with Mamba blocks.
- **`train.py`**: The main training loop optimizing the hybrid Transformer-SSM architecture.

## Rationale
By combining the Mamba architecture's ability to handle extremely long sequences with linear scaling alongside depth priors, this model aims to efficiently parse high-resolution spatial contexts without the quadratic bottleneck of standard self-attention.
