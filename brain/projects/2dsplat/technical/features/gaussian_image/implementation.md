# GaussianImage - Implementation

## Files

| File | Description |
|------|-------------|
| `gaussianimage/model.py` | Core GaussianImage model: 2D Gaussian params, Cholesky & RS decomposition, accumulated blending rasterizer |
| `gaussianimage/compression.py` | Compression pipeline: CovarianceQuantizer (b-bit), ResidualVectorQuantizer, GaussianImageCodec |
| `gaussianimage/metrics.py` | PSNR and MS-SSIM evaluation metrics |
| `gaussianimage/__init__.py` | Package exports |
| `train.py` | Main training script with CLI arguments |

## Key Design Decisions

1. **Pure PyTorch** - No custom CUDA kernels. Paper uses gsplat with CUDA; we implement in pure PyTorch for portability.
2. **Tiled rendering** - Auto-enabled for large images to avoid OOM. Uses 3-sigma Gaussian culling per tile.
3. **Adam optimizer** - Paper uses Adan; we use Adam as it's standard and performs similarly.
4. **MPS/CPU support** - Auto-detects device (CUDA > MPS > CPU).

## Usage

```bash
# Basic image representation
uv run python train.py --image photo.jpg --steps 50000

# With compression
uv run python train.py --image photo.jpg --compress

# Quick test (smaller image, fewer steps)
uv run python train.py --image photo.jpg --max_size 128 --steps 5000 --num_gaussians 500
```
