# GaussianImage - Tasks

## Status: Complete

### Task 1: Project Setup
- [x] Initialize uv project with dependencies
- [x] Install torch, pillow, matplotlib, tqdm, etc.

### Task 2: Core Model
- [x] Implement GaussianImage2D model (position, covariance, color params)
- [x] Implement Cholesky covariance decomposition
- [x] Implement accumulated blending rasterization
- [x] Implement rotation+scaling covariance decomposition (alternative)
- [x] Tiled rendering for memory efficiency

### Task 3: Training Loop
- [x] Image loading and preprocessing
- [x] L2 loss optimization with Adam
- [x] Learning rate scheduling (halve every 20k steps)
- [x] Training visualization and logging
- [x] FPS measurement

### Task 4: Compression Pipeline
- [x] FP16 position quantization
- [x] b-bit integer quantization for covariance (STE)
- [x] Residual Vector Quantization for color (K-means init)
- [x] Quantization-aware fine-tuning
- [x] Encode/decode pipeline
- [x] BPP calculation

### Task 5: Evaluation & Visualization
- [x] PSNR metric
- [x] MS-SSIM metric
- [x] Side-by-side rendering comparison
- [x] Training curve plots
