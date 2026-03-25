# GaussianImage - Intent

## Goal
Implement the GaussianImage paper (2403.08551v5): Image representation and compression using 2D Gaussian Splatting.

## Motivation
- INRs require heavy GPU memory and slow decoding
- 2D Gaussian Splatting achieves 1500-2000 FPS rendering with 3x lower GPU memory
- Novel accumulated blending removes need for depth sorting

## Core Algorithm
- Each 2D Gaussian: 8 parameters (position μ∈R², Cholesky covariance l∈R³, weighted color c'∈R³)
- Rasterization: C_i = Σ c'_n · exp(-σ_n), where σ_n = ½ d_n^T Σ^{-1} d_n
- No sorting needed (order-invariant accumulated sum)

## Compression Pipeline
- Position: FP16 quantization
- Covariance: b-bit integer quantization (b=6)
- Color: Residual Vector Quantization (M=2 stages, B=8 codebook size)

## Constraints
- Pure PyTorch implementation (no custom CUDA kernels)
- Use uv for package management
