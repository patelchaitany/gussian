"""
GaussianImage Compression Pipeline

Implements:
1. Attribute quantization-aware fine-tuning
   - Position: FP16
   - Covariance (Cholesky): b-bit asymmetric integer quantization
   - Color: Residual Vector Quantization (RVQ)
2. Codec encode/decode
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class StraightThroughEstimator(torch.autograd.Function):
    """Straight-through estimator for rounding."""
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad):
        return grad


ste_round = StraightThroughEstimator.apply


class CovarianceQuantizer(nn.Module):
    """
    b-bit asymmetric integer quantization for covariance parameters.
    Shared scaling factor γ and offset β across all Gaussians.
    l_hat = round(clamp((l - β) / γ, 0, 2^b - 1))
    l_bar = l_hat * γ + β
    """

    def __init__(self, num_params=3, bits=6):
        super().__init__()
        self.bits = bits
        self.max_val = 2 ** bits - 1

        # Learnable per-parameter scaling and offset
        self.gamma = nn.Parameter(torch.ones(num_params))
        self.beta = nn.Parameter(torch.zeros(num_params))

    def forward(self, l):
        """
        l: (N, 3) Cholesky parameters
        Returns quantized and de-quantized parameters
        """
        # Normalize
        normalized = (l - self.beta) / (self.gamma + 1e-8)

        # Clamp to [0, 2^b - 1]
        clamped = torch.clamp(normalized, 0, self.max_val)

        # Round with STE
        quantized = ste_round(clamped)

        # De-quantize
        dequantized = quantized * self.gamma + self.beta

        return dequantized, quantized

    def initialize_from_data(self, l):
        """Initialize γ and β from actual parameter ranges."""
        with torch.no_grad():
            l_min = l.min(dim=0).values
            l_max = l.max(dim=0).values
            self.beta.copy_(l_min)
            self.gamma.copy_((l_max - l_min) / self.max_val)


class ResidualVectorQuantizer(nn.Module):
    """
    Residual Vector Quantization (RVQ) for color coefficients.
    M stages of VQ, each with codebook size B and vector dim 3 (RGB).
    """

    def __init__(self, num_stages=2, codebook_size=8, dim=3):
        super().__init__()
        self.num_stages = num_stages
        self.codebook_size = codebook_size
        self.dim = dim

        # Codebooks: M stages, each B×3
        self.codebooks = nn.ParameterList([
            nn.Parameter(torch.randn(codebook_size, dim) * 0.1)
            for _ in range(num_stages)
        ])

    def initialize_codebooks(self, colors, kmeans_iters=5):
        """Initialize codebooks using K-means on color data."""
        residual = colors.detach().clone()

        for stage in range(self.num_stages):
            codebook = self.codebooks[stage]

            # K-means initialization: random subset
            indices = torch.randperm(residual.shape[0])[:self.codebook_size]
            codebook.data.copy_(residual[indices])

            # K-means iterations
            for _ in range(kmeans_iters):
                # Assign
                dists = torch.cdist(residual, codebook.data)  # (N, B)
                assignments = dists.argmin(dim=1)  # (N,)

                # Update centroids
                for k in range(self.codebook_size):
                    mask = assignments == k
                    if mask.any():
                        codebook.data[k] = residual[mask].mean(dim=0)

            # Compute residual for next stage
            dists = torch.cdist(residual, codebook.data)
            assignments = dists.argmin(dim=1)
            quantized = codebook.data[assignments]
            residual = residual - quantized

    def forward(self, colors):
        """
        colors: (N, 3) weighted color coefficients
        Returns: quantized colors, indices, commitment loss
        """
        residual = colors
        quantized_sum = torch.zeros_like(colors)
        all_indices = []
        commitment_loss = 0.0

        for stage in range(self.num_stages):
            codebook = self.codebooks[stage]

            # Find nearest codeword
            dists = torch.cdist(residual.unsqueeze(0), codebook.unsqueeze(0)).squeeze(0)
            indices = dists.argmin(dim=1)  # (N,)
            all_indices.append(indices)

            # Quantize
            quantized = codebook[indices]  # (N, 3)

            # Commitment loss: ||sg[residual] - codebook[i]||²
            commitment_loss += F.mse_loss(residual.detach(), quantized)

            # Straight-through estimator: pass gradient through
            quantized_st = residual + (quantized - residual).detach()
            quantized_sum = quantized_sum + quantized_st

            # Update residual
            residual = residual - quantized.detach()

        commitment_loss = commitment_loss / (self.num_stages * self.codebook_size)

        return quantized_sum, all_indices, commitment_loss

    def encode(self, colors):
        """Encode colors to indices only (no gradient)."""
        with torch.no_grad():
            residual = colors
            all_indices = []
            for stage in range(self.num_stages):
                codebook = self.codebooks[stage]
                dists = torch.cdist(residual.unsqueeze(0), codebook.unsqueeze(0)).squeeze(0)
                indices = dists.argmin(dim=1)
                all_indices.append(indices)
                quantized = codebook[indices]
                residual = residual - quantized
            return all_indices

    def decode(self, all_indices):
        """Decode indices back to colors."""
        with torch.no_grad():
            result = torch.zeros(all_indices[0].shape[0], self.dim,
                                 device=self.codebooks[0].device)
            for stage, indices in enumerate(all_indices):
                result += self.codebooks[stage][indices]
            return result


class GaussianImageCodec(nn.Module):
    """
    Full compression pipeline for GaussianImage.
    Wraps a trained GaussianImage model and adds quantization.
    """

    def __init__(self, gaussian_model, cov_bits=6, rvq_stages=2, rvq_codebook_size=8):
        super().__init__()
        self.model = gaussian_model
        self.H = gaussian_model.H
        self.W = gaussian_model.W

        # Covariance quantizer
        self.cov_quantizer = CovarianceQuantizer(num_params=3, bits=cov_bits)

        # Color RVQ
        self.color_rvq = ResidualVectorQuantizer(
            num_stages=rvq_stages,
            codebook_size=rvq_codebook_size,
            dim=3
        )

        self.cov_bits = cov_bits
        self.rvq_stages = rvq_stages
        self.rvq_codebook_size = rvq_codebook_size

    def initialize(self):
        """Initialize quantizers from trained model parameters."""
        if self.model.cholesky:
            self.cov_quantizer.initialize_from_data(self.model.cholesky_vec.data)
        self.color_rvq.initialize_codebooks(self.model.colors.data)

    def render_compressed(self):
        """Render using quantized parameters."""
        device = self.model.positions.device

        # Position: use FP16 (simulate)
        positions = self.model.positions.half().float()

        # Covariance: b-bit quantization
        if self.model.cholesky:
            cholesky_q, _ = self.cov_quantizer(self.model.cholesky_vec)
            l1, l2, l3 = cholesky_q[:, 0], cholesky_q[:, 1], cholesky_q[:, 2]
            det = (l1 * l3) ** 2
            det = det.clamp(min=1e-10)
            cov_00 = l1 * l1
            cov_01 = l1 * l2
            cov_11 = l2 * l2 + l3 * l3
            inv_00 = cov_11 / det
            inv_01 = -cov_01 / det
            inv_11 = cov_00 / det
            inv_cov = torch.stack([
                torch.stack([inv_00, inv_01], dim=-1),
                torch.stack([inv_01, inv_11], dim=-1),
            ], dim=-2)
        else:
            inv_cov = self.model.get_inverse_covariance()

        # Color: RVQ
        colors_q, indices, commitment_loss = self.color_rvq(self.model.colors)

        # Render
        y_coords = torch.arange(self.H, device=device, dtype=torch.float32) + 0.5
        x_coords = torch.arange(self.W, device=device, dtype=torch.float32) + 0.5
        grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
        pixels = torch.stack([grid_x, grid_y], dim=-1)

        d = pixels.unsqueeze(2) - positions.unsqueeze(0).unsqueeze(0)
        d_inv = torch.einsum('hwni,nij->hwnj', d, inv_cov)
        sigma = 0.5 * (d * d_inv).sum(dim=-1)
        weights = torch.exp(-sigma)
        image = (weights.unsqueeze(-1) * colors_q.unsqueeze(0).unsqueeze(0)).sum(dim=2)

        return image, commitment_loss

    def compute_bpp(self):
        """Estimate bits per pixel."""
        N = self.model.num_gaussians
        total_pixels = self.H * self.W

        # Position: 2 × 16 bits per Gaussian
        pos_bits = N * 2 * 16

        # Covariance: 3 × b bits per Gaussian + 2 × 32 bits metadata (γ, β per param)
        cov_bits = N * 3 * self.cov_bits + 3 * 2 * 32

        # Color: M stages × log2(B) bits per Gaussian + codebook storage
        color_index_bits = N * self.rvq_stages * math.log2(self.rvq_codebook_size)
        codebook_bits = self.rvq_stages * self.rvq_codebook_size * 3 * 32

        total_bits = pos_bits + cov_bits + color_index_bits + codebook_bits
        return total_bits / total_pixels

    def encode(self):
        """Encode model to compressed representation."""
        with torch.no_grad():
            positions_fp16 = self.model.positions.data.half()

            if self.model.cholesky:
                cov_q, cov_indices = self.cov_quantizer(self.model.cholesky_vec.data)
            else:
                cov_indices = None

            color_indices = self.color_rvq.encode(self.model.colors.data)

            return {
                'positions_fp16': positions_fp16,
                'cov_indices': cov_indices,
                'cov_gamma': self.cov_quantizer.gamma.data,
                'cov_beta': self.cov_quantizer.beta.data,
                'color_indices': color_indices,
                'codebooks': [cb.data for cb in self.color_rvq.codebooks],
                'H': self.H,
                'W': self.W,
                'num_gaussians': self.model.num_gaussians,
            }

    @staticmethod
    def decode_and_render(compressed_data, device='cpu'):
        """Decode compressed data and render image."""
        with torch.no_grad():
            H = compressed_data['H']
            W = compressed_data['W']

            positions = compressed_data['positions_fp16'].float().to(device)
            gamma = compressed_data['cov_gamma'].to(device)
            beta = compressed_data['cov_beta'].to(device)
            cov_indices = compressed_data['cov_indices'].to(device)

            # De-quantize covariance
            cholesky_vec = cov_indices * gamma + beta
            l1, l2, l3 = cholesky_vec[:, 0], cholesky_vec[:, 1], cholesky_vec[:, 2]
            det = (l1 * l3) ** 2
            det = det.clamp(min=1e-10)
            cov_00 = l1 * l1
            cov_01 = l1 * l2
            cov_11 = l2 * l2 + l3 * l3
            inv_00 = cov_11 / det
            inv_01 = -cov_01 / det
            inv_11 = cov_00 / det
            inv_cov = torch.stack([
                torch.stack([inv_00, inv_01], dim=-1),
                torch.stack([inv_01, inv_11], dim=-1),
            ], dim=-2)

            # Decode colors from RVQ
            codebooks = [cb.to(device) for cb in compressed_data['codebooks']]
            colors = torch.zeros(positions.shape[0], 3, device=device)
            for stage, indices in enumerate(compressed_data['color_indices']):
                colors += codebooks[stage][indices.to(device)]

            # Render
            y_coords = torch.arange(H, device=device, dtype=torch.float32) + 0.5
            x_coords = torch.arange(W, device=device, dtype=torch.float32) + 0.5
            grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
            pixels = torch.stack([grid_x, grid_y], dim=-1)

            d = pixels.unsqueeze(2) - positions.unsqueeze(0).unsqueeze(0)
            d_inv = torch.einsum('hwni,nij->hwnj', d, inv_cov)
            sigma = 0.5 * (d * d_inv).sum(dim=-1)
            weights = torch.exp(-sigma)
            image = (weights.unsqueeze(-1) * colors.unsqueeze(0).unsqueeze(0)).sum(dim=2)

            return image
