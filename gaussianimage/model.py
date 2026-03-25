"""
GaussianImage: Image Representation by 2D Gaussian Splatting
Core model implementing 2D Gaussian formation and accumulated blending rasterization.

Reference: "GaussianImage: 1000 FPS Image Representation and Compression by 2D Gaussian Splatting"
           (arXiv:2403.08551v5)
"""

import torch
import torch.nn as nn
import math


class GaussianImage(nn.Module):
    """
    2D Gaussian Splatting for image representation.

    Each 2D Gaussian is parameterized by 8 values:
      - position μ ∈ R² (x, y)
      - Cholesky vector l ∈ R³ (lower-triangular elements of L where Σ = LL^T)
      - weighted color coefficients c' ∈ R³ (RGB, merged with opacity)
    """

    def __init__(self, num_gaussians, H, W, cholesky=True):
        super().__init__()
        self.num_gaussians = num_gaussians
        self.H = H
        self.W = W
        self.cholesky = cholesky

        # Position: initialized uniformly across image
        positions = torch.rand(num_gaussians, 2)
        positions[:, 0] *= W  # x in [0, W]
        positions[:, 1] *= H  # y in [0, H]
        self.positions = nn.Parameter(positions)

        if cholesky:
            # Cholesky vector l = {l1, l2, l3} for L = [[l1, 0], [l2, l3]]
            # Initialize to small isotropic Gaussians
            cholesky_vec = torch.zeros(num_gaussians, 3)
            init_scale = min(H, W) / math.sqrt(num_gaussians) * 0.5
            cholesky_vec[:, 0] = init_scale  # l1
            cholesky_vec[:, 2] = init_scale  # l3
            # l2 = 0 (no initial correlation)
            self.cholesky_vec = nn.Parameter(cholesky_vec)
        else:
            # Rotation + Scaling decomposition
            # θ: rotation angle, s1, s2: scaling factors
            self.rotation = nn.Parameter(torch.zeros(num_gaussians))  # θ
            init_scale = min(H, W) / math.sqrt(num_gaussians) * 0.5
            self.log_scales = nn.Parameter(
                torch.full((num_gaussians, 2), math.log(init_scale))
            )

        # Weighted color coefficients c' ∈ R³ (not bounded to [0,1])
        self.colors = nn.Parameter(torch.rand(num_gaussians, 3) * 0.5)

    def get_covariance(self):
        """Compute covariance matrices Σ for all Gaussians."""
        if self.cholesky:
            # L = [[l1, 0], [l2, l3]], Σ = LL^T
            l1 = self.cholesky_vec[:, 0]
            l2 = self.cholesky_vec[:, 1]
            l3 = self.cholesky_vec[:, 2]

            # Σ = [[l1², l1*l2], [l1*l2, l2²+l3²]]
            cov_00 = l1 * l1
            cov_01 = l1 * l2
            cov_11 = l2 * l2 + l3 * l3

            # Shape: (N, 2, 2)
            cov = torch.stack([
                torch.stack([cov_00, cov_01], dim=-1),
                torch.stack([cov_01, cov_11], dim=-1),
            ], dim=-2)
        else:
            # R*S decomposition: Σ = (RS)(RS)^T
            theta = self.rotation
            cos_t = torch.cos(theta)
            sin_t = torch.sin(theta)
            s = torch.exp(self.log_scales)  # (N, 2)
            s1, s2 = s[:, 0], s[:, 1]

            # RS = [[cos*s1, -sin*s2], [sin*s1, cos*s2]]
            rs_00 = cos_t * s1
            rs_01 = -sin_t * s2
            rs_10 = sin_t * s1
            rs_11 = cos_t * s2

            # Σ = RS @ (RS)^T
            cov_00 = rs_00 * rs_00 + rs_01 * rs_01
            cov_01 = rs_00 * rs_10 + rs_01 * rs_11
            cov_11 = rs_10 * rs_10 + rs_11 * rs_11

            cov = torch.stack([
                torch.stack([cov_00, cov_01], dim=-1),
                torch.stack([cov_01, cov_11], dim=-1),
            ], dim=-2)

        return cov

    def get_inverse_covariance(self):
        """Compute Σ^{-1} for all Gaussians."""
        if self.cholesky:
            l1 = self.cholesky_vec[:, 0]
            l2 = self.cholesky_vec[:, 1]
            l3 = self.cholesky_vec[:, 2]

            # For L = [[l1, 0], [l2, l3]], L^{-1} = [[1/l1, 0], [-l2/(l1*l3), 1/l3]]
            # Σ^{-1} = (L^T)^{-1} L^{-1} = (LL^T)^{-1}
            # det(Σ) = (l1*l3)²
            # Direct inverse of 2x2: Σ^{-1} = (1/det) * [[cov11, -cov01], [-cov01, cov00]]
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
            cov = self.get_covariance()
            det = cov[:, 0, 0] * cov[:, 1, 1] - cov[:, 0, 1] * cov[:, 1, 0]
            det = det.clamp(min=1e-10)

            inv_00 = cov[:, 1, 1] / det
            inv_01 = -cov[:, 0, 1] / det
            inv_11 = cov[:, 0, 0] / det

            inv_cov = torch.stack([
                torch.stack([inv_00, inv_01], dim=-1),
                torch.stack([inv_01, inv_11], dim=-1),
            ], dim=-2)

        return inv_cov

    def render(self):
        """
        Render the image using accumulated blending:
            C_i = Σ_n c'_n · exp(-σ_n)
            σ_n = ½ d_n^T Σ^{-1} d_n

        Returns: (H, W, 3) tensor
        """
        device = self.positions.device

        # Create pixel grid: (H, W, 2)
        y_coords = torch.arange(self.H, device=device, dtype=torch.float32) + 0.5
        x_coords = torch.arange(self.W, device=device, dtype=torch.float32) + 0.5
        grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
        pixels = torch.stack([grid_x, grid_y], dim=-1)  # (H, W, 2)

        # Displacement d = pixel - μ: (H, W, N, 2)
        d = pixels.unsqueeze(2) - self.positions.unsqueeze(0).unsqueeze(0)  # (H, W, N, 2)

        # Compute σ_n = ½ d^T Σ^{-1} d
        inv_cov = self.get_inverse_covariance()  # (N, 2, 2)

        # d @ Σ^{-1}: (H, W, N, 2)
        d_inv = torch.einsum('hwni,nij->hwnj', d, inv_cov)

        # σ = ½ d^T Σ^{-1} d = ½ Σ_j d_j * (d @ Σ^{-1})_j
        sigma = 0.5 * (d * d_inv).sum(dim=-1)  # (H, W, N)

        # Gaussian weights: exp(-σ)
        weights = torch.exp(-sigma)  # (H, W, N)

        # Accumulated blending: C_i = Σ c'_n * exp(-σ_n)
        # colors: (N, 3) -> (1, 1, N, 3)
        image = (weights.unsqueeze(-1) * self.colors.unsqueeze(0).unsqueeze(0)).sum(dim=2)

        return image  # (H, W, 3)

    def render_tiled(self, tile_size=64):
        """
        Memory-efficient tiled rendering. Processes the image in tiles
        to avoid OOM with large images and many Gaussians.

        Returns: (H, W, 3) tensor
        """
        device = self.positions.device
        image = torch.zeros(self.H, self.W, 3, device=device)

        inv_cov = self.get_inverse_covariance()  # (N, 2, 2)

        for ty in range(0, self.H, tile_size):
            for tx in range(0, self.W, tile_size):
                th = min(tile_size, self.H - ty)
                tw = min(tile_size, self.W - tx)

                # Pixel coords for this tile
                y_coords = torch.arange(ty, ty + th, device=device, dtype=torch.float32) + 0.5
                x_coords = torch.arange(tx, tx + tw, device=device, dtype=torch.float32) + 0.5
                grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
                pixels = torch.stack([grid_x, grid_y], dim=-1)  # (th, tw, 2)

                # Filter Gaussians that could affect this tile (3-sigma rule)
                tile_center = torch.tensor(
                    [tx + tw / 2.0, ty + th / 2.0], device=device
                )
                dists = (self.positions - tile_center).abs()
                cov = self.get_covariance()
                max_extent = 3.0 * torch.sqrt(
                    torch.max(cov[:, 0, 0], cov[:, 1, 1])
                )
                tile_radius = math.sqrt((tw / 2.0) ** 2 + (th / 2.0) ** 2)
                mask = (dists[:, 0] < max_extent + tile_radius) & \
                       (dists[:, 1] < max_extent + tile_radius)

                if not mask.any():
                    continue

                pos_sel = self.positions[mask]
                col_sel = self.colors[mask]
                inv_cov_sel = inv_cov[mask]

                d = pixels.unsqueeze(2) - pos_sel.unsqueeze(0).unsqueeze(0)
                d_inv = torch.einsum('hwni,nij->hwnj', d, inv_cov_sel)
                sigma = 0.5 * (d * d_inv).sum(dim=-1)
                weights = torch.exp(-sigma)

                tile_img = (weights.unsqueeze(-1) * col_sel.unsqueeze(0).unsqueeze(0)).sum(dim=2)
                image[ty:ty + th, tx:tx + tw] = tile_img

        return image

    def forward(self, use_tiled=False, tile_size=64):
        if use_tiled:
            return self.render_tiled(tile_size=tile_size)
        return self.render()
