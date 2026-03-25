"""Evaluation metrics: PSNR and MS-SSIM."""

import torch
import torch.nn.functional as F


def compute_psnr(img1, img2, max_val=1.0):
    """Compute PSNR between two images. Both should be in [0, max_val]."""
    mse = F.mse_loss(img1, img2)
    if mse == 0:
        return float('inf')
    return 10 * torch.log10(max_val ** 2 / mse).item()


def _fspecial_gauss(size, sigma):
    """Create a Gaussian kernel."""
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = torch.outer(g, g)
    return g / g.sum()


def _ssim(img1, img2, window, channel, size_average=True):
    """Compute SSIM between two images."""
    mu1 = F.conv2d(img1, window, padding=0, groups=channel)
    mu2 = F.conv2d(img2, window, padding=0, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=0, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=0, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=0, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    cs_map = (2 * sigma12 + C2) / (sigma1_sq + sigma2_sq + C2)

    if size_average:
        return ssim_map.mean(), cs_map.mean()
    return ssim_map.mean(dim=[1, 2, 3]), cs_map.mean(dim=[1, 2, 3])


def compute_ms_ssim(img1, img2, window_size=11, levels=5):
    """
    Compute MS-SSIM between two images.
    img1, img2: (H, W, 3) tensors in [0, 1]
    """
    # Convert to (1, C, H, W)
    if img1.dim() == 3:
        img1 = img1.permute(2, 0, 1).unsqueeze(0)
        img2 = img2.permute(2, 0, 1).unsqueeze(0)

    channel = img1.shape[1]
    window = _fspecial_gauss(window_size, 1.5).to(img1.device)
    window = window.unsqueeze(0).unsqueeze(0).expand(channel, 1, -1, -1)

    weights = torch.tensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333], device=img1.device)
    weights = weights[:levels]

    mssim = []
    mcs = []
    for i in range(levels):
        ssim_val, cs_val = _ssim(img1, img2, window, channel, size_average=False)
        mssim.append(ssim_val)
        mcs.append(cs_val)

        if i < levels - 1:
            img1 = F.avg_pool2d(img1, 2)
            img2 = F.avg_pool2d(img2, 2)
            # Recompute window size if needed
            if min(img1.shape[2], img1.shape[3]) < window_size:
                break

    mssim = torch.stack(mssim)
    mcs = torch.stack(mcs)

    # MS-SSIM = prod(cs_j^w_j) * ssim_L^w_L
    result = torch.prod(mcs[:-1] ** weights[:-1]) * (mssim[-1] ** weights[len(mssim) - 1])
    return result.item()
