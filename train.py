"""
GaussianImage Training Script

Train 2D Gaussian Splatting for image representation.

Usage:
    uv run python train.py --image <path_to_image> [options]

Reference: "GaussianImage: 1000 FPS Image Representation and Compression by 2D Gaussian Splatting"
"""

import argparse
import time
import os

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm

from gaussianimage.model import GaussianImage
from gaussianimage.compression import GaussianImageCodec
from gaussianimage.metrics import compute_psnr, compute_ms_ssim


def load_image(path, max_size=None):
    """Load image as (H, W, 3) float tensor in [0, 1]."""
    img = Image.open(path).convert('RGB')
    if max_size is not None:
        w, h = img.size
        scale = min(max_size / max(w, h), 1.0)
        if scale < 1.0:
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    img_np = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(img_np)


def save_comparison(original, rendered, path, step=None):
    """Save side-by-side comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(original.cpu().numpy())
    axes[0].set_title('Original')
    axes[0].axis('off')

    rendered_clamped = rendered.detach().cpu().clamp(0, 1).numpy()
    axes[1].imshow(rendered_clamped)
    title = 'Rendered'
    if step is not None:
        psnr = compute_psnr(original.cpu(), rendered.detach().cpu().clamp(0, 1))
        title += f' (Step {step}, PSNR: {psnr:.2f}dB)'
    axes[1].set_title(title)
    axes[1].axis('off')

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()


def train_representation(args):
    """Train GaussianImage for image representation."""
    device = torch.device(args.device)

    # Load image
    print(f"Loading image: {args.image}")
    target = load_image(args.image, max_size=args.max_size).to(device)
    H, W = target.shape[:2]
    print(f"Image size: {W}x{H}")

    # Create model
    num_gaussians = args.num_gaussians
    if num_gaussians is None:
        # Default: ~7 Gaussians per pixel / 8 params = use heuristic
        num_gaussians = max(1000, (H * W) // 5)
    print(f"Number of Gaussians: {num_gaussians}")

    model = GaussianImage(
        num_gaussians=num_gaussians,
        H=H, W=W,
        cholesky=(not args.rotation_scaling)
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {param_count:,} ({param_count * 4 / 1024:.1f} KB @ FP32)")

    # Determine if we need tiled rendering (only for very large cases)
    use_tiled = (H * W * num_gaussians) > 500_000_000  # ~2GB threshold
    if use_tiled:
        print(f"Using tiled rendering (tile_size={args.tile_size})")

    # Optimizer: Adam (paper uses Adan, but Adam is standard and works well)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_decay_steps, gamma=0.5)

    # Output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Training loop
    print(f"\nTraining for {args.steps} steps...")
    psnr_history = []
    best_psnr = 0.0
    start_time = time.time()

    pbar = tqdm(range(1, args.steps + 1), desc="Training")
    for step in pbar:
        optimizer.zero_grad()

        # Render
        rendered = model(use_tiled=use_tiled, tile_size=args.tile_size)

        # L2 loss
        loss = F.mse_loss(rendered, target)
        loss.backward()
        optimizer.step()
        scheduler.step()

        # Logging
        if step % args.log_interval == 0 or step == 1:
            with torch.no_grad():
                psnr = compute_psnr(target, rendered.clamp(0, 1))
                psnr_history.append((step, psnr))
                pbar.set_postfix(loss=f"{loss.item():.6f}", PSNR=f"{psnr:.2f}dB",
                                 lr=f"{scheduler.get_last_lr()[0]:.1e}")

                if psnr > best_psnr:
                    best_psnr = psnr

        # Save visualization
        if step % args.save_interval == 0 or step == args.steps:
            with torch.no_grad():
                save_comparison(target, rendered,
                              os.path.join(args.output_dir, f"step_{step:06d}.png"), step)

    elapsed = time.time() - start_time
    print(f"\nTraining complete in {elapsed:.1f}s")
    print(f"Best PSNR: {best_psnr:.2f} dB")

    # Final evaluation
    with torch.no_grad():
        rendered = model(use_tiled=use_tiled, tile_size=args.tile_size).clamp(0, 1)
        final_psnr = compute_psnr(target, rendered)
        print(f"Final PSNR: {final_psnr:.2f} dB")

        if min(H, W) >= 64:
            ms_ssim = compute_ms_ssim(target, rendered)
            print(f"Final MS-SSIM: {ms_ssim:.4f}")

        # Measure rendering speed
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.time()
        num_renders = 100
        for _ in range(num_renders):
            _ = model(use_tiled=False)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t1 = time.time()
        fps = num_renders / (t1 - t0)
        print(f"Rendering speed: {fps:.1f} FPS")

    # Save final comparison
    save_comparison(target, rendered, os.path.join(args.output_dir, "final_result.png"))

    # Plot training curve
    if psnr_history:
        steps, psnrs = zip(*psnr_history)
        plt.figure(figsize=(8, 5))
        plt.plot(steps, psnrs)
        plt.xlabel('Step')
        plt.ylabel('PSNR (dB)')
        plt.title('Training PSNR')
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(args.output_dir, "training_curve.png"), dpi=150)
        plt.close()

    # Save model
    model_path = os.path.join(args.output_dir, "model.pt")
    torch.save({
        'model_state_dict': model.state_dict(),
        'num_gaussians': num_gaussians,
        'H': H, 'W': W,
        'cholesky': not args.rotation_scaling,
        'psnr': final_psnr,
    }, model_path)
    print(f"Model saved to {model_path}")

    # Compression (optional)
    if args.compress:
        print("\n--- Compression Pipeline ---")
        compress(model, target, args, device)

    return model


def compress(model, target, args, device):
    """Run compression pipeline on trained model."""
    codec = GaussianImageCodec(
        model,
        cov_bits=args.cov_bits,
        rvq_stages=args.rvq_stages,
        rvq_codebook_size=args.rvq_codebook_size,
    ).to(device)

    codec.initialize()

    # Fine-tuning with quantization awareness
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(codec.cov_quantizer.parameters()) +
        list(codec.color_rvq.parameters()),
        lr=args.lr * 0.1
    )

    print(f"Quantization-aware fine-tuning for {args.finetune_steps} steps...")
    pbar = tqdm(range(1, args.finetune_steps + 1), desc="Fine-tuning")

    use_tiled = (model.H * model.W * model.num_gaussians) > 50_000_000

    for step in pbar:
        optimizer.zero_grad()

        if use_tiled:
            rendered = model(use_tiled=True, tile_size=args.tile_size)
            commitment_loss = torch.tensor(0.0, device=device)
        else:
            rendered, commitment_loss = codec.render_compressed()

        rec_loss = F.mse_loss(rendered, target)
        loss = rec_loss + args.lambda_commit * commitment_loss
        loss.backward()
        optimizer.step()

        if step % args.log_interval == 0:
            with torch.no_grad():
                psnr = compute_psnr(target, rendered.clamp(0, 1))
                bpp = codec.compute_bpp()
                pbar.set_postfix(PSNR=f"{psnr:.2f}dB", bpp=f"{bpp:.3f}")

    # Final compressed evaluation
    with torch.no_grad():
        if use_tiled:
            rendered = model(use_tiled=True, tile_size=args.tile_size).clamp(0, 1)
        else:
            rendered, _ = codec.render_compressed()
            rendered = rendered.clamp(0, 1)
        psnr = compute_psnr(target, rendered)
        bpp = codec.compute_bpp()
        print(f"Compressed PSNR: {psnr:.2f} dB")
        print(f"Bitrate: {bpp:.3f} bpp")

        save_comparison(target, rendered,
                       os.path.join(args.output_dir, "compressed_result.png"))

    # Save compressed data
    compressed = codec.encode()
    torch.save(compressed, os.path.join(args.output_dir, "compressed.pt"))
    print(f"Compressed data saved to {os.path.join(args.output_dir, 'compressed.pt')}")


def main():
    parser = argparse.ArgumentParser(description='GaussianImage: 2D Gaussian Splatting for Image Representation')

    # Input/Output
    parser.add_argument('--image', type=str, required=True, help='Path to input image')
    parser.add_argument('--output_dir', type=str, default='output', help='Output directory')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    parser.add_argument('--max_size', type=int, default=None, help='Max image dimension (for testing)')

    # Model
    parser.add_argument('--num_gaussians', type=int, default=None, help='Number of 2D Gaussians (default: auto)')
    parser.add_argument('--rotation_scaling', action='store_true', help='Use rotation+scaling decomposition instead of Cholesky')

    # Training
    parser.add_argument('--steps', type=int, default=50000, help='Training steps')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--lr_decay_steps', type=int, default=20000, help='LR decay step interval')
    parser.add_argument('--tile_size', type=int, default=64, help='Tile size for memory-efficient rendering')

    # Compression
    parser.add_argument('--compress', action='store_true', help='Run compression after training')
    parser.add_argument('--cov_bits', type=int, default=6, help='Quantization bits for covariance')
    parser.add_argument('--rvq_stages', type=int, default=2, help='RVQ stages')
    parser.add_argument('--rvq_codebook_size', type=int, default=8, help='RVQ codebook size')
    parser.add_argument('--finetune_steps', type=int, default=10000, help='Quantization-aware fine-tuning steps')
    parser.add_argument('--lambda_commit', type=float, default=0.25, help='Commitment loss weight')

    # Logging
    parser.add_argument('--log_interval', type=int, default=100, help='Log every N steps')
    parser.add_argument('--save_interval', type=int, default=5000, help='Save visualization every N steps')

    args = parser.parse_args()
    train_representation(args)


if __name__ == '__main__':
    main()
