# GaussianImage: the technical details

## Part 2: under the hood

### 2D Gaussian formation, and why the math matters

A 2D Gaussian has a center (mean position) and a 2x2 covariance matrix that controls its shape — circular, elliptical, stretched, rotated. The problem: covariance matrices need to be positive semi-definite. Let gradient descent freely optimize four matrix entries and you'll regularly produce invalid matrices that don't correspond to any real Gaussian.

So you don't store the covariance directly. You store a factorized form that's guaranteed valid, and reconstruct the covariance from it.

The paper tries two factorizations.

Cholesky decomposition splits the covariance into a lower triangular matrix L times its transpose:

Sigma = L * L^T, where L = [[l1, 0], [l2, l3]]

Three free parameters. Always valid. No constraints during optimization.

Rotation-scale decomposition factors into a rotation and scaling matrix, the way 3D GS does it:

Sigma = (R * S) * (R * S)^T

This gives you an angle and two scale factors — also three parameters.

Both produce equivalent results for image representation. Where they diverge is compression. The Cholesky form handles quantization better. This is the kind of thing you only discover when you actually try to build a working codec, not when you're writing equations on a whiteboard.

### Why accumulated blending works so well

Here's the old rendering equation from 3D GS, side by side with the new one.

3D GS alpha blending:
For each pixel, sort Gaussians by depth, then compute Color = sum of (color_n * alpha_n * T_n), where T_n = product of (1 - alpha_m) for all m before n, and alpha_n depends on opacity and distance falloff.

That T_n term is the problem. It's a running product. You can't compute Gaussian #500's contribution without first processing #1 through #499. Inherently sequential.

GaussianImage accumulated blending:
Color = sum of (color'_n * exp(-sigma_n))

Each Gaussian's contribution is independent. sigma_n is the Mahalanobis distance from the pixel to the Gaussian center. A local calculation. No sorting, no sequential dependencies.

The name "accumulated blending" is honestly a bit misleading. It's a weighted sum where weights decay with distance. The real insight: for single image representation there's no occlusion to model, so alpha blending is pure overhead. Remove it and you get both faster rendering and better quality, because every Gaussian actually contributes to every pixel it covers instead of getting cut off by the opacity threshold.

### Training

The training loop is dead simple:

1. Scatter 30,000 2D Gaussians at random positions across the image
2. Render with accumulated blending
3. Compute L2 loss against the target
4. Backprop, update parameters with the Adan optimizer
5. Repeat 50,000 times

Compare this to 3D GS training, which needs adaptive density control (splitting and cloning Gaussians in sparse regions, pruning in dense ones), camera parameter optimization, and structure-from-motion initialization. None of that applies here. There are no "empty" regions in a 2D image — every pixel needs covering — so a fixed Gaussian count works. Random initialization works. One viewpoint, no cameras.

Learning rate starts at 1e-3, halved every 20,000 steps. The whole thing finishes in under 2 minutes on a V100.

### Compression details

The codec gets more involved than the representation part.

Different attributes need different quantization because they have different sensitivities. Positions get 16-bit floats — generous, but shifting a Gaussian by even a pixel creates visible problems. Covariance parameters tolerate more noise, so 6-bit integers work. To keep quality reasonable at 6 bits, they learn a shared scale and offset factor during fine tuning:

quantized = floor(clamp((value - offset) / scale, 0, 2^b - 1))
reconstructed = quantized * scale + offset

This lets the system adapt to the quantization grid instead of rounding blindly.

For colors, they use RVQ with codebook size 8 and 2 quantization stages. Color vectors across Gaussians tend to cluster (think: hundreds of Gaussians in a blue sky, all roughly the same color), so a shared codebook compresses well. Codebooks start from K-means (5 iterations) and get refined via exponential moving average during fine tuning.

One detail worth flagging: the commitment loss matters more than you'd expect. It keeps codebook vectors close to the values they're supposed to represent. Remove it and PSNR drops by 3.15 dB. That's a huge degradation from losing a single loss term.

### What the ablation studies show

The ablations start from naive 3D GS and add changes one at a time. The progression is informative.

Switching from L1+SSIM loss to L2 halves training time with barely any quality difference. L2 gives smoother gradients, and for this setup that matters more than the structural awareness SSIM provides.

Replacing 3D Gaussians with 2D Gaussians is the single biggest win. PSNR goes up, training time drops by half again, FPS doubles, parameter count falls 6.5x.

Going from alpha blending to accumulated blending adds 0.8 dB PSNR while also speeding things up. I didn't expect that — you'd think the simpler model would sacrifice something. But removing the sequential dependency means every Gaussian fully contributes to every pixel it touches. In alpha blending, the opacity threshold can cause Gaussians to get ignored entirely.

Merging color and opacity costs 0.1 dB for 10% fewer parameters. Straightforward tradeoff.

### Loss function: L2 wins and that's weird

They tested L1, L2, SSIM, and every combination. L2 alone gives the best PSNR and the fastest training. SSIM predictably helps the MS-SSIM metric but hurts PSNR and doubles training time. L1 is worse across the board.

This goes against convention. Most image reconstruction work uses SSIM or a mix. The authors' explanation: the Gaussian representation is inherently smooth — each Gaussian covers a spatial region, not individual pixels — so the structural information SSIM provides is redundant. L2 already captures what you need. I buy that reasoning, though I'd be curious whether it holds at higher Gaussian counts.

### What it doesn't do well

Encoding is slow. Fitting 50,000 steps still takes ~100 seconds per image. That's fine if you store once and decode many times, but real time encoding is off the table.

Rate-distortion isn't best in class. VAE codecs like Balle18 compress better at the same quality. The win is entirely on decoding speed.

Bits-back coding helps compression ratios but adds enough latency that the authors basically present it as a theoretical curiosity.

### What I take away from this

The interesting move isn't any single technical choice. It's that decoding doesn't use a neural network at all. The Gaussian representation is just a list of parameters and a summation formula. No weight matrices, no forward passes. The GPU evaluates Gaussian functions and adds. That's what GPUs are actually good at.

I keep coming back to the fact that you can learn an explicit, readable set of parameters — not a black box network — and still get competitive quality. You pay for it in encoding speed, but for use cases where you store once and decode constantly (embedded devices, streaming, interactive tools), that tradeoff is obviously worth it.

2000 FPS decoding is a different world from what neural codecs currently offer. Whether the rate-distortion gap closes with future work is the real question.

---

*"GaussianImage: 1000 FPS Image Representation and Compression by 2D Gaussian Splatting" by Xinjie Zhang, Xingtong Ge et al. Available on arXiv (2403.08551). Code on GitHub.*
