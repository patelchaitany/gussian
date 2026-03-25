# GaussianImage: 2D Gaussian Splatting at 2000 FPS for image representation and compression

## Part 1: the big picture and core ideas

### What this paper actually does

You've probably heard of 3D Gaussian Splatting by now. It blew up for 3D scene reconstruction. The team behind GaussianImage asked a question that sounds almost too simple: what if you just... used 2D Gaussians to represent flat images?

It works way better than you'd expect. They stripped Gaussian Splatting down to two dimensions and ended up with an image codec that decodes at 1500-2000 FPS. Most neural image codecs manage maybe 15 FPS on a good day. That's not a small gap.

### The two camps and their problems

Image representation has been split between two approaches for a while, and neither is great.

JPEG and JPEG2000 are fast and everywhere, but push the bitrate low enough and you get blocky messes. We've all seen bad JPEG artifacts.

Then there are Implicit Neural Representations (INRs) — methods like SIREN, WIRE, I-NGP. These train a neural network to memorize an image pixel by pixel. Feed in coordinates, get back a color. The quality can be good, but the costs are rough:

- Training takes thousands of seconds, sometimes tens of thousands
- They need serious GPU memory
- Decoding means running a full network forward pass per pixel
- Forget about running these on a phone

So you're choosing between "fast but limited" and "good but way too slow and expensive."

### The idea

In 3D GS, you scatter a bunch of 3D Gaussian blobs in space. Each has a position, shape, color, opacity. To make an image, you project them onto a 2D screen and blend.

But if you only care about one flat image from one angle, the 3D part is pure waste. Just put 2D Gaussians directly on the image plane.

This sounds like a small tweak. It isn't. A 3D Gaussian carries 59 parameters (position, rotation, scale, spherical harmonics, opacity). A 2D Gaussian needs 8 (position, covariance, weighted color). That's 7.4x fewer parameters before you even start optimizing anything else. No camera matrices, no depth sorting, no projection math.

### How it works

Think of it as scattering thousands of tiny colored ellipses across an image. Each one has:

- A position (2 params) — where it sits on the image
- A covariance matrix (3 params) — its shape. Round, stretched, tilted. Stored as a Cholesky factorization so it's always mathematically valid.
- Weighted color coefficients (3 params) — what RGB color it adds, and how much

To get the color of a pixel, you check every Gaussian that overlaps it. Each contributes color based on distance from its center, following the usual bell curve falloff. Sum them up. Done.

### The rendering trick

This is the part I find most interesting.

3D Gaussian Splatting renders with alpha blending. You sort Gaussians by depth, then blend front to back. Each one partially blocks what's behind it. That requires sorting (expensive), computing accumulated transparency for each Gaussian (sequential, can't parallelize), and depth information (which a flat image doesn't have).

None of that applies to a flat image. There's no depth. Everything is on the same plane. So they replaced alpha blending with a plain weighted sum:

Pixel color = sum of each Gaussian's color contribution, weighted by distance falloff

Simple formula. But dropping alpha blending has a cascade of effects:

No sorting. Gaussian order is irrelevant, so the whole thing becomes embarrassingly parallel. No sequential transparency. Alpha blending forces you to process Gaussians in order because each one depends on the accumulated opacity of everything before it. With summation, every contribution is independent. Color absorbs opacity. Opacity only existed for the alpha blending math. Without it, you fold opacity into the color coefficients and drop from 9 to 8 parameters per Gaussian.

Rendering becomes pure parallel addition on the GPU. That's why it hits 2000 FPS.

### Compression

Representing images as Gaussians is interesting on its own, but the paper also builds a full image codec.

The compression has two stages. First, after fitting the Gaussians to an image, they quantize each type of parameter separately. Positions get 16-bit floats because even small position errors cause visible artifacts. Covariance parameters are less touchy, so 6-bit integers work, with learnable scale and offset factors that adapt during fine tuning. Color coefficients use Residual Vector Quantization (RVQ) — you build a shared codebook of common color patterns, store an index instead of the actual values, then quantize the residual error with another codebook. Since many Gaussians in, say, a blue sky end up with similar colors, the codebook saves real space.

Second, there's an optional trick: partial bits-back coding. The Gaussians have no inherent order (shuffle them and you get the same image), so storing them in a specific sequence wastes bits. Bits-back coding exploits this symmetry for extra compression — roughly log(N!) - log(N) bits saved for N Gaussians. The authors present this as a proof of concept though, because it's slow and undermines the whole "ultra fast codec" angle.

### The numbers

On the Kodak dataset:

| | GaussianImage | Best INR (I-NGP) | 3D GS |
|------|--------------|-------------------|--------|
| PSNR | 44.08 dB | 43.88 dB | 43.69 dB |
| Training time | 106 sec | 490 sec | 339 sec |
| Rendering FPS | 2092 | 1296 | 859 |
| GPU memory | 419 MiB | 1525 MiB | 557 MiB |
| Parameters | 560K | 300K | 3540K |

Best PSNR, fastest training, fastest rendering, 3.6x less GPU memory than I-NGP. They use 6.3x fewer parameters than 3D GS and still get better quality. Worth noting: the parameter count is higher than I-NGP (560K vs 300K), but each parameter is cheap to evaluate. It's a Gaussian function, not a neural network layer.

For compression, the codec matches COIN and COIN++ (the leading neural codecs) in rate-distortion while decoding at ~2000 FPS. COIN manages ~166 FPS. Balle18 does ~16 FPS.

---

*Part 2 gets into the math — covariance decomposition, the actual rendering equations, training details, and the ablation studies showing which design decisions carry the most weight.*
