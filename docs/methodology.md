# Methodology & Mathematical Formulations

This document presents the forensic motivation and exact mathematical formulations behind every algorithmic component in [`src/spectral_helix.py`](../src/spectral_helix.py): 2D FFT spectral filtering, learnable gated fusion, label-smoothed cross-entropy, differential AdamW optimization, cosine annealing, Exponential Moving Average (EMA) weights, perturbation-aware augmentations, and horizontal-flip Test-Time Augmentation (TTA).

> **Navigation:** [README](../README.md) · [Architecture](architecture.md) · **Methodology** · [Data Pipeline](data-pipeline.md) · [Code Walkthrough](code-walkthrough.md) · [Experiments & Results](experiments-and-results.md)

---

## 1. Frequency-Domain Forensic Motivation

### Why Synthetic Image Attribution Needs Both Domains

Modern text-to-image generators (diffusion transformers such as AuraFlow, Lumina, PixArt-$\Sigma$, Stable Diffusion 3 / 3.5, Tencent Hunyuan, and UNet-based models such as Playground v2.5 and SDXL-Turbo) synthesize images via distinct latent autoencoders, upsampling blocks, noise schedules, and attention topologies. Each architectural family imparts subtle **generator fingerprints**:

- **Spatial-domain artifacts**: Characteristic micro-textures, local color-channel correlations, sharp-vs-smooth high-contrast edges, and semantic rendering styles.
- **Frequency-domain artifacts**: Periodic spectral peaks from transposed/interpolated upsampling layers, generator-specific high-frequency spectral roll-off curves, and directional anisotropy in the 2D power spectrum.

### Robustness Against Test-Time Perturbations

A naive source attribution classifier can easily overfit to fragile cues—such as native image dimensions (in DLMMDD, all 7,000 training images are either `1024×1024` or `512×512`) or uncompressed PNG high-frequency noise. However, real-world and competition test images undergo **cropping, resizing, blurring, and JPEG re-compression** (`56.77%` of the 3,000 DLMMDD test images depart from native training dimensions, and `21.13%` are non-square).

**Spectral-HELIX** addresses this with three coordinated design choices:
1. **Backbone upgrade (ConvNeXt-Tiny over ResNet-50)**: Large `7 × 7` depthwise kernels and `LayerNorm2d` preserve broader spatial-frequency context than `3 × 3` ResNet blocks while remaining invariant to batch-statistics shifts.
2. **Feature-space 2D FFT Global Filtering (`GlobalFilterBlock`)**: Rather than applying an FFT to raw RGB pixels (where JPEG `8 × 8` DCT quantization or scaling shifts raw spatial frequencies drastically), the spectral branch performs learnable 2D frequency filtering on deep `256 × 8 × 8` ConvNeXt features, capturing global spatial correlations across the entire receptive field.
3. **Perturbation-aware augmentation + EMA + Flip TTA**: Simulates compression and photometric degradations during training, smooths optimization trajectories via EMA, and enforces reflection invariance at test time.

---

## 2. 2D FFT Global Filter Block (`GlobalFilterBlock`)

Implemented in [`GlobalFilterBlock`](../src/spectral_helix.py#L229-L242) (inspired by *Global Filter Networks for Image Classification*, Rao et al., NeurIPS 2021).

### 2.1 Forward Orthonormal 2D Real FFT

Given an input feature map $\mathbf{X} \in \mathbb{R}^{B \times C \times H \times W}$ with $C = 256$ and $H = W = 8$, the orthonormal 2D real Discrete Fourier Transform (`torch.fft.rfft2(x, norm='ortho')`) maps each channel $c$ of sample $b$ into the complex frequency plane:

$$\hat{X}_{b,c}[u, v] = \frac{1}{\sqrt{HW}} \sum_{h=0}^{H-1} \sum_{w=0}^{W-1} X_{b,c}[h, w] \exp\!\left(-2\pi i \left(\frac{u h}{H} + \frac{v w}{W}\right)\right)$$

for vertical frequency index $u \in \{0, \dots, H-1\}$ and non-redundant horizontal frequency index $v \in \{0, \dots, \lfloor W/2 \rfloor\}$ (i.e., $8 \times 5 = 40$ complex bins per channel). Using `norm='ortho'` ensures the transform is **unitary** (energy-preserving by Parseval's theorem):

$$\|\hat{\mathbf{X}}_{b,c}\|_2^2 \text{ (full spectrum)} = \|\mathbf{X}_{b,c}\|_2^2$$

which keeps activation and gradient scales well-conditioned across stacked spectral blocks.

### 2.2 Complex Spectral Filtering & Circular Convolution Equivalence

Each block owns a real-valued learnable parameter tensor $\mathbf{W}_{\text{param}} \in \mathbb{R}^{C \times H \times (\lfloor W/2 \rfloor + 1) \times 2}$, initialized as $\mathcal{N}(0, 0.02^2)$, and reinterpreted as a complex filter $\mathbf{K} \in \mathbb{C}^{C \times H \times (\lfloor W/2 \rfloor + 1)}$ via `torch.view_as_complex`:

$$K_c[u, v] = W_{\text{param}}[c, u, v, 0] + i \, W_{\text{param}}[c, u, v, 1]$$

Element-wise complex multiplication (Hadamard product, broadcast over batch $b$) modulates both **amplitude** ($|K_c[u,v]|$) and **phase** ($\arg K_c[u,v]$) independently at every `(channel, frequency)` bin:

$$\tilde{X}_{b,c}[u, v] = \hat{X}_{b,c}[u, v] \odot K_c[u, v]$$

By the **2D Circular Convolution Theorem**, pointwise multiplication in the Fourier domain is mathematically equivalent to a depthwise **global circular 2D convolution** with an $8 \times 8$ spatial kernel covering the entire feature map simultaneously.

### 2.3 Inverse Orthonormal FFT & Residual Connection

Transforming back to the spatial domain via `torch.fft.irfft2(x_filtered, s=(H, W), norm='ortho')` and applying channel-wise 2D dropout (`nn.Dropout2d(p=0.1)`) on the residual branch yields:

$$\mathbf{X}_{\text{ifft}} = \mathcal{F}_{2\text{D, ortho}}^{-1}\!\left(\mathcal{F}_{2\text{D, ortho}}(\mathbf{X}) \odot \mathbf{K}\right), \qquad \mathbf{Y} = \mathbf{X} + \operatorname{Dropout2d}_{p=0.1}\!\left(\mathbf{X}_{\text{ifft}}\right)$$

Note on initialization scale: because $\mathbf{W}_{\text{param}} \sim \mathcal{N}(0, 0.02^2)$, the spectral residual branch starts near zero ($\mathbf{Y} \approx \mathbf{X}$), giving the network a clean identity path at epoch 0 before gradually ramping up frequency filtering.

### 2.4 Stacked Nonlinear Spectral Mixing

`SpectralHELIX` stacks **three** `GlobalFilterBlock` layers interleaved with spatial-domain `GELU` nonlinearities:

$$\mathbf{F}_{\text{spec}} = \operatorname{GFB}_3\!\left(\operatorname{GELU}\!\left(\operatorname{GFB}_2\!\left(\operatorname{GELU}\!\left(\operatorname{GFB}_1(\operatorname{Conv}_{1\times 1}(\mathbf{F}))\right)\right)\right)\right)$$

Why interleave `GELU` in the spatial domain? Two linear frequency filters composed directly ($\mathbf{K}_2 \odot \mathbf{K}_1$) would collapse into a single linear filter. Applying `GELU` after each `irfft2` mixes harmonics across frequency bins, allowing blocks 2 and 3 to learn nonlinear cross-frequency interactions (e.g., co-occurrence of mid-frequency and high-frequency generator artifacts).

---

## 3. Dual-Branch Learnable Sigmoid Fusion Gate

From the shared ConvNeXt feature map $\mathbf{F} \in \mathbb{R}^{B \times 768 \times 8 \times 8}$, the two branches emit 10-class logit vectors:

$$\mathbf{z}_{\text{spatial}} = f_{\text{spatial}}(\mathbf{F}) \in \mathbb{R}^{B \times 10}, \qquad \mathbf{z}_{\text{spectral}} = f_{\text{spectral}}(\mathbf{F}) \in \mathbb{R}^{B \times 10}$$

A single learnable scalar parameter $\alpha = \text{gate\_logit} \in \mathbb{R}$ (initialized at $\alpha_0 = 0.0$) controls a convex combination of the two logit vectors:

$$g = \sigma(\alpha) = \frac{1}{1 + e^{-\alpha}} \in (0, 1)$$

$$\mathbf{z}_{\text{fused}} = g \cdot \mathbf{z}_{\text{spectral}} + (1 - g) \cdot \mathbf{z}_{\text{spatial}}$$

- **Initialization**: At step 0, $g = \sigma(0.0) = 0.500$, giving equal gradient flow to both branches.
- **Gradient behavior**: $\frac{\partial \mathbf{z}_{\text{fused}}}{\partial \alpha} = g(1 - g)\,(\mathbf{z}_{\text{spectral}} - \mathbf{z}_{\text{spatial}})$. If one branch consistently reduces loss more effectively than the other, $\alpha$ shifts smoothly in its favor while maintaining bounded convex interpolation.
- **Empirical equilibrium**: Inspecting the trained EMA checkpoint `spectral_helix_convnext_best.pth` reveals $\alpha_{\text{EMA}} = -0.008424 \implies g_{\text{EMA}} = \mathbf{0.497894}$ (`49.79%` spectral, `50.21%` spatial), confirming that both branches remained nearly equally active contributors rather than collapsing onto one pathway.

---

## 4. Loss Function: Label-Smoothed Cross-Entropy

Training optimizes `nn.CrossEntropyLoss(label_smoothing=0.05)` over $K = 10$ classes with smoothing factor $\varepsilon = 0.05$.

For a sample with ground-truth generator class $y \in \{0, \dots, 9\}$ and fused logits $\mathbf{z} = \mathbf{z}_{\text{fused}} \in \mathbb{R}^{10}$, let $p_k = \frac{e^{z_k}}{\sum_{j=0}^{9} e^{z_j}}$ be the predicted softmax probability. The smoothed target distribution $q$ is:

$$q_k = (1 - \varepsilon)\,\mathbb{I}[k = y] + \frac{\varepsilon}{K} = \begin{cases} 0.955 & \text{if } k = y \\ 0.005 & \text{if } k \neq y \end{cases}$$

and the per-sample loss is:

$$\mathcal{L}_{\text{LS}}(\mathbf{z}, y) = -\sum_{k=0}^{9} q_k \log p_k = -0.955 \log p_y - 0.005 \sum_{k \neq y} \log p_k$$

**Why label smoothing matters here:**
- Prevents logit explosion on visually similar generator pairs (e.g., `StableDiffusion3` vs `StableDiffusion3.5`), improving calibration.
- Better-calibrated softmax probabilities directly improve the probability-space **2-view horizontal-flip TTA** averaging at inference (overconfident single-view probabilities would otherwise dominate the average).

---

## 5. Differential Optimization & Cosine Annealing Schedule

### 5.1 AdamW with Two-Tier Differential Learning Rates

[`train_model()`](../src/spectral_helix.py#L310-L317) uses decoupled weight decay (`optim.AdamW`, $\lambda = 10^{-4}$, default $\beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-8}$) partitioned into **6 explicit parameter groups** across **2 learning-rate tiers**:

| Tier | Parameter Groups | Parameters | Initial LR ($\eta_0$) | Weight Decay ($\lambda$) | Rationale |
| :--- | :--- | ---: | :---: | :---: | :--- |
| **Pretrained Backbone** | `model.backbone` | `27,818,592` (`98.93%`) | `5e-5` | `1e-4` | Gentle fine-tuning preserves ImageNet multi-scale filters and avoids catastrophic forgetting. |
| **Spectral Branch & Heads** | `spectral_proj`, `spectral_blocks`, `spectral_head`, `spatial_head`, `gate_logit` | `300,181` (`1.07%`) | `5e-4` (`10×`) | `1e-4` | Randomly initialized layers adapt rapidly from scratch within the 25-epoch budget. |

The decoupled AdamW parameter update for parameter group $g$ at step $t$ is:

$$\theta_t = (1 - \eta_t \lambda)\,\theta_{t-1} - \eta_t \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

### 5.2 Cosine Annealing Learning Rate Schedule

`CosineAnnealingLR(optimizer, T_max=25)` (with PyTorch default $\eta_{\min} = 0$) is stepped **once per epoch** after all `219` minibatches complete. At epoch index $e \in \{0, 1, \dots, 24\}$ (0-indexed before stepping):

$$\eta(e) = \frac{1}{2}\,\eta_0 \left(1 + \cos\!\left(\frac{\pi e}{25}\right)\right)$$

| Epoch (1-indexed) | Progress ($e / 25$) | Backbone LR (`lr_backbone`) | Spectral & Heads LR (`lr_spectral`) |
| :---: | :---: | :---: | :---: |
| `1` | `0.00` | `5.000e-5` | `5.000e-4` |
| `6` | `0.20` | `4.523e-5` | `4.523e-4` |
| `13` | `0.48` | `2.657e-5` | `2.657e-4` |
| `19` | `0.72` | `9.064e-6` | `9.064e-5` |
| `25` | `0.96` | `1.971e-7` | `1.971e-6` |

---

## 6. Exponential Moving Average (EMA) Shadow Weights

Implemented in [`EMA`](../src/spectral_helix.py#L213-L226) with decay rate $\beta = 0.999$. After **every optimizer step** $t$ (219 steps per epoch, `5,475` steps across 25 epochs), every floating-point shadow parameter $s$ is updated in-place under `@torch.no_grad()`:

$$s_t = \beta \, s_{t-1} + (1 - \beta)\,\theta_t = 0.999 \, s_{t-1} + 0.001 \, \theta_t$$

### Analytical EMA Dynamics Across 25 Epochs

Expanding the recurrence shows that the shadow model averages parameters with an effective horizon of $\tau = \frac{1}{1 - \beta} = \mathbf{1,000\text{ steps}}$ ($\approx 4.57$ epochs), while initial weights $s_0$ decay exponentially as $\beta^t = 0.999^t$:

| End of Epoch | Cumulative Steps ($t$) | Retention of Initial Weights ($0.999^t$) | Cumulative Weight of Training Updates ($1 - 0.999^t$) |
| :---: | :---: | :---: | :---: |
| `1` | `219` | `80.32%` | `19.68%` |
| `5` | `1,095` | `33.44%` | `66.56%` |
| `10` | `2,190` | `11.18%` | `88.82%` |
| `15` | `3,285` | `3.74%` | `96.26%` |
| `20` | `4,380` | `1.25%` | `98.75%` |
| `25` | `5,475` | `0.42%` | `99.58%` |

**Practical implications:**
- Because there is no EMA decay warm-up schedule, early epochs lag behind the online model as `80.3%` of initialization remains after epoch 1; by epochs 15–25 (when cosine LR decays into a flat basin), `>96%` of the shadow weights reflect smoothed late-stage iterates, yielding flatter minima and stronger generalization on perturbed test images.
- `EMA.update` also copies all `model.buffers()` directly (`s.copy_(p)`), though ConvNeXt-Tiny + Spectral-HELIX has `0` registered buffers.

---

## 7. Compression- & Perturbation-Aware Augmentation Strategy

To bridge the gap between clean native-resolution training PNGs (`1024×1024` / `512×512`) and heavily degraded test PNGs (`1,163` resolutions, blur, cropping, and re-compression), [`train_transforms`](../src/spectral_helix.py#L129-L146) applies a two-stage PIL + Tensor pipeline:

```mermaid
flowchart LR
    RAW["PIL RGB Image (1024x1024 or 512x512)"] --> R288["Resize(288x288, antialias=True)"]
    R288 --> RRC["RandomResizedCrop(256x256, scale=0.8..1.0)"]
    RRC --> ROT["RandomRotation(+-15 deg)"]
    ROT --> FLIP["RandomHorizontalFlip(p=0.5)"]
    FLIP --> JPEG["RandomApply(p=0.5): RandomJPEG_Compression(Q in 60..94)"]
    JPEG --> TEN["ToImage + ToDtype(float32, scale=True)"]
    TEN --> DEG["RandomApply(p=0.5) -> RandomChoice (1/3 each): ColorJitter | GaussianBlur | Grayscale"]
    DEG --> NORM["ImageNet Normalize (mean/std)"]
```

### Custom `RandomJPEG_Compression`

Implemented in [`RandomJPEG_Compression`](../src/spectral_helix.py#L113-L126):
- Triggered on PIL images with overall probability $p = 0.5$ via `v2.RandomApply([RandomJPEG_Compression(p=1.0)], p=0.5)`.
- Samples an integer JPEG quality factor $Q \sim \operatorname{Uniform}\{60, 61, \dots, 94\}$ (`torch.randint(60, 95, (1,))` — upper bound `95` is exclusive in PyTorch).
- Encodes the PIL image to an in-memory `io.BytesIO()` JPEG stream (`8 × 8` block DCT + chroma subsampling + quantization) and immediately decodes it back via `Image.open(buffer).convert('RGB')`.
- Forces both the ConvNeXt backbone and the 2D FFT spectral branch to ignore fragile uncompressed PNG noise and instead rely on compression-resilient generator fingerprints.

### Stochastic Degradation Branch

With `p = 0.5`, exactly one of three tensor-level perturbations is applied (`16.67%` effective marginal probability each; `50%` clean pass-through):
1. `ColorJitter(brightness=0.2, contrast=0.2)` — breaks simple luminance/exposure shortcuts.
2. `GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))` — attenuates extreme high frequencies to build blur robustness.
3. `RandomGrayscale(p=1.0)` — strips chroma cues completely (`1/6` of all training samples), forcing structural and luminance-spectrum attribution.

---

## 8. Inference: 2-View Horizontal-Flip TTA

At test time, [`generate_submission()`](../src/spectral_helix.py#L369-L410) loads the best EMA shadow checkpoint (`spectral_helix_convnext_best.pth`), applies deterministic `test_transforms` (`Resize((256, 256), antialias=True)` → float32 → ImageNet Normalize), and evaluates each batch $\mathbf{X} \in \mathbb{R}^{B \times 3 \times 256 \times 256}$ alongside its horizontally mirrored counterpart $\mathbf{X}_{\text{flip}} = \operatorname{flip}_W(\mathbf{X})$ (`torch.flip(images, dims=[3])`):

$$\mathbf{p}_{\text{TTA}}(\mathbf{X}) = \frac{1}{2}\left[\operatorname{softmax}\!\left(f_{\text{EMA}}(\mathbf{X})\right) + \operatorname{softmax}\!\left(f_{\text{EMA}}(\mathbf{X}_{\text{flip}})\right)\right]$$

$$\hat{y} = \arg\max_{k \in \{0, \dots, 9\}} \left[\mathbf{p}_{\text{TTA}}(\mathbf{X})\right]_k$$

**Why probability-space averaging?**
- Horizontal flipping preserves all generator spatial-frequency signatures while eliminating directional phase/pose variance, matching the `RandomHorizontalFlip(p=0.5)` symmetry seen during training.
- Averaging post-softmax probabilities (bounded on the probability simplex $\Delta^9$) prevents an uncalibrated outlier logit magnitude on one view from overwhelming the complementary view, at only a `2×` inference-compute cost (still well under a minute on GPU for 3,000 images).

---

## 9. Related Documentation

- **[Architecture](architecture.md)** — Exact layer-by-layer tensor shapes, `rfft2`/`irfft2` dimensions, and parameter breakdown.
- **[Data Pipeline](data-pipeline.md)** — Empirical train-vs-test dataset diagnostics explaining why these augmentations matter.
- **[Code Walkthrough](code-walkthrough.md)** — Exact line-by-line mapping of every equation above to [`src/spectral_helix.py`](../src/spectral_helix.py).
- **[Experiments & Results](experiments-and-results.md)** — Verified Kaggle Private LB results (#17, `0.980666`) and checkpoint statistics.
