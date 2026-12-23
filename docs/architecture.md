# System Architecture — Spectral-HELIX

This document details the end-to-end architecture of **Spectral-HELIX**, a dual-domain (**spatial + 2D frequency**) neural network built in [`src/spectral_helix.py`](../src/spectral_helix.py) for 10-way closed-set **synthetic image source attribution** in the DLMMDD Workshop (ICANN) Kaggle competition.

> **Navigation:** [README](../README.md) · **Architecture** · [Methodology](methodology.md) · [Data Pipeline](data-pipeline.md) · [Code Walkthrough](code-walkthrough.md) · [Experiments & Results](experiments-and-results.md)

---

## 1. Architectural Overview & Design Rationale

Text-to-image generative models leave complementary forensic traces across two representational domains:

1. **Spatial domain** — high-level texture statistics, edge transitions, local brushwork/lighting priors, and patch-level semantic artifacts captured effectively by modern convolutional backbones.
2. **2D Frequency domain** — periodic upsampling grids, VAE decoder spectral roll-off, and denoiser-specific energy signatures distributed globally across spatial frequencies.

When test images undergo post-processing perturbations such as random cropping, rescaling, blurring, or JPEG re-compression (verified across `56.77%` of the DLMMDD test set in [Data Pipeline](data-pipeline.md)), relying solely on one domain risks degradation. **Spectral-HELIX** extracts a shared dense feature grid via a pretrained **ConvNeXt-Tiny** backbone and forks it into two specialized attribution pathways:

- **Spatial Branch (`spatial_head`)**: Global average pooling followed by dropout and linear classification directly on the `768`-channel ConvNeXt feature map.
- **Spectral Branch (`spectral_proj` → `spectral_blocks` → `spectral_head`)**: Compresses channels from `768 → 256` via a `1×1` convolution, processes the `8 × 8` grid through **three residual 2D FFT `GlobalFilterBlock` layers** interleaved with `GELU`, and projects to 10 logits via a 2-layer MLP head.
- **Learnable Sigmoid Gate (`gate_logit`)**: Dynamically blends the two logit vectors via $g = \sigma(\text{gate\_logit})$, outputting $g \cdot z_{\text{spectral}} + (1 - g) \cdot z_{\text{spatial}}$.
- **EMA & Flip TTA Wrappers**: An **Exponential Moving Average** (`decay = 0.999`) tracks smoothed shadow parameters throughout training, and **2-view horizontal-flip Test-Time Augmentation** averages softmax probabilities at inference.

---

## 2. End-to-End Architecture Diagram

```mermaid
flowchart TD
    IN["Input RGB Tensor [B, 3, 256, 256]"] --> BB["ConvNeXt-Tiny Backbone (base_model.features, 27.82M params)"]
    BB --> FEAT["Shared Feature Grid [B, 768, 8, 8]"]

    subgraph SPAT["Spatial Branch (7,690 params)"]
        SP_POOL["AdaptiveAvgPool2d(1) + Flatten -> [B, 768]"]
        SP_DROP["Dropout(p=0.3)"]
        SP_FC["Linear(768 -> 10)"]
        SP_POOL --> SP_DROP --> SP_FC
    end

    subgraph SPEC["2D FFT Spectral Branch (292,490 params)"]
        PROJ["spectral_proj: Conv2d(768 -> 256, k=1) -> [B, 256, 8, 8]"]
        GFB1["GlobalFilterBlock 1: rfft2 -> Complex Weight [256,8,5,2] -> irfft2 + Dropout2d(0.1) + Residual"]
        ACT1["GELU"]
        GFB2["GlobalFilterBlock 2: 2D FFT Global Spectral Filter + Residual"]
        ACT2["GELU"]
        GFB3["GlobalFilterBlock 3: 2D FFT Global Spectral Filter + Residual"]
        SH_POOL["AdaptiveAvgPool2d(1) + Flatten -> [B, 256]"]
        SH_MLP["Linear(256 -> 128) -> GELU -> Dropout(0.3) -> Linear(128 -> 10)"]
        PROJ --> GFB1 --> ACT1 --> GFB2 --> ACT2 --> GFB3 --> SH_POOL --> SH_MLP
    end

    FEAT --> SP_POOL
    FEAT --> PROJ

    SP_FC --> SP_LOG["spatial_logits [B, 10]"]
    SH_MLP --> SPEC_LOG["spectral_logits [B, 10]"]

    GATE["Learnable Scalar: gate_logit -> g = sigmoid(gate_logit)"] --> FUSE["Fused Logits: g * spectral + (1 - g) * spatial [B, 10]"]
    SPEC_LOG --> FUSE
    SP_LOG --> FUSE

    FUSE --> TRAIN_OUT["Training: CrossEntropyLoss(label_smoothing=0.05) + AdamW + EMA(0.999)"]
    FUSE --> INF_OUT["Inference: EMA Shadow + 2-View Horizontal-Flip Softmax TTA -> argmax (0..9)"]
```

---

## 3. Inside a Single `GlobalFilterBlock`

Each of the three stacked `GlobalFilterBlock` modules operates entirely in the 2D real-input Fourier domain (inspired by GFNet), performing a **global circular convolution** over the full `8 × 8` feature map with $O(HW \log(HW))$ complexity and per-channel learnable frequency filters:

```mermaid
flowchart LR
    X["Input x [B, 256, 8, 8] (float32)"] --> RFFT["torch.fft.rfft2(x, norm='ortho') -> [B, 256, 8, 5] (complex64)"]
    W["complex_weight [256, 8, 5, 2] (float32 Param)"] --> VC["torch.view_as_complex -> [256, 8, 5] (complex64)"]
    RFFT --> MUL["Elementwise Complex Product (x_fft * weight) -> [B, 256, 8, 5]"]
    VC --> MUL
    MUL --> IRFFT["torch.fft.irfft2(s=(8,8), norm='ortho') -> [B, 256, 8, 8] (float32)"]
    IRFFT --> DROP["nn.Dropout2d(p=0.1)"]
    X --> ADD["Residual Add: x + drop_path(x_ifft)"]
    DROP --> ADD
    ADD --> OUT["Output [B, 256, 8, 8] (float32)"]
```

### Why the Frequency Tensor Has Width `5`

For a real-valued 2D feature map of spatial size $H \times W = 8 \times 8$, the 2D Discrete Fourier Transform obeys **Hermitian conjugate symmetry**:

$$X[u, W - v] = \overline{X[(-u) \bmod H,\, v]}$$

`torch.fft.rfft2` computes only the non-redundant half-spectrum of size $H \times (\lfloor W/2 \rfloor + 1) = 8 \times (8 // 2 + 1) = 8 \times 5$. Storing `complex_weight` as a real `float32` tensor of shape `(256, 8, 5, 2)` (last axis = `[real, imag]`) and viewing it as `complex64` during `forward()` ensures full compatibility with standard real-valued optimizers (`AdamW`) and checkpoint serialization.

---

## 4. Exact Layer-by-Layer Tensor Shapes

Every intermediate tensor shape below is verified for batch size $B$ (default `32`) and input resolution `256 × 256` (`CONFIG["crop_size"] = 256`):

### 4.1 ConvNeXt-Tiny Feature Backbone (`self.backbone = base_model.features`)

ConvNeXt-Tiny replaces `BatchNorm2d` with `LayerNorm2d`, uses `7 × 7` depthwise convolutions with `4×` inverted bottlenecks and learnable `layer_scale` parameters inside each `CNBlock`, and downsamples by a total factor of **$32\times$** (`4 × 2 × 2 × 2`):

| Stage / Index | TorchVision Layer Structure | Spatial Stride | Output Shape | Parameters | Tensors |
| :--- | :--- | :---: | :--- | ---: | :---: |
| Input | Normalized RGB tensor | — | `[B, 3, 256, 256]` | — | — |
| `backbone.0` | Stem: `Conv2d(3→96, k=4, s=4)` + `LayerNorm2d(96)` | `4×` | `[B, 96, 64, 64]` | `4,896` | `4` |
| `backbone.1` | Stage 1: `3 × CNBlock(C=96, dw 7×7, mlp 384)` | `1×` | `[B, 96, 64, 64]` | `237,888` | `27` |
| `backbone.2` | Downsample: `LayerNorm2d(96)` + `Conv2d(96→192, k=2, s=2)` | `2×` | `[B, 192, 32, 32]` | `74,112` | `4` |
| `backbone.3` | Stage 2: `3 × CNBlock(C=192, dw 7×7, mlp 768)` | `1×` | `[B, 192, 32, 32]` | `918,144` | `27` |
| `backbone.4` | Downsample: `LayerNorm2d(192)` + `Conv2d(192→384, k=2, s=2)` | `2×` | `[B, 384, 16, 16]` | `295,680` | `4` |
| `backbone.5` | Stage 3: `9 × CNBlock(C=384, dw 7×7, mlp 1536)` | `1×` | `[B, 384, 16, 16]` | `10,817,280` | `81` |
| `backbone.6` | Downsample: `LayerNorm2d(384)` + `Conv2d(384→768, k=2, s=2)` | `2×` | `[B, 768, 8, 8]` | `1,181,184` | `4` |
| `backbone.7` | Stage 4: `3 × CNBlock(C=768, dw 7×7, mlp 3072)` | `1×` | `[B, 768, 8, 8]` | `14,289,408` | `27` |
| **Backbone Subtotal** | **`ConvNeXt_Tiny_Weights.DEFAULT` (`features` only)** | **`32×` total** | **`[B, 768, 8, 8]`** | **`27,818,592`** | **`178`** |

> **Architectural note:** ConvNeXt-Tiny's classification head (`avgpool` + `LayerNorm2d` + `Linear(768→1000)`) is discarded; only `base_model.features` is retained. Because ConvNeXt uses `LayerNorm2d` rather than `BatchNorm2d`, the entire model contains **zero non-trainable running buffers** (`model.buffers()` is empty).

### 4.2 Dual Attribution Branches & Gated Fusion

| Module / Operation | Input Shape | Output Shape | Dtype | Parameters |
| :--- | :--- | :--- | :--- | ---: |
| `spatial_head.0` (`AdaptiveAvgPool2d(1)`) | `[B, 768, 8, 8]` | `[B, 768, 1, 1]` | `float32` | `0` |
| `spatial_head.1` (`Flatten`) | `[B, 768, 1, 1]` | `[B, 768]` | `float32` | `0` |
| `spatial_head.2` (`Dropout(0.3)`) | `[B, 768]` | `[B, 768]` | `float32` | `0` |
| `spatial_head.3` (`Linear(768 → 10)`) | `[B, 768]` | `[B, 10]` | `float32` | `7,690` |
| `spectral_proj` (`Conv2d(768 → 256, k=1)`) | `[B, 768, 8, 8]` | `[B, 256, 8, 8]` | `float32` | `196,864` |
| `spectral_blocks.0` (`GlobalFilterBlock` #1: `rfft2` → mul → `irfft2`) | `[B, 256, 8, 8]` | `[B, 256, 8, 8]` (FFT: `[B, 256, 8, 5]`) | `float32` / `complex64` | `20,480` |
| `spectral_blocks.1` (`GELU`) | `[B, 256, 8, 8]` | `[B, 256, 8, 8]` | `float32` | `0` |
| `spectral_blocks.2` (`GlobalFilterBlock` #2) | `[B, 256, 8, 8]` | `[B, 256, 8, 8]` (FFT: `[B, 256, 8, 5]`) | `float32` / `complex64` | `20,480` |
| `spectral_blocks.3` (`GELU`) | `[B, 256, 8, 8]` | `[B, 256, 8, 8]` | `float32` | `0` |
| `spectral_blocks.4` (`GlobalFilterBlock` #3) | `[B, 256, 8, 8]` | `[B, 256, 8, 8]` (FFT: `[B, 256, 8, 5]`) | `float32` / `complex64` | `20,480` |
| `spectral_head.0` (`AdaptiveAvgPool2d(1)`) | `[B, 256, 8, 8]` | `[B, 256, 1, 1]` | `float32` | `0` |
| `spectral_head.1` (`Flatten`) | `[B, 256, 1, 1]` | `[B, 256]` | `float32` | `0` |
| `spectral_head.2` (`Linear(256 → 128)`) | `[B, 256]` | `[B, 128]` | `float32` | `32,896` |
| `spectral_head.3` (`GELU`) | `[B, 128]` | `[B, 128]` | `float32` | `0` |
| `spectral_head.4` (`Dropout(0.3)`) | `[B, 128]` | `[B, 128]` | `float32` | `0` |
| `spectral_head.5` (`Linear(128 → 10)`) | `[B, 128]` | `[B, 10]` | `float32` | `1,290` |
| `gate_logit` (`nn.Parameter(0.0)`) + Gated Sum | `2 × [B, 10]` + `()` | `[B, 10]` | `float32` | `1` |

---

## 5. Parameter Budget Summary

Verified directly from the saved EMA checkpoint `spectral_helix_convnext_best.pth` (`112,548,704` bytes / `107.33 MB`, `190` `float32` tensors):

| Component | Parameters | Share of Model | Learning Rate Group |
| :--- | ---: | ---: | :--- |
| `backbone` (ConvNeXt-Tiny `features`) | `27,818,592` | `98.9325%` | `lr_backbone = 5e-5` |
| `spectral_proj` (`1×1` Conv `768 → 256`) | `196,864` | `0.7001%` | `lr_spectral = 5e-4` |
| `spectral_blocks` (`3 × GlobalFilterBlock`) | `61,440` | `0.2185%` | `lr_spectral = 5e-4` |
| `spectral_head` (`256 → 128 → 10` MLP) | `34,186` | `0.1216%` | `lr_spectral = 5e-4` |
| `spatial_head` (`768 → 10` Linear) | `7,690` | `0.0273%` | `lr_spectral = 5e-4` |
| `gate_logit` (scalar fusion parameter) | `1` | `0.0000%` | `lr_spectral = 5e-4` |
| **Total Trainable Parameters** | **`28,118,773`** | **`100.0000%`** | **`98.93%` low-LR / `1.07%` high-LR** |

The entire dual-domain spectral machinery plus both classifier heads adds only **`300,181` parameters (`1.07%` overhead)** on top of ConvNeXt-Tiny, keeping GPU memory and throughput virtually identical to a vanilla ConvNeXt-Tiny classifier while adding global frequency-domain filtering.

---

## 6. Spatial Grid Coupling & Resolution Constraint

A critical architectural detail in [`SpectralHELIX.__init__`](../src/spectral_helix.py#L246-L279):

- `crop_size = 256` was deliberately chosen over standard ImageNet `224 × 224` so that more high-frequency texture survives resizing (`65,536` pixels vs `50,176`, a `30.6%` pixel-area increase) and yields an even power-of-two `8 × 8` feature grid (`256 / 32 = 8`).
- `grid_size = 8` is **hardcoded** when constructing `GlobalFilterBlock(256, 8, 8)`. Because `complex_weight` has fixed spatial dimensions `(8, 5)`, feeding any resolution other than `256 × 256` (e.g., `224 × 224`, which produces a `7 × 7` grid and `rfft2` shape `[B, 256, 7, 4]`) will raise a PyTorch broadcasting error at `x_fft * weight`. Changing `crop_size` therefore requires updating `grid_size = crop_size // 32` accordingly.

---

## 7. Repository & Artifact Layout

### Tracked Repository Files

| Path | Purpose |
| :--- | :--- |
| [`README.md`](../README.md) | Project overview, leaderboard summary, quickstart, CLI reference, and documentation index. |
| [`src/spectral_helix.py`](../src/spectral_helix.py) | Self-contained 434-line CLI module containing `CONFIG`, transforms, `SIADataset`, `EMA`, `GlobalFilterBlock`, `SpectralHELIX`, training engine, and flip-TTA inference. |
| [`assets/leaderboard.png`](../assets/leaderboard.png) | Verified Kaggle Private Leaderboard screenshot (#17, `0.980666`, 4 entries). |
| [`submission_pseudo.csv`](../submission_pseudo.csv) | Tracked best Kaggle competition submission (`3,000` test predictions, `ID,TARGET`, `20,688 B`, balanced `276–322` across classes `0`–`9`). |
| [`Data/README.md`](../Data/README.md) | Tracked dataset download & layout guide linking to the [Kaggle Data Page](https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge/data) and Kaggle CLI command. |
| [`Data/Data/Training/README.md`](../Data/Data/Training/README.md) | Tracked placeholder for the `7,000` labeled training PNGs (safe for `SIADataset`, which reads CSV rows rather than directory listings). |
| [`Data/Data/Test/README.md`](../Data/Data/Test/README.md) | Tracked placeholder for the `3,000` unlabeled test PNGs. |
| [`requirements.txt`](../requirements.txt) | Minimum Python package versions (`torch>=2.1.0`, `torchvision>=0.16.0`, `pandas>=2.0.0`, `pillow>=10.0.0`). |
| [`.gitignore`](../.gitignore) | Excludes raw dataset images/CSVs, `sample_submission.csv`, and `.pth` checkpoints while tracking `submission_pseudo.csv` and `Data/` placeholder READMEs. |
| `docs/*.md` | Five-part technical recall suite (`architecture`, `methodology`, `data-pipeline`, `code-walkthrough`, `experiments-and-results`). |

### Local-Only Runtime Artifacts (Excluded via [`.gitignore`](../.gitignore))

| Local Path | Role |
| :--- | :--- |
| `Data/Data/Training/*.png` & `Data/Data/Test/*.png` | 7,000 training PNGs and 3,000 test PNGs downloaded from [Kaggle](https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge/data). |
| `Data/Data/training.csv` & `Data/Data/test.csv` | Split metadata (`ID,path,y` and `ID,path`). |
| `Data/Data/sources.txt` | Index-to-generator mapping for classes `0`–`9`. |
| `Data/Data/sample_submission.csv` (and root copy) | 3,000-row Kaggle submission template (`ID,TARGET`). |
| `spectral_helix_convnext_best.pth` | Saved best EMA `state_dict` (`107.33 MB`, 190 tensors) — **not committed to Git**; reproduced locally via [`src/spectral_helix.py`](../src/spectral_helix.py). |
| `Data/Data/submission.csv` | Default output path for locally generated TTA test predictions (`ID,TARGET`). |

---

## 8. Related Documentation

- **[Methodology](methodology.md)** — Full mathematical derivations of `GlobalFilterBlock`, gated logit fusion, label-smoothed cross-entropy, differential AdamW, cosine annealing, EMA dynamics, and flip TTA.
- **[Data Pipeline](data-pipeline.md)** — Exact 10-class dataset breakdown, train-vs-test resolution shift findings, and `SIADataset` path/schema handling.
- **[Code Walkthrough](code-walkthrough.md)** — Symbol-by-symbol walkthrough of [`src/spectral_helix.py`](../src/spectral_helix.py) including honest implementation quirks.
- **[Experiments & Results](experiments-and-results.md)** — Verified Kaggle Private LB results, checkpoint inspection, and reproducible CLI commands.
