# Experiments, Results & Reproducibility

This document consolidates the verified **DLMMDD Workshop (ICANN)** Kaggle competition results, trained checkpoint diagnostics, complete hyperparameter configuration, and copy-pasteable CLI recipes for reproducing training and TTA submission generation.

> **Navigation:** [README](../README.md) · [Architecture](architecture.md) · [Methodology](methodology.md) · [Data Pipeline](data-pipeline.md) · [Code Walkthrough](code-walkthrough.md) · **Experiments & Results**

---

## 1. Competition Overview & Evaluation Protocol

| Field | Details |
| :--- | :--- |
| **Competition** | [DLMMDD Workshop: Synthetic Image Attribution (ICANN)](https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge) |
| **Participant / Team** | Manish Gayen |
| **Problem Formulation** | 10-way closed-set synthetic image source attribution (`0`–`9`) |
| **Dataset Split** | `7,000` labeled training PNGs (`700 / class`) + `3,000` perturbed unlabeled test PNGs |
| **Evaluation Metric** | **Categorization Accuracy** ($\frac{1}{N}\sum_{i=1}^{N}\mathbb{I}[\hat{y}_i = y_i]$, higher is better) |
| **Submission Format** | `3,000`-row CSV with columns `ID,TARGET` (integer class IDs `0`–`9`) |

---

## 2. Verified Kaggle Private Leaderboard Results

### Final Standing

| Metric | Verified Result |
| :--- | :--- |
| **Final (Private LB) Rank** | **#17** |
| **Public → Private Rank Movement** | **`▼ 6`** (stood at **#11** on Public LB before finalizing at **#17** on Private LB) |
| **Private LB Score** | **`0.980666`** (**98.07%** Categorization Accuracy) |
| **Total Submissions (Entries)** | **`4`** |
| **Tracked Best Submission** | [`submission_pseudo.csv`](../submission_pseudo.csv) (`3,000` test predictions, `20,688 B`, `ID,TARGET`) |

![Kaggle Private Leaderboard — Manish Gayen (#17, 0.980666)](../assets/leaderboard.png)

### Local Leaderboard Neighborhood (from [`assets/leaderboard.png`](../assets/leaderboard.png))

| Private Rank | Rank Shift | Team / Participant | Private LB Score | Entries | Gap to #17 |
| :---: | :---: | :--- | :---: | :---: | :---: |
| `#15` | `▲ 5` | Vaidheeswaran C R | `0.983333` | `3` | `+0.002667` |
| `#16` | `▲ 1` | Muhammad | `0.981333` | `26` | `+0.000667` |
| **`#17`** | **`▼ 6`** | **Manish Gayen (Spectral-HELIX)** | **`0.980666`** | **`4`** | **`0.000000`** |
| `#18` | `▲ 7` | Sathya Narayanan 8 | `0.980000` | `2` | `-0.000666` |
| `#19` | `▼ 1` | gh | `0.980000` | `52` | `-0.000666` |

**Takeaways from the verified standings:**
- **Razor-thin top-20 margins**: Scores near #17 are quantized in steps of `0.000667` ($\approx 1/1500$ or $2/3000$). Spectral-HELIX finished just **1 step (`0.000667`) behind #16** and **4 steps (`0.002667`) behind #15**—achieving `98.07%` accuracy on heavily cropped, resized, and degraded synthetic images with only **4 total competition entries** (compared to 26–52 entries by neighboring teams).
- **Strong perturbation generalization**: Despite `56.77%` of test images deviating from the native `1024²`/`512²` training resolutions (`21.13%` non-square), the dual-domain ConvNeXt-Tiny + 2D FFT architecture + compression-aware augmentation + EMA + horizontal-flip TTA sustained `>98%` closed-set attribution accuracy.

### Tracked Best Submission ([`submission_pseudo.csv`](../submission_pseudo.csv))

The best competition submission is tracked directly at repository root as [`submission_pseudo.csv`](../submission_pseudo.csv) (`20,688` bytes, `3,000` prediction rows, columns `ID,TARGET`, `0` nulls, exact `ID` order parity with `Data/Data/test.csv` from `6` to `9998`):

| Class ID | Generator (`sources.txt`) | Predicted Test Count | Predicted Share |
| :---: | :--- | :---: | :---: |
| `0` | AuraFlow | `304` | `10.13%` |
| `1` | Freepik | `300` | `10.00%` |
| `2` | Lumina | `299` | `9.97%` |
| `3` | Photon | `304` | `10.13%` |
| `4` | Pixart(sigma) | `305` | `10.17%` |
| `5` | Playground v2.5 | `298` | `9.93%` |
| `6` | StableDiffusion3 | `322` | `10.73%` |
| `7` | StableDiffusion3.5 | `276` | `9.20%` |
| `8` | StableDiffusionXL-Turbo | `300` | `10.00%` |
| `9` | Tencent Hunyuan | `292` | `9.73%` |
| **Total** | **10 Closed-Set Generators** | **`3,000`** | **`100.00%`** |

> **Artifact Policy:** [`submission_pseudo.csv`](../submission_pseudo.csv) is the sole CSV tracked in Git. All other CSVs (`sample_submission.csv`, `Data/Data/*.csv`), raw PNG images, and `.pth` model checkpoints remain ignored via [`.gitignore`](../.gitignore). No `.pth` checkpoints are committed; reproduce `spectral_helix_convnext_best.pth` locally using [`src/spectral_helix.py`](../src/spectral_helix.py).

---

## 3. Trained Checkpoint Diagnostics (`spectral_helix_convnext_best.pth`)

Direct read-only inspection of the local trained EMA checkpoint (`spectral_helix_convnext_best.pth`, **not committed to Git**—excluded via [`.gitignore`](../.gitignore) and reproducible via [`src/spectral_helix.py`](../src/spectral_helix.py)) verifies the exact saved model state:

| Checkpoint Property | Verified Value |
| :--- | :--- |
| **File Size** | `112,548,704` bytes (`107.33 MB`) |
| **Serialization Format** | PyTorch ZIP `state_dict` (`194` archive entries, `190` parameter tensors, saved from `cuda:0`) |
| **Storage Dtype** | `100%` `float32` (`28,118,773` total parameters; `0` buffers) |
| **Learned `gate_logit` (EMA)** | **`-0.008424`** |
| **Effective Fusion Gate $g = \sigma(\text{gate\_logit})$** | **`0.497894`** (`49.79%` spectral branch / `50.21%` spatial branch) |

### Non-Backbone Learned Weight Statistics

| Tensor Key | Shape | Parameters | Mean | $L_2$ Norm | Min / Max |
| :--- | :--- | ---: | ---: | ---: | :---: |
| `spectral_proj.weight` | `(256, 768, 1, 1)` | `196,608` | `-0.000017` | `9.2777` | `-0.0422 / +0.0420` |
| `spectral_proj.bias` | `(256,)` | `256` | `+0.000156` | `0.3279` | `-0.0345 / +0.0366` |
| `spectral_blocks.0.complex_weight` | `(256, 8, 5, 2)` | `20,480` | `+0.000106` | `2.8722` | `-0.0834 / +0.0737` |
| `spectral_blocks.2.complex_weight` | `(256, 8, 5, 2)` | `20,480` | `+0.000123` | `2.8554` | `-0.0755 / +0.0807` |
| `spectral_blocks.4.complex_weight` | `(256, 8, 5, 2)` | `20,480` | `+0.000123` | `2.8585` | `-0.0959 / +0.0912` |
| `spectral_head.2.weight` | `(128, 256)` | `32,768` | `+0.000293` | `6.5506` | `-0.0669 / +0.0666` |
| `spectral_head.2.bias` | `(128,)` | `128` | `-0.002026` | `0.4096` | `-0.0615 / +0.0618` |
| `spectral_head.5.weight` | `(10, 128)` | `1,280` | `+0.001577` | `1.8793` | `-0.0918 / +0.0908` |
| `spectral_head.5.bias` | `(10,)` | `10` | `-0.030413` | `0.2041` | `-0.0824 / +0.0824` |
| `spatial_head.3.weight` | `(10, 768)` | `7,680` | `+0.000013` | `1.8447` | `-0.0408 / +0.0414` |
| `spatial_head.3.bias` | `(10,)` | `10` | `+0.004873` | `0.0484` | `-0.0178 / +0.0290` |
| `gate_logit` | `()` | `1` | `-0.008424` | `0.0084` | `-0.0084` |

**What these statistics confirm:**
- All three `GlobalFilterBlock` complex filters developed balanced, well-regularized spectral weights ($L_2 \approx 2.86$–$2.87$, symmetrically distributed within $\pm 0.096$) with zero dead or exploding blocks.
- The final EMA fusion gate sits at `0.4979`, confirming that neither branch collapsed—the model genuinely fused spatial ConvNeXt logits and 2D FFT spectral logits on near-equal footing.

---

## 4. Complete Hyperparameter Reference

Exact values configured in [`src/spectral_helix.py`](../src/spectral_helix.py):

| Category | Parameter | Value | Source Location |
| :--- | :--- | :--- | :--- |
| **Backbone** | Pretrained architecture | `convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT).features` | [`L250-L251`](../src/spectral_helix.py#L250-L251) |
| **Spectral Branch** | Projection + FFT blocks | `Conv2d(768→256, k=1)` + `3 × GlobalFilterBlock(256, 8, 8)` + `2 × GELU` | [`L258-L266`](../src/spectral_helix.py#L258-L266) |
| **Spectral Regularization** | `spectral_dropout` | `0.1` (`nn.Dropout2d(0.1)` per `GlobalFilterBlock`) | [`L30`](../src/spectral_helix.py#L30), [`L234`](../src/spectral_helix.py#L234) |
| **Head Regularization** | Classifier dropout | `0.3` (both `spatial_head` and `spectral_head`) | [`L269`](../src/spectral_helix.py#L269), [`L275`](../src/spectral_helix.py#L275) |
| **Input Resolution** | `img_size` → `crop_size` | `288 × 288` → `256 × 256` (train); `256 × 256` (test) | [`L22-L23`](../src/spectral_helix.py#L22-L23) |
| **Batch Size** | `batch_size` | `32` (`219` train batches / `94` test batches) | [`L24`](../src/spectral_helix.py#L24) |
| **Training Horizon** | `epochs` | `25` (`5,475` total optimizer & EMA updates) | [`L25`](../src/spectral_helix.py#L25) |
| **Optimizer** | `AdamW` | `weight_decay = 1e-4` | [`L28`](../src/spectral_helix.py#L28), [`L310-L317`](../src/spectral_helix.py#L310-L317) |
| **Differential LRs** | `lr_backbone` / `lr_spectral` | `5e-5` (backbone) / `5e-4` (projection, FFT blocks, heads, gate) | [`L26-L27`](../src/spectral_helix.py#L26-L27) |
| **LR Scheduler** | `CosineAnnealingLR` | `T_max = 25`, `eta_min = 0` (stepped per epoch) | [`L319`](../src/spectral_helix.py#L319) |
| **Loss Function** | `CrossEntropyLoss` | `label_smoothing = 0.05` | [`L308`](../src/spectral_helix.py#L308) |
| **EMA** | `ema_decay` | `0.999` (updated after every batch; best EMA saved) | [`L29`](../src/spectral_helix.py#L29), [`L336`](../src/spectral_helix.py#L336) |
| **JPEG Augmentation** | `RandomJPEG_Compression` | `p = 0.5`, `quality_range = (60, 95)` (sampled `Q ∈ {60..94}`) | [`L113-L126`](../src/spectral_helix.py#L113-L126), [`L135`](../src/spectral_helix.py#L135) |
| **Test-Time Augmentation** | Flip TTA | 2-view softmax average: original + horizontal flip (`dims=[3]`) | [`L388-L394`](../src/spectral_helix.py#L388-L394) |

---

## 5. Reproducible CLI Recipes

### 5.1 Environment & Dataset Setup

```bash
git clone https://github.com/GayenManish07/spectral-helix.git
cd spectral-helix
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Download and unpack the competition dataset from the **[DLMMDD Competition Data Page](https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge/data)** ([Competition Overview](https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge)) using the Kaggle CLI (requires Kaggle API credentials and competition rule acceptance):

```bash
kaggle competitions download -c dlmmdd-workshop-synthetic-source-attribution-challenge
unzip dlmmdd-workshop-synthetic-source-attribution-challenge.zip -d Data/
```

Expected layout and split instructions are tracked in [`Data/README.md`](../Data/README.md), [`Data/Data/Training/README.md`](../Data/Data/Training/README.md), and [`Data/Data/Test/README.md`](../Data/Data/Test/README.md). No `.pth` checkpoints are committed to Git—run `--mode train` or `--mode all` below to train and save `spectral_helix_convnext_best.pth` locally.

### 5.2 Inspect CLI Flags (Fast Help — No PyTorch Import Required)

```bash
python src/spectral_helix.py --help
```

### 5.3 Full Pipeline: Train + TTA Inference (`--mode all`)

```bash
python src/spectral_helix.py \
  --mode all \
  --data-dir Data/Data \
  --save-path spectral_helix_convnext_best.pth \
  --submission-csv Data/Data/submission.csv
```

### 5.4 Train Only (`--mode train`)

Trains for 25 epochs on `Data/Data/training.csv` and writes the best EMA checkpoint to `spectral_helix_convnext_best.pth`:

```bash
python src/spectral_helix.py \
  --mode train \
  --data-dir Data/Data \
  --save-path spectral_helix_convnext_best.pth
```

### 5.5 Inference Only with Horizontal-Flip TTA (`--mode infer`)

Loads an existing EMA checkpoint and generates `Data/Data/submission.csv` across all 3,000 test images:

```bash
python src/spectral_helix.py \
  --mode infer \
  --data-dir Data/Data \
  --save-path spectral_helix_convnext_best.pth \
  --submission-csv Data/Data/submission.csv
```

### 5.6 Using `DLMMDD_DATA_DIR` & Custom CSV Paths

```bash
# Linux / macOS
export DLMMDD_DATA_DIR=/path/to/Data/Data
python src/spectral_helix.py --mode all

# Windows (PowerShell)
$env:DLMMDD_DATA_DIR = "Data\Data"
python src/spectral_helix.py --mode all
```

Explicit per-file overrides (useful if metadata CSVs or outputs live outside `<data-dir>`):

```bash
python src/spectral_helix.py \
  --mode all \
  --data-dir Data/Data \
  --train-csv Data/Data/training.csv \
  --test-csv Data/Data/test.csv \
  --submission-csv outputs/submission.csv \
  --save-path checkpoints/spectral_helix_convnext_best.pth
```

---

## 6. Operational & Verification Notes

- **Hardware**: The saved checkpoint was trained on `cuda:0`. A modern CUDA GPU (e.g., 8 GB+ VRAM) is strongly recommended for 25 epochs of FP32 `256 × 256` ConvNeXt-Tiny training (`batch_size=32`); CPU execution is supported automatically (`CONFIG["device"]`) for debugging or small inference checks.
- **No external training logs committed**: Per-epoch training curves (loss / EMA train accuracy / gate trajectory across epochs 1–25) were printed to stdout during the Kaggle run and not saved to disk, so this document reports only verified facts from the source code, dataset CSVs, checkpoint file, and Kaggle Private Leaderboard screenshot.
- **Submission validation**: After `--mode infer` completes, confirm `3,000` prediction rows, exact `ID,TARGET` header, zero nulls, and integer predictions in `0 .. 9` matching `Data/Data/test.csv` row order.
- **Potential future ablations** *(not yet run, listed purely for follow-up research)*:
  - Stratified 5-fold cross-validation (`1,400` val images/fold) with clean + perturbed validation suites to measure generalization directly instead of augmented training accuracy.
  - Controlled ablation comparing spatial-only ConvNeXt-Tiny (`g = 0`), spectral-only (`g = 1`), and learned gated fusion (`g = σ(gate_logit)`), plus multi-scale or 4-view TTA and AMP (`bf16`/`fp16`) training.

---

## 7. Related Documentation

- **[Architecture](architecture.md)** — Spectral-HELIX dual-branch design, tensor shapes, and parameter budget.
- **[Methodology](methodology.md)** — Mathematical formulations for 2D FFT filtering, gated fusion, EMA, and TTA.
- **[Data Pipeline](data-pipeline.md)** — Verified 10-class statistics and train-vs-test resolution shift diagnostics.
- **[Code Walkthrough](code-walkthrough.md)** — Line-by-line recall guide of [`src/spectral_helix.py`](../src/spectral_helix.py).
