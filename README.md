# Spectral-HELIX — Synthetic Image Attribution (DLMMDD Workshop)

[![Competition](https://img.shields.io/badge/Kaggle-DLMMDD%20Workshop%20%28ICANN%29-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge)
[![Private LB](https://img.shields.io/badge/Private%20LB-%2317%20%7C%200.980666%20Acc-brightgreen)](assets/leaderboard.png)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Backbone](https://img.shields.io/badge/Architecture-Spectral--HELIX%20%28ConvNeXt--Tiny%20%2B%202D%20FFT%29-4B8BBE)](src/spectral_helix.py)

Dual-domain (**spatial + 2D frequency**) deep learning solution for the **[DLMMDD Workshop: Synthetic Image Attribution (ICANN)](https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge)** Kaggle competition, developed by **Manish Gayen**.

Given a synthetically generated image—potentially degraded by cropping, resizing, blurring, or JPEG re-compression—the task is 10-way closed-set **synthetic source attribution**: identifying which text-to-image generative model produced it, evaluated by **Categorization Accuracy**.

---

## Competition & Leaderboard

| Field | Details |
| :--- | :--- |
| **Competition** | [DLMMDD Workshop: Synthetic Image Attribution (ICANN)](https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge) |
| **Participant / Team** | Manish Gayen |
| **Task** | 10-class Synthetic Image Source Attribution |
| **Evaluation Metric** | Categorization Accuracy |
| **Final (Private) Rank** | **#17** (moved `▼ 6` from Public LB) |
| **Private LB Score** | **`0.980666`** (98.07% Categorization Accuracy) |
| **Entries** | `4` |
| **Tracked Best Submission** | [`submission_pseudo.csv`](submission_pseudo.csv) (`3,000` predictions, `ID,TARGET`, balanced across classes `0`–`9`) |

![Kaggle Private Leaderboard — Manish Gayen (#17, 0.980666)](assets/leaderboard.png)

---

## Architecture: Spectral-HELIX

Generative models leave both **spatial texture cues** and subtle **frequency-domain fingerprints** (upsampling grids, spectral roll-off, and denoiser artifacts). **Spectral-HELIX** combines a pretrained **ConvNeXt-Tiny** visual backbone with a dedicated **2D FFT Global Filter** spectral branch, fused through a learnable sigmoid gate:

```mermaid
flowchart TD
    IN["Input RGB Image (256x256)"] --> BB["ConvNeXt-Tiny Backbone (ImageNet Pretrained)"]
    BB --> FEAT["Shared Feature Map (768 x 8 x 8)"]

    FEAT --> SPAT_POOL["Spatial Head: AdaptiveAvgPool2d -> Flatten -> Dropout 0.3 -> Linear 768 to 10"]
    SPAT_POOL --> SPAT_LOG["Spatial Logits (10)"]

    FEAT --> PROJ["1x1 Conv Projection (768 to 256 ch)"]
    PROJ --> GFB1["GlobalFilterBlock 1: rfft2 -> Complex Weight -> irfft2 + Residual Dropout2d 0.1"]
    GFB1 --> ACT1["GELU"]
    ACT1 --> GFB2["GlobalFilterBlock 2: 2D FFT Spectral Filter + Residual"]
    GFB2 --> ACT2["GELU"]
    ACT2 --> GFB3["GlobalFilterBlock 3: 2D FFT Spectral Filter + Residual"]
    GFB3 --> SPEC_HEAD["Spectral Head: AdaptiveAvgPool2d -> Flatten -> Linear 256 to 128 -> GELU -> Dropout 0.3 -> Linear 128 to 10"]
    SPEC_HEAD --> SPEC_LOG["Spectral Logits (10)"]

    GATE["Learnable Gate: g = sigmoid(gate_logit)"] --> FUSE["Fused Logits: g * Spectral + (1 - g) * Spatial"]
    SPEC_LOG --> FUSE
    SPAT_LOG --> FUSE

    FUSE --> EMA["EMA Shadow Weights (decay = 0.999)"]
    EMA --> TTA["Inference TTA: Average Softmax of Original + Horizontal Flip"]
    TTA --> PRED["Predicted Generator Class (0..9)"]
```

### Key Design Components

- **ConvNeXt-Tiny Backbone**: Uses `torchvision.models.convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT).features`, producing `768 × 8 × 8` representations from `256 × 256` crops (larger than the standard `224 × 224` crop to preserve finer high-frequency information).
- **2D FFT Spectral Branch (`GlobalFilterBlock` × 3)**: Projects features from `768 → 256` channels via a `1×1` convolution, then applies three residual frequency-domain blocks interleaved with `GELU`. Each block transforms spatial maps into the frequency domain using orthonormal 2D real FFT (`torch.fft.rfft2`), multiplies element-wise by a learnable complex filter tensor `(256, 8, 5, 2)`, transforms back via `torch.fft.irfft2`, and applies `Dropout2d(0.1)` on the residual branch.
- **Learnable Sigmoid Fusion Gate**: Combines `spectral_logits` and `spatial_logits` dynamically via `g = sigmoid(gate_logit)` (initialized at `0.0`, i.e. `g = 0.5`), allowing the network to balance frequency and spatial cues during training.
- **Exponential Moving Average (EMA)**: Tracks an EMA shadow copy of the model (`decay = 0.999`) updated after every optimizer step; the best-performing EMA checkpoint is saved for inference.
- **Compression- & Perturbation-Aware Augmentation**: Incorporates custom `RandomJPEG_Compression` (`Q = 60–95`, `p = 0.5`) alongside `Resize(288×288)`, `RandomResizedCrop(256×256, scale=(0.8, 1.0))`, `RandomRotation(±15°)`, `RandomHorizontalFlip(p = 0.5)`, and stochastic `ColorJitter` / `GaussianBlur` / `RandomGrayscale` to harden the classifier against post-processing perturbations.
- **Horizontal-Flip TTA**: At inference time, averages softmax probability distributions of each test image and its horizontally flipped view before taking `argmax`.

---

## Dataset & Generator Classes

The competition dataset ([Kaggle Data Page](https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge/data)) consists of **10,000 PNG images** across 10 synthetic image generators. Placeholder guides for the expected directory layout are tracked in [`Data/README.md`](Data/README.md), [`Data/Data/Training/README.md`](Data/Data/Training/README.md), and [`Data/Data/Test/README.md`](Data/Data/Test/README.md):

| Split | Images | Metadata / Output File | Schema | Notes |
| :--- | :---: | :--- | :--- | :--- |
| **Training** | 7,000 | `Data/Data/training.csv` ([split guide](Data/Data/Training/README.md)) | `ID,path,y` | Perfectly balanced: **700 images per class** across all 10 generators |
| **Test** | 3,000 | `Data/Data/test.csv` ([split guide](Data/Data/Test/README.md)) | `ID,path` | Unlabeled test set with varied post-processing / crop dimensions |
| **Submission Template** | 3,000 | `Data/Data/sample_submission.csv` *(ignored)* | `ID,TARGET` | Kaggle format template (`ID` `6`–`9998`) |
| **Tracked Best Submission** | 3,000 | [`submission_pseudo.csv`](submission_pseudo.csv) *(tracked, `20,688 B`)* | `ID,TARGET` | Best competition submission; `0` nulls, exact `test.csv` ID parity |

### 10 Synthetic Source Classes (`Data/Data/sources.txt`) & Best Submission Distribution

| Class ID | Synthetic Generator | Train Images | `submission_pseudo.csv` Predictions | Test Pred Share |
| :---: | :--- | :---: | :---: | :---: |
| `0` | AuraFlow | `700` | `304` | `10.13%` |
| `1` | Freepik | `700` | `300` | `10.00%` |
| `2` | Lumina | `700` | `299` | `9.97%` |
| `3` | Photon | `700` | `304` | `10.13%` |
| `4` | Pixart(sigma) | `700` | `305` | `10.17%` |
| `5` | Playground v2.5 | `700` | `298` | `9.93%` |
| `6` | StableDiffusion3 | `700` | `322` | `10.73%` |
| `7` | StableDiffusion3.5 | `700` | `276` | `9.20%` |
| `8` | StableDiffusionXL-Turbo | `700` | `300` | `10.00%` |
| `9` | Tencent Hunyuan | `700` | `292` | `9.73%` |
| **Total** | **10 Generators** | **`7,000`** | **`3,000`** | **`100.00%`** |

---

## Training Hyperparameters

All hyperparameters defined in [`src/spectral_helix.py`](src/spectral_helix.py):

| Parameter | Value | Details |
| :--- | :--- | :--- |
| Input / Crop Resolution | `288 × 288` → `256 × 256` | `RandomResizedCrop(scale=(0.8, 1.0))` during training; `Resize(256×256)` at test time |
| Batch Size | `32` | `DataLoader(..., num_workers=4, pin_memory=True)` |
| Epochs | `25` | `CosineAnnealingLR(T_max=25)` |
| Optimizer | `AdamW` | `weight_decay = 1e-4` |
| Differential Learning Rates | `5e-5` (backbone) / `5e-4` (heads & FFT) | Lower LR protects pretrained ConvNeXt weights while spectral layers adapt faster |
| Loss Function | `CrossEntropyLoss` | `label_smoothing = 0.05` |
| EMA Decay | `0.999` | Shadow model evaluated per epoch and saved on improvement |
| Spectral Block Dropout | `0.1` | `Dropout2d(0.1)` inside each `GlobalFilterBlock` |
| Classifier Head Dropout | `0.3` | Applied in both `spatial_head` and `spectral_head` |
| JPEG Augmentation | `Q = 60–95` (`p = 0.5`) | On-the-fly in-memory PIL JPEG re-encoding (`RandomJPEG_Compression`) |
| Test-Time Augmentation | 2-view Flip TTA | Average softmax of original + horizontally flipped image |

---

## Repository Structure

```text
spectral-helix/
├── docs/
│   ├── architecture.md            # Spectral-HELIX dual-branch design, tensor shapes & parameter budget
│   ├── methodology.md             # 2D FFT math, gated fusion, EMA, label smoothing, augmentations & TTA
│   ├── data-pipeline.md           # 10-class dataset audit, train/test resolution shift & SIADataset flow
│   ├── code-walkthrough.md        # Symbol-by-symbol recall guide of src/spectral_helix.py & quirks
│   └── experiments-and-results.md # Verified Private LB (#17, 0.980666), checkpoint diagnostics & CLI recipes
├── src/
│   └── spectral_helix.py          # Spectral-HELIX model, augmentations, EMA training & TTA inference CLI
├── assets/
│   └── leaderboard.png            # Kaggle Private Leaderboard screenshot (#17, 0.980666)
├── Data/
│   ├── README.md                  # Tracked Kaggle dataset download & layout instructions
│   └── Data/
│       ├── Training/
│       │   └── README.md          # Tracked placeholder for 7,000 training PNGs
│       └── Test/
│           └── README.md          # Tracked placeholder for 3,000 test PNGs
├── submission_pseudo.csv          # Tracked best Kaggle submission (3,000 test predictions, ID,TARGET)
├── requirements.txt               # Python package dependencies
├── .gitignore                     # Ignores raw images, other CSVs & .pth weights; tracks submission_pseudo.csv & Data READMEs
├── LICENSE                        # MIT License (code & documentation)
├── README.md                      # Project documentation
│
│   # Local-only artifacts (excluded from Git via .gitignore)
├── Data/Data/
│   ├── Training/*.png             # 7,000 training PNGs (downloaded from Kaggle)
│   ├── Test/*.png                 # 3,000 test PNGs (downloaded from Kaggle)
│   ├── training.csv               # Columns: ID,path,y
│   ├── test.csv                   # Columns: ID,path
│   ├── sources.txt                # Class index to generator name mapping
│   └── sample_submission.csv      # Columns: ID,TARGET
└── spectral_helix_convnext_best.pth  # Saved best EMA checkpoint (not committed; reproduced via src/spectral_helix.py)
```

> **Note on Weights & Data:** No `.pth` model checkpoints or raw Kaggle images/metadata CSVs are committed to Git. Only the best competition submission ([`submission_pseudo.csv`](submission_pseudo.csv)) and the directory placeholder guides ([`Data/README.md`](Data/README.md), [`Data/Data/Training/README.md`](Data/Data/Training/README.md), [`Data/Data/Test/README.md`](Data/Data/Test/README.md)) are tracked. Reproduce `spectral_helix_convnext_best.pth` locally using [`src/spectral_helix.py`](src/spectral_helix.py).

---

## Setup & Installation

### 1. Clone and Install Dependencies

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

> **GPU Note:** Install a CUDA-enabled build of PyTorch matching your local driver from [pytorch.org](https://pytorch.org/get-started/locally/) for practical training speed. The script automatically selects `cuda` when available and falls back to `cpu`.

### 2. Download the Kaggle Dataset

Download and extract the competition files from the **[DLMMDD Competition Data Page](https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge/data)** ([Competition Overview](https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge)) using the [Kaggle CLI](https://github.com/Kaggle/kaggle-api) (requires accepting the competition rules on Kaggle):

```bash
kaggle competitions download -c dlmmdd-workshop-synthetic-source-attribution-challenge
unzip dlmmdd-workshop-synthetic-source-attribution-challenge.zip -d Data/
```

See [`Data/README.md`](Data/README.md), [`Data/Data/Training/README.md`](Data/Data/Training/README.md), and [`Data/Data/Test/README.md`](Data/Data/Test/README.md) for the exact expected layout (`7,000` training PNGs in `Data/Data/Training/`, `3,000` test PNGs in `Data/Data/Test/`, plus `training.csv`, `test.csv`, `sources.txt`, and `sample_submission.csv`). You can also override the dataset path with `--data-dir` or the `DLMMDD_DATA_DIR` environment variable.

> **Checkpoints:** No `.pth` checkpoints are committed to this repository. Run [`src/spectral_helix.py`](src/spectral_helix.py) (`--mode train` or `--mode all`) to reproduce `spectral_helix_convnext_best.pth` locally.

---

## Usage

Inspect all available CLI flags:

```bash
python src/spectral_helix.py --help
```

### Train + Generate Test Submission (Default)

```bash
python src/spectral_helix.py --mode all --data-dir Data/Data --save-path spectral_helix_convnext_best.pth
```

### Train Only

```bash
python src/spectral_helix.py --mode train --data-dir Data/Data --save-path spectral_helix_convnext_best.pth
```

### Inference Only (TTA Submission Generation)

```bash
python src/spectral_helix.py \
  --mode infer \
  --data-dir Data/Data \
  --save-path spectral_helix_convnext_best.pth \
  --submission-csv Data/Data/submission.csv
```

### Using an Environment Variable for Dataset Location

```bash
# Linux / macOS
export DLMMDD_DATA_DIR=/path/to/Data/Data
python src/spectral_helix.py --mode all

# Windows (PowerShell)
$env:DLMMDD_DATA_DIR = "Data\Data"
python src/spectral_helix.py --mode all
```

### CLI Options Reference

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--data-dir` | `$DLMMDD_DATA_DIR` or `Data/Data` | Base dataset folder containing `Training/`, `Test/`, `training.csv`, and `test.csv` |
| `--train-csv` | `<data-dir>/training.csv` | Path to training metadata CSV |
| `--test-csv` | `<data-dir>/test.csv` | Path to test metadata CSV |
| `--submission-csv` | `<data-dir>/submission.csv` | Output path for generated Kaggle submission CSV |
| `--save-path` | `spectral_helix_convnext_best.pth` | Path to save/load the best EMA model checkpoint |
| `--mode` | `all` | Execution mode: `train`, `infer`, or `all` |

---

## Documentation Index

| Document | What It Covers |
| :--- | :--- |
| [`docs/architecture.md`](docs/architecture.md) | End-to-end Spectral-HELIX dual-branch design (ConvNeXt-Tiny + 3× `GlobalFilterBlock` + sigmoid gate + EMA), exact layer-by-layer tensor shapes (`rfft2`/`irfft2`), parameter budget (`28.12M` params), and repository layout. |
| [`docs/methodology.md`](docs/methodology.md) | Frequency-domain forensic motivation and exact mathematical formulations: orthonormal 2D FFT filtering, gated fusion, label-smoothed CrossEntropy (`0.05`), differential AdamW (`5e-5`/`5e-4`), cosine schedule, EMA (`0.999`), `RandomJPEG_Compression`, and 2-view flip TTA. |
| [`docs/data-pipeline.md`](docs/data-pipeline.md) | Verified dataset audit (`7,000` train / `3,000` test across all 10 `sources.txt` classes), train-vs-test resolution perturbation findings (`2` vs `1,163` sizes), `SIADataset` dynamic alias/path resolution, corrupt-image fallback, and `submission.csv` schema. |
| [`docs/code-walkthrough.md`](docs/code-walkthrough.md) | Symbol-by-symbol recall guide of [`src/spectral_helix.py`](src/spectral_helix.py) (`CONFIG`, CLI & `DLMMDD_DATA_DIR`, transforms, dataset, modules, training loop, TTA inference) plus honest implementation notes and quirks. |
| [`docs/experiments-and-results.md`](docs/experiments-and-results.md) | DLMMDD Workshop (ICANN) overview, verified Private LB results (`#17`, `▼ 6`, `0.980666`, `4` entries), trained checkpoint inspection (`gate = 0.4979`), hyperparameter reference, and copy-pasteable CLI recipes. |

---

## License & Acknowledgments

- **License:** All source code and documentation in this repository are released under the **MIT License** (see [`LICENSE`](LICENSE)), permitting copying, modification, and redistribution with attribution. Competition datasets remain subject to the DLMMDD Workshop / Kaggle competition rules.
- Competition hosted by the **DLMMDD Workshop (ICANN)** on Kaggle: [DLMMDD Workshop: Synthetic Image Attribution](https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge).
- Built with [PyTorch](https://pytorch.org/) and [TorchVision](https://pytorch.org/vision/) (`ConvNeXt-Tiny` pretrained weights).
