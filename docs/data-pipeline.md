# Data Pipeline & Dataset Analysis

This document provides a complete empirical audit of the **DLMMDD Workshop (ICANN)** dataset on disk alongside a detailed technical guide to how [`src/spectral_helix.py`](../src/spectral_helix.py) ingests metadata CSVs, resolves file paths, handles corrupt images, transforms tensors, and writes Kaggle submission files.

> **Navigation:** [README](../README.md) · [Architecture](architecture.md) · [Methodology](methodology.md) · **Data Pipeline** · [Code Walkthrough](code-walkthrough.md) · [Experiments & Results](experiments-and-results.md)

---

## 1. Dataset Composition Overview

> **Downloading the Dataset:** Raw PNG images and dataset CSVs are ignored by [`.gitignore`](../.gitignore). Obtain the official files from the **[DLMMDD Competition Data Page](https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge/data)** ([Competition Overview](https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge)) via `kaggle competitions download -c dlmmdd-workshop-synthetic-source-attribution-challenge` and unpack into `Data/`. Full layout and split notes live in [`Data/README.md`](../Data/README.md), [`Data/Data/Training/README.md`](../Data/Data/Training/README.md), and [`Data/Data/Test/README.md`](../Data/Data/Test/README.md). Because `SIADataset` resolves image paths exclusively from CSV rows rather than listing folders, those placeholder `README.md` files inside `Data/` are 100% loader-safe. No `.pth` checkpoints are committed—reproduce `spectral_helix_convnext_best.pth` locally via [`src/spectral_helix.py`](../src/spectral_helix.py).

All statistics below were verified directly against the local competition dataset (`Data/Data/training.csv`, `Data/Data/test.csv`, `Data/Data/sources.txt`, `sample_submission.csv`, and all 10,000 PNG image headers in `Data/Data/Training/` and `Data/Data/Test/`):

| Metric | Training Split | Test Split | Combined Corpus |
| :--- | :---: | :---: | :---: |
| **Image Count** | `7,000` (`70.0%`) | `3,000` (`30.0%`) | `10,000` (`100.0%`) |
| **Metadata CSV** | `Data/Data/training.csv` (`215,435 B`) | `Data/Data/test.csv` (`74,365 B`) | — |
| **CSV Schema** | `ID,path,y` | `ID,path` | — |
| **Null / Missing Cells** | `0` | `0` | `0` |
| **ID Range & Ordering** | `0 .. 9999` (strictly increasing) | `6 .. 9998` (strictly increasing) | Exact disjoint partition of `0 .. 9999` |
| **Train / Test ID Overlap** | — | — | `0` |
| **Image Format & Mode** | `100%` 8-bit RGB PNG (`7,000 / 7,000`) | `100%` 8-bit RGB PNG (`3,000 / 3,000`) | `10,000` valid RGB PNGs (`0` corrupt) |
| **Missing / Extra Files on Disk** | `0` missing / `0` extra | `0` missing / `0` extra | `100%` CSV-to-disk parity |
| **Unique Image Resolutions** | **`2`** (`1024×1024` & `512×512`) | **`1,163`** (`208×178` to `2046×2046`) | Severe test-time resolution shift |
| **Square vs Non-Square** | `7,000` square (`100.0%`) / `0` non-square | `2,366` square (`78.87%`) / `634` non-square (`21.13%`) | — |
| **File Size (Min / Med / Mean / Max)** | `200.8` / `1,264.1` / `1,139.0` / `2,212.5 KB` | `37.0` / `794.7` / `873.0` / `5,466.7 KB` | — |

---

## 2. Ten Synthetic Generator Classes (`Data/Data/sources.txt`)

The training set is **perfectly balanced**: every one of the 10 text-to-image generators has exactly **700 training images** (`10.00%` per class). Furthermore, every training image from a given generator shares a single uniform native resolution:

| Class ID (`y`) | Synthetic Generator (`sources.txt`) | Train Count | Train Share | Verified Native Train Resolution |
| :---: | :--- | :---: | :---: | :---: |
| `0` | **AuraFlow** | `700` | `10.0%` | `1024 × 1024` (`100%`) |
| `1` | **Freepik** | `700` | `10.0%` | `1024 × 1024` (`100%`) |
| `2` | **Lumina** | `700` | `10.0%` | `1024 × 1024` (`100%`) |
| `3` | **Photon** | `700` | `10.0%` | `512 × 512` (`100%`) |
| `4` | **Pixart(sigma)** | `700` | `10.0%` | `1024 × 1024` (`100%`) |
| `5` | **Playground v2.5** | `700` | `10.0%` | `1024 × 1024` (`100%`) |
| `6` | **StableDiffusion3** | `700` | `10.0%` | `1024 × 1024` (`100%`) |
| `7` | **StableDiffusion3.5** | `700` | `10.0%` | `1024 × 1024` (`100%`) |
| `8` | **StableDiffusionXL-Turbo** | `700` | `10.0%` | `512 × 512` (`100%`) |
| `9` | **Tencent Hunyuan** | `700` | `10.0%` | `1024 × 1024` (`100%`) |
| **Total** | **10 Closed-Set Generators** | **`7,000`** | **`100.0%`** | **`5,600` (`1024²`) + `1,400` (`512²`)** |

---

## 3. Empirical Train-vs-Test Perturbation Shift

Inspecting PNG headers (`IHDR` chunks) across all 10,000 files exposes the core forensic challenge of the DLMMDD benchmark:

- **Training images are pristine native outputs**: Exactly `5,600` images (`80%`) are `1024 × 1024` (8 generators) and `1,400` (`20%`) are `512 × 512` (`Photon` and `StableDiffusionXL-Turbo`).
- **Test images are heavily perturbed**: Across `3,000` test PNGs there are **`1,163` distinct `(W, H)` dimensions**, with widths spanning `208 .. 2046 px` and heights spanning `178 .. 2046 px`:

| Test Image Resolution Bucket | Count | Share of Test Set | Interpretation |
| :--- | ---: | :---: | :--- |
| Exact `1024 × 1024` | `1,058` | `35.27%` | Uncropped / native scale (may still carry blur/JPEG/color perturbations) |
| Exact `512 × 512` | `239` | `7.97%` | Native `512²` generators (or `2×` downscaled `1024²` images) |
| Smaller than `512` (`max(W, H) < 512`) | `303` | `10.10%` | Aggressive downscaling or tight crops (down to `208 × 178`, `37.0 KB`) |
| Between `512` and `1024` (`512 <= max(W, H) < 1024`, excl. `512²`) | `1,074` | `35.80%` | Moderate cropping or rescaling (e.g., `1023×1023`, `968×968`, `510×510`) |
| `max(W, H) >= 1024` (excl. exact `1024²`) | `326` | `10.87%` | Upscaled images (up to `2046 × 2046`, `5.34 MB`) or `1024`-edge non-square crops |
| **Total Test Images** | **`3,000`** | **`100.00%`** | **`1,703` (`56.77%`) have altered dimensions; `634` (`21.13%`) are non-square** |

### Why This Finding Directly Explains the Pipeline Design

1. **No raw-resolution shortcuts**: A model trained with aspect-preserving metadata or raw resolution features would wrongly assume `512×512 ⇒ {Photon, SDXL-Turbo}` and fail on rescaled test images. Resizing all images uniformly to a canonical input grid (`288→256` train / `256` test) removes trivial size leakage.
2. **Why `RandomResizedCrop(scale=(0.8, 1.0))` + `RandomJPEG_Compression` + `GaussianBlur` are indispensable**: Because training images are clean native PNGs while over half the test set has undergone cropping, rescaling, and post-processing, heavy training-time augmentation is the sole bridge across the clean-to-perturbed domain gap.

---

## 4. End-to-End Data Ingestion Flow

```mermaid
flowchart TD
    CSV_TR["Data/Data/training.csv (ID,path,y - 7,000 rows)"] --> DS_TR["SIADataset(is_test=False)"]
    CSV_TE["Data/Data/test.csv (ID,path - 3,000 rows)"] --> DS_TE["SIADataset(is_test=True)"]

    subgraph RESOLVE["Per-Sample Resolution in SIADataset.__getitem__"]
        BASE["Extract basename(csv_path), e.g. '0.png'"]
        TRY1["Candidate 1: base_dir / (Training or Test) / filename"]
        TRY2["Candidate 2: base_dir / csv_path (fallback)"]
        OPEN["PIL Image.open(img_path).convert('RGB')"]
        FALL["Exception Fallback: Black RGB Image (288x288)"]
        BASE --> TRY1
        TRY1 -->|"exists"| OPEN
        TRY1 -->|"missing"| TRY2 --> OPEN
        OPEN -->|"corrupt/IO error"| FALL
    end

    DS_TR --> BASE
    DS_TE --> BASE

    OPEN --> TR_TF["train_transforms: Resize 288 -> RRC 256 -> Rot 15 -> HFlip -> JPEG Q 60..94 -> ToFloat -> Choice(Jitter/Blur/Gray) -> Norm"]
    OPEN --> TE_TF["test_transforms: Resize 256 -> ToFloat -> Norm"]

    TR_TF --> DL_TR["DataLoader(batch_size=32, shuffle=True, num_workers=4, pin_memory=True) -> 219 batches"]
    TE_TF --> DL_TE["DataLoader(batch_size=32, shuffle=False, num_workers=4) -> 94 batches"]
    DL_TE --> SUB["Data/Data/submission.csv (ID,TARGET - 3,000 rows)"]
```

---

## 5. `SIADataset` Schema Matching, Path Resolution & Fallback

Implemented in [`SIADataset`](../src/spectral_helix.py#L156-L207):

### 5.1 Dynamic Column Alias Matching

Rather than hardcoding column names, `SIADataset.__init__` resolves columns defensively across common Kaggle naming conventions:

| Logical Field | Alias Search Order | Fallback Rule | Resolved Column on DLMMDD CSVs |
| :--- | :--- | :--- | :--- |
| **`id_col`** | `['ID', 'id', 'image_id']` | `df.columns[0]` | `'ID'` (matched alias #1) |
| **`path_col`** | `['path', 'image_path', 'file_path', 'filename']` | `df.columns[1]` (or `df.columns[-1]` if 1-col) | `'path'` (matched alias #1) |
| **`target_col`** *(train only)* | `['TARGET', 'target', 'label', 'class', 'source', 'generator']` | First column not in `[id_col, path_col]` (else `'TARGET'`) | **`'y'`** (resolved via `leftover_cols[0]` fallback!) |

Notice how `training.csv` uses `'y'` for labels—which is absent from `target_aliases`—so the `leftover_cols` fallback is actively exercised during every training run.

### 5.2 Two-Tier Path Resolution

Every `path` cell in `training.csv` and `test.csv` carries a leading `Data/` prefix:
- Training example: `Data/Training/0.png`
- Test example: `Data/Test/6.png`

Meanwhile, `CONFIG["base_dir"]` defaults to `Data/Data` (because the Kaggle zip unpacks into nested `Data/Data/Training/` and `Data/Data/Test/`). Naively concatenating `base_dir + csv_path` would yield the nonexistent path `Data/Data/Data/Training/0.png`.

To solve this cleanly across both nested and flat directory extractions, `__getitem__` extracts `filename = os.path.basename(csv_path)` and evaluates two candidates in order:
1. **Primary**: `os.path.join(CONFIG["base_dir"], "Training" | "Test", filename)` → e.g. `Data/Data/Training/0.png` (hits on the default nested layout).
2. **Fallback**: `os.path.join(CONFIG["base_dir"], csv_path)` → e.g. `<base_dir>/Data/Training/0.png` (hits if `--data-dir` points to the parent directory containing `Data/Training/`).

If neither exists, `paths_to_try[0]` is passed to `Image.open`, which triggers the safe fallback below.

### 5.3 Corrupt-Image & Missing-File Fallback

If `Image.open(img_path).convert('RGB')` raises any exception (truncated file, permissions error, or missing image), `SIADataset.__getitem__` logs a warning to stdout and substitutes an all-black RGB image of size `(288, 288)` (`Image.new('RGB', (CONFIG["img_size"], CONFIG["img_size"]))`) before passing it through `self.transform`. This guarantees that a single corrupted image cannot crash a multi-worker DataLoader epoch. (On the local verified dataset, `0 / 10,000` images trigger this fallback.)

### 5.4 Return Signatures & DataLoader Shapes

| Mode | Dataset Return Tuple | Batch Tensor Shape | Batches per Epoch | `shuffle` | `pin_memory` | `num_workers` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Train** (`is_test=False`) | `(FloatTensor [3,256,256], int label)` | `images: [B,3,256,256]`, `targets: [B]` (`int64`) | `219` (`218×32 + 24`) | `True` | `True` | `4` |
| **Test** (`is_test=True`) | `(FloatTensor [3,256,256], str img_id)` | `images: [B,3,256,256]`, `img_ids: tuple[str]` | `94` (`93×32 + 24`) | `False` | `False` (default) | `4` |

---

## 6. CSV Schemas & Submission Format

### `Data/Data/training.csv` (7,000 rows)

```csv
ID,path,y
0,Data/Training/0.png,0
1,Data/Training/1.png,8
2,Data/Training/2.png,5
3,Data/Training/3.png,0
4,Data/Training/4.png,9
```

### `Data/Data/test.csv` (3,000 rows)

```csv
ID,path
6,Data/Test/6.png
12,Data/Test/12.png
16,Data/Test/16.png
17,Data/Test/17.png
18,Data/Test/18.png
```

### `sample_submission.csv` & Generated `submission.csv` (3,000 rows)

Both the root `sample_submission.csv` and `Data/Data/sample_submission.csv` are byte-for-byte identical (`23,689` bytes), containing `3,000` rows in the **exact row order** of `test.csv` (`ID` `6 .. 9998`) with placeholder integer predictions in `0 .. 9`:

```csv
ID,TARGET
6,8
12,8
16,3
17,3
18,1
```

[`generate_submission()`](../src/spectral_helix.py#L369-L410) preserves the exact `test.csv` ordering (`shuffle=False`), casts predicted class indices via `pred.item()` (`0`–`9`), explicitly enforces column order `submission_df[["ID", "TARGET"]]`, creates parent directories if needed, and writes without row indices (`index=False`) to `CONFIG["submission_csv"]` (default `Data/Data/submission.csv`).

### Tracked Best Submission: [`submission_pseudo.csv`](../submission_pseudo.csv) (3,000 rows)

Unlike raw dataset CSVs and `sample_submission.csv` (which remain ignored via [`.gitignore`](../.gitignore)), the repository tracks the best Kaggle submission at root as [`submission_pseudo.csv`](../submission_pseudo.csv):

- **File Size & Schema:** `20,688` bytes, `3,001` lines (`1` header `ID,TARGET` + `3,000` prediction rows), `0` null/missing values.
- **ID Alignment:** `100%` exact sequence parity with `Data/Data/test.csv` (`ID` `6 .. 9998`).
- **Head (first 5 rows) & Tail (last 5 rows):**

```csv
ID,TARGET
6,6
12,1
16,7
17,1
18,6
...
9989,0
9993,0
9994,7
9995,5
9998,1
```

- **Verified Predicted Class Distribution (`0`–`9`, mapped via `Data/Data/sources.txt`):**

| Class ID | Synthetic Generator | Predicted Count | Share of Test Set |
| :---: | :--- | :---: | :---: |
| `0` | **AuraFlow** | `304` | `10.13%` |
| `1` | **Freepik** | `300` | `10.00%` |
| `2` | **Lumina** | `299` | `9.97%` |
| `3` | **Photon** | `304` | `10.13%` |
| `4` | **Pixart(sigma)** | `305` | `10.17%` |
| `5` | **Playground v2.5** | `298` | `9.93%` |
| `6` | **StableDiffusion3** | `322` | `10.73%` |
| `7` | **StableDiffusion3.5** | `276` | `9.20%` |
| `8` | **StableDiffusionXL-Turbo** | `300` | `10.00%` |
| `9` | **Tencent Hunyuan** | `292` | `9.73%` |
| **Total** | **10 Closed-Set Generators** | **`3,000`** | **`100.00%`** |

Predictions are tightly balanced around the expected `300 / class` prior (range `276–322`, population std `10.89`).

### Submission Sanity Checklist

Before uploading `submission.csv` to Kaggle, confirm:
- Exactly **3,001 lines** (1 header `ID,TARGET` + 3,000 prediction rows).
- Zero `NaN` or empty values.
- `ID` column matches `test.csv` / `sample_submission.csv` in exact sequence (`6` through `9998`).
- `TARGET` values are integers in `{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}` with reasonable representation across all 10 classes (expect roughly ~300 per class on a balanced split).

---

## 7. Related Documentation

- **[Architecture](architecture.md)** — How `[B, 3, 256, 256]` tensors flow through ConvNeXt-Tiny and the 2D FFT spectral branch.
- **[Methodology](methodology.md)** — Mathematical details of `RandomJPEG_Compression`, `v2` augmentations, and 2-view horizontal-flip TTA.
- **[Code Walkthrough](code-walkthrough.md)** — Exact line references for `SIADataset`, transforms, and CLI path overrides.
- **[Experiments & Results](experiments-and-results.md)** — Verified Kaggle Private LB results and end-to-end CLI recipes.
