# DLMMDD Competition Dataset Directory

This directory holds the raw competition dataset for the **[DLMMDD Workshop: Synthetic Image Attribution (ICANN)](https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge)** Kaggle challenge.

All raw PNG images (`10,000` files) and dataset CSV files are excluded from Git via [`.gitignore`](../.gitignore). Only this directory skeleton and its placeholder `README.md` guides are tracked so you can drop the Kaggle download directly into place.

---

## Download from Kaggle

- **Competition Data Page:** https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge/data
- **Competition Overview:** https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge

### Option 1 — Kaggle CLI (Recommended)

1. Accept the competition rules on the [Kaggle competition page](https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge).
2. Configure your Kaggle API credentials (`~/.kaggle/kaggle.json` on Linux/macOS or `%USERPROFILE%\.kaggle\kaggle.json` on Windows).
3. Download and extract the archive into `Data/` from the repository root:

```bash
kaggle competitions download -c dlmmdd-workshop-synthetic-source-attribution-challenge
unzip dlmmdd-workshop-synthetic-source-attribution-challenge.zip -d Data/
```

On Windows PowerShell:

```powershell
kaggle competitions download -c dlmmdd-workshop-synthetic-source-attribution-challenge
Expand-Archive -Path dlmmdd-workshop-synthetic-source-attribution-challenge.zip -DestinationPath Data/
```

### Option 2 — Manual Browser Download

Download the competition archive directly from the [Competition Data Page](https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge/data) and extract it into `Data/` so the directory matches the layout below.

---

## Expected Directory Layout

After extraction, `Data/` should contain the following structure:

```text
Data/
├── README.md                     # Tracked dataset setup guide (this file)
└── Data/
    ├── Training/                 # 7,000 labeled RGB PNG images (700 per class across 0..9)
    │   └── README.md             # Tracked split placeholder
    ├── Test/                     # 3,000 unlabeled perturbed RGB PNG images
    │   └── README.md             # Tracked split placeholder
    ├── training.csv              # Columns: ID,path,y (7,000 rows)
    ├── test.csv                  # Columns: ID,path (3,000 rows)
    ├── sources.txt               # Class index (0..9) -> synthetic generator mapping
    └── sample_submission.csv     # Columns: ID,TARGET (3,000 rows)
```

> **Loader Safety Note:** `SIADataset` in [`src/spectral_helix.py`](../src/spectral_helix.py) resolves every image filename explicitly from `training.csv` and `test.csv` rather than listing directory contents. Keeping `README.md` placeholder files inside `Data/`, `Data/Data/Training/`, and `Data/Data/Test/` is completely safe and will never interfere with training or inference.

---

## Split Guides & Project Artifacts

| Resource | Description |
| :--- | :--- |
| [`Data/Data/Training/README.md`](Data/Training/README.md) | Training split details (`7,000` PNGs, balanced `700/class`, native `1024²`/`512²` resolutions) |
| [`Data/Data/Test/README.md`](Data/Test/README.md) | Test split details (`3,000` perturbed PNGs, `1,163` unique resolutions, `test.csv` schema) |
| [`submission_pseudo.csv`](../submission_pseudo.csv) | Tracked best competition submission (`3,000` test predictions, `ID,TARGET`) |
| [`docs/data-pipeline.md`](../docs/data-pipeline.md) | Full empirical dataset audit, train-vs-test shift analysis, and `SIADataset` walkthrough |
| [`README.md`](../README.md) | Main repository documentation and CLI usage |

> **Checkpoints Note:** No `.pth` model weights are committed to Git. After placing the dataset here, reproduce `spectral_helix_convnext_best.pth` locally with `python src/spectral_helix.py --mode all --data-dir Data/Data`.
