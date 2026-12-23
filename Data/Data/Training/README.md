# Training Images Directory (`Data/Data/Training/`)

This placeholder directory holds the **7,000 labeled training PNG images** for the **[DLMMDD Workshop: Synthetic Image Attribution (ICANN)](https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge)** Kaggle competition.

Raw PNG images are excluded from Git via [`.gitignore`](../../../.gitignore).

---

## Download Instructions

- **Competition Data Page:** https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge/data
- **Competition Overview:** https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge

Run from the repository root using the [Kaggle CLI](https://github.com/Kaggle/kaggle-api) (after accepting the competition rules on Kaggle):

```bash
kaggle competitions download -c dlmmdd-workshop-synthetic-source-attribution-challenge
unzip dlmmdd-workshop-synthetic-source-attribution-challenge.zip -d Data/
```

---

## Expected Contents

| Property | Expected Value |
| :--- | :--- |
| **Directory Path** | `Data/Data/Training/` |
| **Image Count** | `7,000` 8-bit RGB PNG files (e.g. `0.png`, `1.png`, ..., matching `Data/Data/training.csv`) |
| **Class Distribution** | Perfectly balanced: **`700` images per generator** across all `10` classes (`0`–`9` in `Data/Data/sources.txt`) |
| **Native Resolutions** | `5,600` images at `1024 × 1024` (8 generators) and `1,400` images at `512 × 512` (`Photon`, `StableDiffusionXL-Turbo`) |
| **Companion Metadata** | `Data/Data/training.csv` (`ID,path,y`), `Data/Data/sources.txt` |

> **Safe Placeholder:** `SIADataset` in [`src/spectral_helix.py`](../../../src/spectral_helix.py) loads training images by reading filenames from `Data/Data/training.csv` rather than scanning `Data/Data/Training/`, so leaving this `README.md` file in place is 100% safe during training.

---

**Navigation:** [Data Directory Guide](../../README.md) · [Test Split Placeholder](../Test/README.md) · [Data Pipeline Audit](../../../docs/data-pipeline.md) · [Project README](../../../README.md)
