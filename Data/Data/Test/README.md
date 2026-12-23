# Test Images Directory (`Data/Data/Test/`)

This placeholder directory holds the **3,000 unlabeled test PNG images** for the **[DLMMDD Workshop: Synthetic Image Attribution (ICANN)](https://www.kaggle.com/competitions/dlmmdd-workshop-synthetic-source-attribution-challenge)** Kaggle competition.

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
| **Directory Path** | `Data/Data/Test/` |
| **Image Count** | `3,000` 8-bit RGB PNG files (e.g. `6.png`, `12.png`, ..., `9998.png`, matching `Data/Data/test.csv`) |
| **Perturbation Profile** | `1,163` unique resolutions (`208 × 178` to `2046 × 2046`), `56.77%` rescaled/cropped and `21.13%` non-square, plus compression/blur degradations |
| **Companion Metadata** | `Data/Data/test.csv` (`ID,path`), `Data/Data/sample_submission.csv` (`ID,TARGET`) |
| **Tracked Best Submission** | [`submission_pseudo.csv`](../../../submission_pseudo.csv) at repo root (`3,000` test predictions, `ID,TARGET`) |

> **Safe Placeholder:** `SIADataset` in [`src/spectral_helix.py`](../../../src/spectral_helix.py) loads test images by reading filenames from `Data/Data/test.csv` rather than scanning `Data/Data/Test/`, so leaving this `README.md` file in place is 100% safe during inference.

---

**Navigation:** [Data Directory Guide](../../README.md) · [Training Split Placeholder](../Training/README.md) · [Data Pipeline Audit](../../../docs/data-pipeline.md) · [Project README](../../../README.md)
