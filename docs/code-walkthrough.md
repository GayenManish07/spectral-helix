# Code Walkthrough — `src/spectral_helix.py`

This document is a complete symbol-by-symbol engineering recall guide for [`src/spectral_helix.py`](../src/spectral_helix.py) (`434` lines), the single self-contained Python module implementing the entire Spectral-HELIX training and inference pipeline. It covers every configuration key, class, function, execution path, and honest implementation quirk without glossing over subtleties.

> **Navigation:** [README](../README.md) · [Architecture](architecture.md) · [Methodology](methodology.md) · [Data Pipeline](data-pipeline.md) · **Code Walkthrough** · [Experiments & Results](experiments-and-results.md)

---

## 1. Quick Symbol Index

| Section | Symbol | Kind | Lines | Role |
| :---: | :--- | :--- | :---: | :--- |
| 1 | `DEFAULT_DATA_DIR` | Constant | [`L11`](../src/spectral_helix.py#L11) | Default dataset root from `$DLMMDD_DATA_DIR` or `Data/Data`. |
| 1 | `CONFIG` | `dict` (16 keys) | [`L13-L34`](../src/spectral_helix.py#L13-L34) | Global paths, architecture/training hyperparameters, device, checkpoint path. |
| 1 | `build_parser()` | Function | [`L37-L82`](../src/spectral_helix.py#L37-L82) | Constructs `argparse.ArgumentParser` with 6 CLI flags. |
| 1 | `apply_cli_args(args)` | Function | [`L85-L90`](../src/spectral_helix.py#L85-L90) | Mutates `CONFIG` path entries from parsed CLI arguments. |
| 1 | `--help` fast-exit guard | Top-level guard | [`L94-L96`](../src/spectral_helix.py#L94-L96) | Serves `-h`/`--help` before importing `torch`/`torchvision`/`pandas`. |
| 2 | `RandomJPEG_Compression` | Callable class | [`L113-L126`](../src/spectral_helix.py#L113-L126) | On-the-fly in-memory PIL JPEG re-compression (`Q ∈ [60, 95)`). |
| 2 | `train_transforms` | `v2.Compose` | [`L129-L146`](../src/spectral_helix.py#L129-L146) | 9-step augmentation + ImageNet normalization pipeline for training. |
| 2 | `test_transforms` | `v2.Compose` | [`L148-L153`](../src/spectral_helix.py#L148-L153) | Deterministic `256×256` resize + float32 scaling + ImageNet normalization. |
| 2 | `SIADataset` | `Dataset` | [`L156-L207`](../src/spectral_helix.py#L156-L207) | CSV-driven image dataset with alias matching, 2-tier path resolution, and fallback. |
| 3 | `EMA` | Class | [`L213-L226`](../src/spectral_helix.py#L213-L226) | Deep-copied eval shadow model updated with `decay = 0.999` per step. |
| 3 | `GlobalFilterBlock` | `nn.Module` | [`L229-L242`](../src/spectral_helix.py#L229-L242) | Residual 2D orthonormal `rfft2` → complex multiply → `irfft2` + `Dropout2d`. |
| 3 | `SpectralHELIX` | `nn.Module` | [`L245-L293`](../src/spectral_helix.py#L245-L293) | ConvNeXt-Tiny backbone + spatial head + 3-block FFT spectral branch + sigmoid gate. |
| 4 | `train_model()` | Function | [`L299-L363`](../src/spectral_helix.py#L299-L363) | 25-epoch AdamW + CosineAnnealing + EMA training loop and checkpointing. |
| 5 | `generate_submission()` | Function | [`L369-L410`](../src/spectral_helix.py#L369-L410) | Loads best EMA checkpoint, runs 2-view horizontal-flip TTA, writes `submission.csv`. |
| 5 | `main()` | Function | [`L413-L430`](../src/spectral_helix.py#L413-L430) | Parses CLI args and dispatches `--mode` (`train`, `infer`, or `all`). |

---

## 2. Execution Flow Diagram

```mermaid
flowchart TD
    START["python src/spectral_helix.py [args]"] --> HELP{"-h or --help in sys.argv?"}
    HELP -->|"Yes"| FAST["build_parser().parse_args() -> exit(0) (skips torch imports)"]
    HELP -->|"No"| IMP["Import pandas, PIL, torch, torchvision; set CONFIG['device']"]
    IMP --> MAIN["main() -> build_parser().parse_args() -> apply_cli_args(args)"]
    MAIN --> M_TR{"mode in ('train', 'all')?"}
    M_TR -->|"Yes + train_csv exists"| TR["train_model(): 25 epochs x 219 steps -> save best EMA .pth"]
    M_TR -->|"Yes + missing train_csv"| W1["Print warning, continue"]
    M_TR -->|"No"| M_INF
    TR --> M_INF{"mode in ('infer', 'all')?"}
    W1 --> M_INF
    M_INF -->|"Yes + test_csv & save_path exist"| INF["generate_submission(): 94 batches x 2-view Flip TTA -> submission.csv"]
    M_INF -->|"Yes + missing files"| W2["Print warning, exit"]
    M_INF -->|"No"| DONE["Exit"]
    INF --> DONE
    W2 --> DONE
```

---

## 3. Section-by-Section Walkthrough

### Section 1: Configuration, Environment Variable & CLI ([`L1-L107`](../src/spectral_helix.py#L1-L107))

- **Stdlib imports ([`L1-L6`](../src/spectral_helix.py#L1-L6))**: Imports `argparse`, `copy`, `io`, `math`, `os`, `sys` before any third-party library.
- **`DEFAULT_DATA_DIR` ([`L11`](../src/spectral_helix.py#L11))**: Reads `os.environ.get("DLMMDD_DATA_DIR", os.path.join("Data", "Data"))`. Setting `DLMMDD_DATA_DIR` overrides the default base directory without passing `--data-dir` on every command.
- **`CONFIG` ([`L13-L34`](../src/spectral_helix.py#L13-L34))**: Centralized dictionary holding 16 keys:
  - **Paths (5)**: `base_dir`, `train_csv`, `test_csv`, `submission_csv`, `save_path` (`"spectral_helix_convnext_best.pth"`).
  - **Architecture & Data (4)**: `num_classes=10`, `img_size=288`, `crop_size=256`, `spectral_dropout=0.1`.
  - **Optimization & EMA (6)**: `batch_size=32`, `epochs=25`, `lr_backbone=5e-5`, `lr_spectral=5e-4`, `weight_decay=1e-4`, `ema_decay=0.999`.
  - **Runtime (1)**: `device="auto"`, overwritten at [`L107`](../src/spectral_helix.py#L107) to `"cuda" if torch.cuda.is_available() else "cpu"`.
- **`build_parser()` & `apply_cli_args()` ([`L37-L90`](../src/spectral_helix.py#L37-L90))**:
  - Exposes 6 path/execution flags: `--data-dir`, `--train-csv`, `--test-csv`, `--submission-csv`, `--save-path`, `--mode` (`train | infer | all`, default `all`).
  - When `--train-csv`, `--test-csv`, or `--submission-csv` are omitted (`None`), `apply_cli_args` derives them as `<data-dir>/training.csv`, `<data-dir>/test.csv`, and `<data-dir>/submission.csv`.
  - Note: Training hyperparameters (`epochs`, `batch_size`, LRs, `ema_decay`, etc.) are configured by editing `CONFIG`, not via CLI arguments.
- **Fast `--help` guard ([`L94-L96`](../src/spectral_helix.py#L94-L96))**: Checks `if __name__ == "__main__" and any(flag in ("-h", "--help") for flag in sys.argv[1:]):` and calls `build_parser().parse_args(); sys.exit(0)` *before* importing `pandas`, `PIL`, `torch`, or `torchvision`. This keeps `--help` instantaneous and functional even in minimal Python environments without PyTorch.

---

### Section 2: Custom Augmentations & `SIADataset` ([`L110-L207`](../src/spectral_helix.py#L110-L207))

- **`RandomJPEG_Compression` ([`L113-L126`](../src/spectral_helix.py#L113-L126))**:
  - `__init__(self, p=0.5, quality_range=(60, 95))` stores trigger probability and quality bounds.
  - `__call__(self, img)` draws `torch.rand(1).item() < self.p`; if triggered, draws `q = int(torch.randint(self.quality_range[0], self.quality_range[1], (1,)).item())`, writes the PIL image as JPEG into an `io.BytesIO()` buffer, rewinds with `buffer.seek(0)`, and reloads via `Image.open(buffer).convert('RGB')`.
- **`train_transforms` ([`L129-L146`](../src/spectral_helix.py#L129-L146))**:
  - Applies PIL-stage spatial & compression transforms first (`Resize(288, 288)`, `RandomResizedCrop(256, 256, scale=(0.8, 1.0))`, `RandomRotation(15)`, `RandomHorizontalFlip(0.5)`, `RandomApply([RandomJPEG_Compression(p=1.0)], p=0.5)`).
  - Converts PIL to `float32` tensor in `[0, 1]` via `v2.ToImage()` + `v2.ToDtype(torch.float32, scale=True)`.
  - Applies `RandomApply([RandomChoice([ColorJitter(0.2, 0.2), GaussianBlur(3, (0.1, 1.5)), RandomGrayscale(1.0)])], p=0.5)` followed by ImageNet `Normalize`.
- **`test_transforms` ([`L148-L153`](../src/spectral_helix.py#L148-L153))**:
  - Deterministic `Resize((256, 256), antialias=True)` → `ToImage()` → `ToDtype(torch.float32, scale=True)` → ImageNet `Normalize`.
- **`SIADataset` ([`L156-L207`](../src/spectral_helix.py#L156-L207))**:
  - `__init__`: Reads CSV via `pd.read_csv(csv_file)`. Resolves `id_col`, `path_col`, and (if `not is_test`) `target_col` via alias lists with positional/leftover fallbacks (resolving `y` via `leftover_cols[0]` on `training.csv`).
  - `__len__`: Returns `len(self.df)`.
  - `__getitem__(idx)`: Extracts `filename = os.path.basename(csv_path)`, sets `split_dir = "Test" if self.is_test else "Training"`, checks `os.path.join(CONFIG["base_dir"], split_dir, filename)` first and `os.path.join(CONFIG["base_dir"], csv_path)` second, opens as RGB (falling back to a black `288×288` image on exception), applies `self.transform`, and returns `(image, str(img_id))` in test mode or `(image, int(row[self.target_col]))` in train mode.

---

### Section 3: Model Modules — `EMA`, `GlobalFilterBlock`, `SpectralHELIX` ([`L210-L293`](../src/spectral_helix.py#L210-L293))

- **`EMA` ([`L213-L226`](../src/spectral_helix.py#L213-L226))**:
  - `__init__(model, decay)`: Creates `self.shadow = copy.deepcopy(model).eval()` and disables `requires_grad` on every shadow parameter so autograd never builds graphs through the shadow copy.
  - `update(model)`: Under `@torch.no_grad()`, updates each floating-point parameter in-place via `s.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)` and copies any module buffers via `s.copy_(p)`.
- **`GlobalFilterBlock` ([`L229-L242`](../src/spectral_helix.py#L229-L242))**:
  - `__init__(dim, h, w, drop_path=0.0)`: Allocates `self.complex_weight = nn.Parameter(torch.randn(dim, h, w // 2 + 1, 2, dtype=torch.float32) * 0.02)` and `self.drop_path = nn.Dropout2d(p=drop_path) if drop_path > 0. else nn.Identity()`.
  - `forward(x)`: Computes `x_fft = torch.fft.rfft2(x, norm='ortho')`, converts parameter via `torch.view_as_complex(self.complex_weight)`, multiplies `x_fft * weight`, inverts with `torch.fft.irfft2(x_filtered, s=(H, W), norm='ortho')`, and returns `x + self.drop_path(x_ifft)`.
- **`SpectralHELIX` ([`L245-L293`](../src/spectral_helix.py#L245-L293))**:
  - `__init__(num_classes)`: Loads pretrained `models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT).features`, builds `spectral_proj` (`Conv2d(768, 256, 1)`), `spectral_blocks` (3× `GlobalFilterBlock(256, 8, 8, drop_path=0.1)` interleaved with 2× `GELU`), `spectral_head` (`AdaptiveAvgPool2d(1) → Flatten → Linear(256, 128) → GELU → Dropout(0.3) → Linear(128, num_classes)`), `spatial_head` (`AdaptiveAvgPool2d(1) → Flatten → Dropout(0.3) → Linear(768, num_classes)`), and `gate_logit = nn.Parameter(torch.tensor(0.0))`.
  - `forward(x)`: Computes shared `features = self.backbone(x)`, evaluates both branches in parallel, computes `g = torch.sigmoid(self.gate_logit)`, and returns `g * spectral_logits + (1.0 - g) * spatial_logits`.

---

### Section 4: Training Engine — `train_model()` ([`L296-L363`](../src/spectral_helix.py#L296-L363))

1. Builds `SIADataset(CONFIG["train_csv"], transform=train_transforms, is_test=False)` and `DataLoader(..., batch_size=32, shuffle=True, num_workers=4, pin_memory=True)`.
2. Instantiates `SpectralHELIX(10).to(device)`, `EMA(model, 0.999)`, and `nn.CrossEntropyLoss(label_smoothing=0.05)`.
3. Configures `optim.AdamW` with 6 parameter groups (`backbone` at `5e-5`; `spectral_proj`, `spectral_blocks`, `spectral_head`, `spatial_head`, and `[model.gate_logit]` at `5e-4`; all with `weight_decay=1e-4`) and `CosineAnnealingLR(optimizer, T_max=25)`.
4. For each of `25` epochs:
   - **Train pass ([`L324-L338`](../src/spectral_helix.py#L324-L338))**: Sets `model.train()`, iterates through 219 batches: `optimizer.zero_grad()` → forward → label-smoothed CE loss → `loss.backward()` → `optimizer.step()` → `ema.update(model)`, accumulating sample-weighted `running_loss`.
   - **LR step ([`L340`](../src/spectral_helix.py#L340))**: Calls `scheduler.step()` once per epoch.
   - **EMA evaluation pass ([`L342-L350`](../src/spectral_helix.py#L342-L350))**: Sets `ema.shadow.eval()` and computes accuracy across a full pass of `train_loader` under `torch.no_grad()`.
   - **Logging & checkpointing ([`L352-L363`](../src/spectral_helix.py#L352-L363))**: Prints `Epoch [e/25] - Loss | EMA Train Acc | Spectral_Gate`. Whenever `epoch_acc > best_acc`, creates parent directory if needed and overwrites `CONFIG["save_path"]` with `ema.shadow.state_dict()`.

---

### Section 5: TTA Inference & Entrypoint ([`L366-L434`](../src/spectral_helix.py#L366-L434))

- **`generate_submission()` ([`L369-L410`](../src/spectral_helix.py#L369-L410))**:
  - Builds `SIADataset(CONFIG["test_csv"], transform=test_transforms, is_test=True)` and `DataLoader(..., batch_size=32, shuffle=False, num_workers=4)`.
  - Instantiates `SpectralHELIX(10).to(device)`, loads `torch.load(CONFIG["save_path"], map_location=device)`, and sets `model.eval()`.
  - Under `torch.no_grad()`, for each batch evaluates both `images` and `torch.flip(images, dims=[3])`, computes `(softmax(out_orig) + softmax(out_flip)) / 2.0`, takes `argmax` along class dimension `1`, and collects `{"ID": img_id, "TARGET": pred.item()}`.
  - Writes `submission_df[["ID", "TARGET"]].to_csv(CONFIG["submission_csv"], index=False)` and prints the first 5 rows via `submission_df.head()`.
- **`main()` ([`L413-L430`](../src/spectral_helix.py#L413-L430))**:
  - Calls `build_parser().parse_args()` and `apply_cli_args(args)`.
  - Guards `train_model()` with `os.path.exists(CONFIG["train_csv"])` and `generate_submission()` with `os.path.exists(CONFIG["test_csv"]) and os.path.exists(CONFIG["save_path"])`, emitting actionable warning messages instead of uncaught tracebacks if required files are absent.

---

## 4. Honest Implementation Notes, Quirks & Edge Cases

Documenting the exact behavior of the code as written avoids surprises when revisiting, debugging, or extending the project:

1. **No held-out validation split (EMA augmented train-accuracy checkpointing)** ([`L342-L363`](../src/spectral_helix.py#L342-L363)):
   - `train_model()` trains on all `7,000` labeled samples (standard Kaggle full-data training) and selects the best checkpoint using `ema.shadow` evaluated over the same `train_loader`—meaning `train_transforms` (random crop, rotation, JPEG compression, blur/jitter/grayscale) remain active during evaluation. Thus `EMA Train Acc` reflects *stochastically perturbed training accuracy* rather than a deterministic validation score.
2. **Online `gate_logit` logged vs EMA `gate_logit` saved** ([`L354`](../src/spectral_helix.py#L354), [`L363`](../src/spectral_helix.py#L363)):
   - Each epoch prints `torch.sigmoid(model.gate_logit).item()` from the *online* model, while saving `ema.shadow.state_dict()`. Because EMA lags slightly behind the online parameters (`decay=0.999`), the printed `Spectral_Gate` can differ slightly from the saved checkpoint's gate (`0.497894` in `spectral_helix_convnext_best.pth`).
3. **Exclusive upper bound in `RandomJPEG_Compression`** ([`L121`](../src/spectral_helix.py#L121)):
   - `torch.randint(60, 95, (1,))` samples integers in `[60, 94]` (`95` is exclusive). Functionally negligible, but exact to keep in mind.
4. **`drop_path` parameter is `nn.Dropout2d`, not Stochastic Depth** ([`L234`](../src/spectral_helix.py#L234)):
   - Inside `GlobalFilterBlock`, the argument is named `drop_path`, yet the instantiated layer is `nn.Dropout2d(p=0.1)`—which randomly zeros entire `8 × 8` spatial channels independently per `(sample, channel)` rather than dropping an entire sample's residual block.
5. **Hardcoded `8 × 8` FFT grid in `SpectralHELIX`** ([`L256-L266`](../src/spectral_helix.py#L256-L266)):
   - `grid_size = 8` assumes `crop_size = 256` with ConvNeXt's `32×` total stride. Changing `CONFIG["crop_size"]` without updating `grid_size` (and noting that `train_transforms`/`test_transforms` bind `CONFIG["crop_size"]` at module import time on [`L129-L153`](../src/spectral_helix.py#L129-L153)) will cause a runtime shape mismatch in `GlobalFilterBlock.forward`.
6. **Pretrained weights instantiated before `load_state_dict` during inference** ([`L376-L377`](../src/spectral_helix.py#L376-L377)):
   - `generate_submission()` constructs `SpectralHELIX(10)`—which invokes `models.convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)`—immediately before overwriting every tensor with `torch.load(CONFIG["save_path"])`. On an offline machine without cached TorchVision weights, this would attempt to download ImageNet weights unnecessarily.
7. **Non-square test aspect ratios squashed by `Resize((256, 256))`** ([`L149`](../src/spectral_helix.py#L149)):
   - `v2.Resize((256, 256))` stretches the `634` non-square test images (`21.13%`) into a square grid. While consistent with `train_transforms`'s initial `Resize((288, 288))`, extreme aspect ratios experience anisotropic spatial scaling.
8. **Training determinism, precision & regularization nuances**:
   - No global `torch.manual_seed` is set; runs are non-deterministic across restarts.
   - Training runs in standard FP32 (no `torch.cuda.amp.autocast` / `GradScaler`) with no gradient clipping.
   - `AdamW(..., weight_decay=1e-4)` applies decay uniformly to all 6 parameter groups (including biases, `LayerNorm2d` affine weights, `complex_weight`, and `gate_logit`).
   - `import math` on [`L4`](../src/spectral_helix.py#L4) is unused in the script.
   - `train_loader` uses `pin_memory=True` while `test_loader` leaves `pin_memory` at its default (`False`); both use `num_workers=4` (guarded properly under `if __name__ == "__main__":` for Windows multiprocessing safety).

---

## 5. Related Documentation

- **[Architecture](architecture.md)** — Visual diagrams, exact tensor dimensions, and parameter budget for every module walked through here.
- **[Methodology](methodology.md)** — Mathematical equations underlying `GlobalFilterBlock`, `EMA`, `CosineAnnealingLR`, label smoothing, and TTA.
- **[Data Pipeline](data-pipeline.md)** — Dataset CSV statistics and empirical test-set shift that motivated `SIADataset` and `train_transforms`.
- **[Experiments & Results](experiments-and-results.md)** — Kaggle leaderboard verification, checkpoint inspection, and CLI commands.
