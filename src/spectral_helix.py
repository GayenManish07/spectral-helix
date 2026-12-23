import argparse
import copy
import io
import math
import os
import sys

# ==========================================
# 1. Configuration & CLI
# ==========================================
DEFAULT_DATA_DIR = os.environ.get("DLMMDD_DATA_DIR", os.path.join("Data", "Data"))

CONFIG = {
    # Relative dataset paths (override via DLMMDD_DATA_DIR or CLI flags)
    "base_dir": DEFAULT_DATA_DIR,
    "train_csv": os.path.join(DEFAULT_DATA_DIR, "training.csv"),
    "test_csv": os.path.join(DEFAULT_DATA_DIR, "test.csv"),
    "submission_csv": os.path.join(DEFAULT_DATA_DIR, "submission.csv"),

    # Model & Training hyperparameters
    "num_classes": 10,
    "img_size": 288,             # Upscaled slightly
    "crop_size": 256,            # Larger crop (256 instead of 224) to keep more frequency data
    "batch_size": 32,
    "epochs": 25,
    "lr_backbone": 5e-5,
    "lr_spectral": 5e-4,
    "weight_decay": 1e-4,
    "ema_decay": 0.999,
    "spectral_dropout": 0.1,

    "device": "auto",
    "save_path": "spectral_helix_convnext_best.pth",
}


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Spectral-HELIX (ConvNeXt-Tiny + 2D FFT GlobalFilterBlock) "
            "training and horizontal-flip TTA inference for DLMMDD Synthetic Image Attribution."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=CONFIG["base_dir"],
        help="Base dataset directory containing Training/, Test/, training.csv, and test.csv "
        "(default: $DLMMDD_DATA_DIR or Data/Data).",
    )
    parser.add_argument(
        "--train-csv",
        type=str,
        default=None,
        help="Path to training metadata CSV (default: <data-dir>/training.csv).",
    )
    parser.add_argument(
        "--test-csv",
        type=str,
        default=None,
        help="Path to test metadata CSV (default: <data-dir>/test.csv).",
    )
    parser.add_argument(
        "--submission-csv",
        type=str,
        default=None,
        help="Output path for generated submission CSV (default: <data-dir>/submission.csv).",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=CONFIG["save_path"],
        help="Path to save/load the best EMA model checkpoint (default: spectral_helix_convnext_best.pth).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "infer", "all"],
        default="all",
        help="Execution mode: 'train', 'infer', or 'all' (default: all).",
    )
    return parser


def apply_cli_args(args):
    CONFIG["base_dir"] = args.data_dir
    CONFIG["train_csv"] = args.train_csv or os.path.join(args.data_dir, "training.csv")
    CONFIG["test_csv"] = args.test_csv or os.path.join(args.data_dir, "test.csv")
    CONFIG["submission_csv"] = args.submission_csv or os.path.join(args.data_dir, "submission.csv")
    CONFIG["save_path"] = args.save_path


# Allow `--help` / `-h` to run cleanly without waiting on heavy ML imports
if __name__ == "__main__" and any(flag in ("-h", "--help") for flag in sys.argv[1:]):
    build_parser().parse_args()
    sys.exit(0)

import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from torchvision.transforms import v2

CONFIG["device"] = "cuda" if torch.cuda.is_available() else "cpu"


# ==========================================
# 2. Custom Augmentations & Data Pipeline
# ==========================================
class RandomJPEG_Compression:
    """Simulates the compression artifacts explicitly mentioned in the competition rules."""
    def __init__(self, p=0.5, quality_range=(60, 95)):
        self.p = p
        self.quality_range = quality_range

    def __call__(self, img):
        if torch.rand(1).item() < self.p:
            q = int(torch.randint(self.quality_range[0], self.quality_range[1], (1,)).item())
            buffer = io.BytesIO()
            img.save(buffer, "JPEG", quality=q)
            buffer.seek(0)
            img = Image.open(buffer).convert('RGB')
        return img


train_transforms = v2.Compose([
    v2.Resize((CONFIG["img_size"], CONFIG["img_size"]), antialias=True),
    v2.RandomResizedCrop(size=(CONFIG["crop_size"], CONFIG["crop_size"]), scale=(0.8, 1.0)),
    v2.RandomRotation(degrees=15),
    v2.RandomHorizontalFlip(p=0.5),
    # Apply our custom PIL transforms before converting to tensor
    v2.RandomApply([RandomJPEG_Compression(p=1.0)], p=0.5),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.RandomApply([
        v2.RandomChoice([
            v2.ColorJitter(brightness=0.2, contrast=0.2),
            v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
            v2.RandomGrayscale(p=1.0),
        ])
    ], p=0.5),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

test_transforms = v2.Compose([
    v2.Resize((CONFIG["crop_size"], CONFIG["crop_size"]), antialias=True),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class SIADataset(Dataset):
    def __init__(self, csv_file, transform=None, is_test=False):
        self.df = pd.read_csv(csv_file)
        self.transform = transform
        self.is_test = is_test

        self.id_col = next((col for col in ['ID', 'id', 'image_id'] if col in self.df.columns), self.df.columns[0])
        path_aliases = ['path', 'image_path', 'file_path', 'filename']
        self.path_col = next(
            (col for col in path_aliases if col in self.df.columns),
            self.df.columns[1] if len(self.df.columns) > 1 else self.df.columns[-1],
        )

        if not self.is_test:
            target_aliases = ['TARGET', 'target', 'label', 'class', 'source', 'generator']
            leftover_cols = [c for c in self.df.columns if c not in [self.id_col, self.path_col]]
            fallback_target = leftover_cols[0] if len(leftover_cols) > 0 else 'TARGET'
            self.target_col = next((col for col in target_aliases if col in self.df.columns), fallback_target)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = row[self.id_col]
        csv_path = row[self.path_col]
        filename = os.path.basename(csv_path)

        # Determine likely folder based on test/train
        split_dir = "Test" if self.is_test else "Training"

        # Resolve image under <base_dir>/[Training|Test]/<filename>, falling back to <base_dir>/<csv_path>
        paths_to_try = [
            os.path.join(CONFIG["base_dir"], split_dir, filename),
            os.path.join(CONFIG["base_dir"], csv_path),
        ]

        img_path = next((p for p in paths_to_try if os.path.exists(p)), paths_to_try[0])

        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Warning: Could not load image at {img_path}. Error: {e}")
            image = Image.new('RGB', (CONFIG["img_size"], CONFIG["img_size"]))

        if self.transform:
            image = self.transform(image)

        if self.is_test:
            return image, str(img_id)
        else:
            return image, int(row[self.target_col])


# ==========================================
# 3. Model Architecture (ConvNeXt Upgrade)
# ==========================================
class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            if s.dtype.is_floating_point:
                s.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
        for s, p in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(p)


class GlobalFilterBlock(nn.Module):
    def __init__(self, dim, h, w, drop_path=0.0):
        super().__init__()
        # PyTorch rfft2 output shape for real dimension w is (w // 2 + 1)
        self.complex_weight = nn.Parameter(torch.randn(dim, h, w // 2 + 1, 2, dtype=torch.float32) * 0.02)
        self.drop_path = nn.Dropout2d(p=drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        B, C, H, W = x.shape
        x_fft = torch.fft.rfft2(x, norm='ortho')
        weight = torch.view_as_complex(self.complex_weight)
        x_filtered = x_fft * weight
        x_ifft = torch.fft.irfft2(x_filtered, s=(H, W), norm='ortho')
        return x + self.drop_path(x_ifft)


class SpectralHELIX(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        # UPGRADE: ConvNeXt-Tiny instead of ResNet50
        base_model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
        self.backbone = base_model.features

        # ConvNeXt-Tiny outputs 768 channels.
        # With 256x256 input, the output spatial grid is 8x8.
        feat_dim = 768
        grid_size = 8

        self.spectral_proj = nn.Conv2d(feat_dim, 256, 1)

        self.spectral_blocks = nn.Sequential(
            GlobalFilterBlock(256, grid_size, grid_size, drop_path=CONFIG["spectral_dropout"]),
            nn.GELU(),
            GlobalFilterBlock(256, grid_size, grid_size, drop_path=CONFIG["spectral_dropout"]),
            nn.GELU(),
            GlobalFilterBlock(256, grid_size, grid_size, drop_path=CONFIG["spectral_dropout"]),
        )
        self.spectral_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

        self.spatial_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(feat_dim, num_classes),
        )

        self.gate_logit = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        features = self.backbone(x)

        spatial_logits = self.spatial_head(features)

        spec_feat = self.spectral_proj(features)
        spec_feat = self.spectral_blocks(spec_feat)
        spectral_logits = self.spectral_head(spec_feat)

        g = torch.sigmoid(self.gate_logit)
        fused_logits = g * spectral_logits + (1.0 - g) * spatial_logits

        return fused_logits


# ==========================================
# 4. Training Engine
# ==========================================
def train_model():
    device = CONFIG["device"]
    print(f"Initializing Spectral-HELIX (ConvNeXt) training on {device}...")

    train_dataset = SIADataset(CONFIG["train_csv"], transform=train_transforms, is_test=False)
    train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True)

    model = SpectralHELIX(CONFIG["num_classes"]).to(device)
    ema = EMA(model, CONFIG["ema_decay"])
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    optimizer = optim.AdamW([
        {'params': model.backbone.parameters(), 'lr': CONFIG["lr_backbone"]},
        {'params': model.spectral_proj.parameters(), 'lr': CONFIG["lr_spectral"]},
        {'params': model.spectral_blocks.parameters(), 'lr': CONFIG["lr_spectral"]},
        {'params': model.spectral_head.parameters(), 'lr': CONFIG["lr_spectral"]},
        {'params': model.spatial_head.parameters(), 'lr': CONFIG["lr_spectral"]},
        {'params': [model.gate_logit], 'lr': CONFIG["lr_spectral"]},
    ], weight_decay=CONFIG["weight_decay"])

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG["epochs"])

    best_acc = 0.0

    for epoch in range(CONFIG["epochs"]):
        model.train()
        running_loss = 0.0

        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)

            loss.backward()
            optimizer.step()
            ema.update(model)

            running_loss += loss.item() * images.size(0)

        scheduler.step()

        ema.shadow.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, targets in train_loader:
                images, targets = images.to(device), targets.to(device)
                outputs = ema.shadow(images)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

        epoch_loss = running_loss / len(train_dataset)
        epoch_acc = correct / total
        gate_val = torch.sigmoid(model.gate_logit).item()

        print(f"Epoch [{epoch+1}/{CONFIG['epochs']}] - Loss: {epoch_loss:.4f} | EMA Train Acc: {epoch_acc:.4f} | Spectral_Gate: {gate_val:.3f}")

        if epoch_acc > best_acc:
            best_acc = epoch_acc
            save_dir = os.path.dirname(CONFIG["save_path"])
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
            torch.save(ema.shadow.state_dict(), CONFIG["save_path"])


# ==========================================
# 5. Inference with Test-Time Augmentation
# ==========================================
def generate_submission():
    device = CONFIG["device"]
    print("\nStarting Test Set Inference using TTA...")

    test_dataset = SIADataset(CONFIG["test_csv"], transform=test_transforms, is_test=True)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=4)

    model = SpectralHELIX(CONFIG["num_classes"]).to(device)
    model.load_state_dict(torch.load(CONFIG["save_path"], map_location=device))
    model.eval()

    predictions = []

    with torch.no_grad():
        for images, img_ids in test_loader:
            images = images.to(device)

            # UPGRADE: Test-Time Augmentation (TTA)
            # Evaluate on original image and flipped image, then average probabilities
            img_flipped = torch.flip(images, dims=[3])

            out_original = torch.softmax(model(images), dim=1)
            out_flipped = torch.softmax(model(img_flipped), dim=1)

            ensemble_probs = (out_original + out_flipped) / 2.0
            _, preds = torch.max(ensemble_probs, 1)

            for img_id, pred in zip(img_ids, preds):
                predictions.append({
                    "ID": img_id,
                    "TARGET": pred.item(),
                })

    submission_df = pd.DataFrame(predictions)
    submission_df = submission_df[["ID", "TARGET"]]
    sub_dir = os.path.dirname(CONFIG["submission_csv"])
    if sub_dir:
        os.makedirs(sub_dir, exist_ok=True)
    submission_df.to_csv(CONFIG["submission_csv"], index=False)

    print(f"Submission saved successfully to {CONFIG['submission_csv']}")
    print(submission_df.head())


def main():
    args = build_parser().parse_args()
    apply_cli_args(args)

    if args.mode in ("train", "all"):
        if os.path.exists(CONFIG["train_csv"]):
            train_model()
        else:
            print(f"Warning: {CONFIG['train_csv']} not found. Pass --data-dir / --train-csv or set DLMMDD_DATA_DIR.")

    if args.mode in ("infer", "all"):
        if os.path.exists(CONFIG["test_csv"]) and os.path.exists(CONFIG["save_path"]):
            generate_submission()
        else:
            print(
                f"Warning: Ensure {CONFIG['test_csv']} and trained model checkpoint "
                f"({CONFIG['save_path']}) exist to generate submission."
            )


if __name__ == "__main__":
    main()
