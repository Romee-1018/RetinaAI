"""
src/train_from_scratch.py
=============================================================================
High-Grade Full Training Pipeline for NVIDIA RTX 4060 GPU
Multi-Task Swin Transformer V2 + Feature Pyramid Network (FPN)

Key Optimizations:
1. PyTorch Automatic Mixed Precision (torch.amp.autocast('cuda'))
2. Differential Learning Rates (AdamW: Backbone 3e-5, FPN & Heads 1.5e-4)
3. Cosine Annealing Learning Rate Schedule with Warmup
4. Composite Multi-Task Ordinal Focal Loss
5. High-Throughput PyTorch Dataset Loading directly from Drive F:
6. Real-Time Quadratic Weighted Kappa (QWK) & Clinical Triage Tracking

Authors:
  - Roman Uddin (AUIC-7994)
  - Urooj Mueed (AUIC-7927)
Department of Computing, Abasyn University Islamabad Campus
Supervisor: Dr. Sadaf Tanvir
=============================================================================
"""

import os
import sys
import time
import argparse
from pathlib import Path
from typing import Dict, Any, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler

# Ensure paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.model_fpn_multitask import SwinV2_FPN_MultiTask
from src.loss import CompositeMultiTaskLoss
from src.dataset import IMAGENET_MEAN, IMAGENET_STD, crop_black_border


# =============================================================================
# DATASET CLASS FOR DRIVE F:
# =============================================================================

class RetinalDatasetFDrive(Dataset):
    """
    High-performance PyTorch dataset loading fundus images from Drive F:
    with dynamic augmentation and ImageNet standardization.
    """
    def __init__(self, csv_path: Path, is_training: bool = True, target_size: int = 224):
        self.df = pd.read_csv(csv_path)
        self.is_training = is_training
        self.target_size = target_size
        self.mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        self.std = np.array(IMAGENET_STD, dtype=np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img_path = row["filepath"] if "filepath" in row else row["filename"]
        label = int(row["diagnosis"])

        # Load image via cv2
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            # Fallback PIL
            pil_img = Image.open(str(img_path)).convert("RGB")
            rgb = np.array(pil_img)
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Black border crop
        cropped = crop_black_border(rgb, tol=7)
        resized = cv2.resize(cropped, (self.target_size, self.target_size), interpolation=cv2.INTER_AREA)

        # Data augmentation on train
        if self.is_training:
            if np.random.rand() > 0.5:
                resized = cv2.flip(resized, 1) # Horizontal flip
            if np.random.rand() > 0.5:
                resized = cv2.flip(resized, 0) # Vertical flip
            if np.random.rand() > 0.6:
                # Random slight rotation
                angle = np.random.uniform(-15, 15)
                M = cv2.getRotationMatrix2D((self.target_size//2, self.target_size//2), angle, 1.0)
                resized = cv2.warpAffine(resized, M, (self.target_size, self.target_size), borderMode=cv2.BORDER_REFLECT)

        # Normalize [0, 1] then ImageNet mean/std
        float_img = resized.astype(np.float32) / 255.0
        norm_img = (float_img - self.mean) / self.std

        tensor = torch.from_numpy(norm_img.transpose(2, 0, 1)).float()
        return tensor, label


def get_f_drive_dataloaders(batch_size: int = 16, num_workers: int = 2):
    """Creates PyTorch dataloaders with dynamic dataset directory resolution."""
    candidate_dirs = [
        Path(os.environ.get("DR_DATASET_DIR", "")),
        Path("F:/DiabeticRetinopathyDataset"),
        PROJECT_ROOT / "data" / "processed" / "splits",
    ]
    dataset_dir = next((d for d in candidate_dirs if (d / "train.csv").exists()), candidate_dirs[1])
    train_csv = dataset_dir / "train.csv"
    val_csv = dataset_dir / "val.csv"

    if not train_csv.exists() or not val_csv.exists():
        raise FileNotFoundError(f"Train/Val CSVs not found in {dataset_dir}. Check dataset paths.")

    train_ds = RetinalDatasetFDrive(train_csv, is_training=True)
    val_ds = RetinalDatasetFDrive(val_csv, is_training=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader


# =============================================================================
# METRICS & TRAINING LOOP
# =============================================================================

def compute_validation_metrics(all_triage_preds, all_triage_targets, all_sev_preds, all_sev_targets):
    import numpy as np
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, precision_recall_fscore_support

    s_targets = np.array(all_sev_targets)
    s_preds = np.array(all_sev_preds)
    t_targets = np.array(all_triage_targets)
    t_preds = np.array(all_triage_preds)

    sev_acc = accuracy_score(s_targets, s_preds)
    sev_qwk = cohen_kappa_score(s_targets, s_preds, weights="quadratic")
    _, _, sev_weighted_f1, _ = precision_recall_fscore_support(s_targets, s_preds, average="weighted", zero_division=0)

    tri_acc = accuracy_score(t_targets, t_preds)
    cm = confusion_matrix(t_targets, t_preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "severity_acc": float(sev_acc),
        "severity_qwk": float(sev_qwk),
        "severity_weighted_f1": float(sev_weighted_f1),
        "triage_acc": float(tri_acc),
        "triage_sensitivity": float(sensitivity),
        "triage_specificity": float(specificity),
    }


def train_model(
    epochs: int = 15,
    batch_size: int = 16,
    backbone_lr: float = 3e-5,
    head_lr: float = 1.5e-4,
    save_path: str = "models/best_model_multitask_fpn.pth",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 75)
    print("FULL GPU TRAINING: MULTI-TASK FPN SWIN TRANSFORMER V2")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Configuration -> Epochs: {epochs} | Batch Size: {batch_size} | Mixed Precision: Enabled (AMP)")
    print("=" * 75)

    # 1. Load Data
    train_loader, val_loader = get_f_drive_dataloaders(batch_size=batch_size, num_workers=0)
    print(f"Loaded {len(train_loader.dataset)} training samples and {len(val_loader.dataset)} validation samples.")

    # 2. Instantiate Model
    print("Initializing SwinV2_FPN_MultiTask architecture with ImageNet pre-trained backbone...")
    model = SwinV2_FPN_MultiTask(pretrained_backbone=True)
    
    # If baseline checkpoint exists, warm-start transformer stages
    ckpt_path = Path("models/best_model_20epoch_resumed.pth")
    if ckpt_path.exists():
        model.load_backbone_weights(ckpt_path)

    model.to(device)

    # 3. Optimizer & Scaler
    backbone_params = list(model.backbone.parameters())
    head_params = (
        list(model.fpn.parameters())
        + list(model.shared_bottleneck.parameters())
        + list(model.head_triage.parameters())
        + list(model.head_severity.parameters())
    )

    optimizer = AdamW(
        [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": head_params, "lr": head_lr},
        ],
        weight_decay=0.01,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = CompositeMultiTaskLoss(lambda_triage=0.4, lambda_grade=1.0, beta_ordinal=0.5).to(device)
    scaler = GradScaler("cuda" if torch.cuda.is_available() else "cpu")

    best_qwk = -1.0
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    print("\nStarting Training Epochs...")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0

        for images, labels_sev in train_loader:
            images = images.to(device, non_blocking=True)
            labels_sev = labels_sev.to(device, non_blocking=True)
            labels_tri = (labels_sev >= 2).long()

            optimizer.zero_grad(set_to_none=True)

            with autocast(device_type="cuda" if torch.cuda.is_available() else "cpu"):
                outputs = model(images)
                loss_dict = criterion(
                    triage_logits=outputs["triage_logits"],
                    grade_logits=outputs["severity_logits"],
                    targets_grade=labels_sev,
                    targets_triage=labels_tri,
                )
                loss = loss_dict["loss_total"]

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

        scheduler.step()
        train_loss = running_loss / max(len(train_loader), 1)

        # Validation
        model.eval()
        val_loss = 0.0
        all_triage_preds, all_triage_targets = [], []
        all_sev_preds, all_sev_targets = [], []

        with torch.no_grad():
            for images, labels_sev in val_loader:
                images = images.to(device, non_blocking=True)
                labels_sev = labels_sev.to(device, non_blocking=True)
                labels_tri = (labels_sev >= 2).long()

                with autocast(device_type="cuda" if torch.cuda.is_available() else "cpu"):
                    outputs = model(images)
                    l_dict = criterion(
                        triage_logits=outputs["triage_logits"],
                        grade_logits=outputs["severity_logits"],
                        targets_grade=labels_sev,
                        targets_triage=labels_tri,
                    )
                    val_loss += l_dict["loss_total"].item()

                s_preds = torch.argmax(outputs["severity_logits"], dim=1).cpu().numpy()
                t_preds = torch.argmax(outputs["triage_logits"], dim=1).cpu().numpy()

                all_sev_preds.extend(s_preds)
                all_sev_targets.extend(labels_sev.cpu().numpy())
                all_triage_preds.extend(t_preds)
                all_triage_targets.extend(labels_tri.cpu().numpy())

        avg_val_loss = val_loss / max(len(val_loader), 1)
        metrics = compute_validation_metrics(all_triage_preds, all_triage_targets, all_sev_preds, all_sev_targets)
        elapsed = time.time() - t0

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] ({elapsed:5.1f}s) | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
            f"Severity QWK: {metrics['severity_qwk']:.4f} | Acc: {metrics['severity_acc']*100:5.2f}% | "
            f"Triage Sens: {metrics['triage_sensitivity']*100:5.1f}% | Spec: {metrics['triage_specificity']*100:5.1f}%"
        )

        if metrics["severity_qwk"] > best_qwk:
            best_qwk = metrics["severity_qwk"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_qwk": best_qwk,
                    "metrics": metrics,
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                save_path,
            )
            print(f"  --> Saved new best model checkpoint to {save_path} (QWK: {best_qwk:.4f})")

    print("\n" + "=" * 75)
    print(f"TRAINING COMPLETE! Best Validation QWK: {best_qwk:.4f}")
    print(f"Master weights saved to: {save_path}")
    print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--backbone_lr", type=float, default=3e-5)
    parser.add_argument("--head_lr", type=float, default=1.5e-4)
    parser.add_argument("--save_path", type=str, default="models/best_model_multitask_fpn.pth")
    args = parser.parse_args()

    train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        save_path=args.save_path,
    )
