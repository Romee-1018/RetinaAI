"""
src/train_multitask_fpn.py
=============================================================================
Training & Fine-Tuning Pipeline: Swin Transformer V2 + FPN Multi-Task

Features:
1. Differential Learning Rates:
   - Backbone: 1e-5 (fine-tuning pre-trained transformer features)
   - FPN & Dual Heads: 1e-4 (learning multi-scale fusion & dual tasks)
2. Composite Multi-Task Loss:
   - Binary Focal Loss (Triage Head) + Multi-Class Focal Loss + Quadratic Ordinal Penalty (Severity Head)
3. Multi-Metric Validation Tracking:
   - Triage Head: Accuracy, Sensitivity (Referable DR Recall), Specificity, AUC
   - Severity Head: Accuracy, Quadratic Weighted Kappa (QWK), Macro F1
4. Checkpointing & Early Stopping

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

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.model_fpn_multitask import SwinV2_FPN_MultiTask, build_multitask_fpn_model
from src.loss import CompositeMultiTaskLoss
from src.dataset import get_dataloaders, assert_split_images_present


def compute_metrics(
    all_triage_preds: list,
    all_triage_targets: list,
    all_severity_preds: list,
    all_severity_targets: list,
) -> Dict[str, float]:
    """Computes comprehensive multi-task clinical and machine learning metrics."""
    import numpy as np
    from sklearn.metrics import (
        accuracy_score,
        precision_recall_fscore_support,
        cohen_kappa_score,
        confusion_matrix,
    )

    t_targets = np.array(all_triage_targets)
    t_preds = np.array(all_triage_preds)
    s_targets = np.array(all_severity_targets)
    s_preds = np.array(all_severity_preds)

    # Severity metrics
    sev_acc = accuracy_score(s_targets, s_preds)
    sev_qwk = cohen_kappa_score(s_targets, s_preds, weights="quadratic")
    _, _, sev_macro_f1, _ = precision_recall_fscore_support(s_targets, s_preds, average="macro", zero_division=0)
    _, _, sev_weighted_f1, _ = precision_recall_fscore_support(s_targets, s_preds, average="weighted", zero_division=0)

    # Triage metrics (Binary: Referable vs Non-Referable)
    tri_acc = accuracy_score(t_targets, t_preds)
    tn, fp, fn, tp = confusion_matrix(t_targets, t_preds, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "severity_acc": float(sev_acc),
        "severity_qwk": float(sev_qwk),
        "severity_macro_f1": float(sev_macro_f1),
        "severity_weighted_f1": float(sev_weighted_f1),
        "triage_acc": float(tri_acc),
        "triage_sensitivity": float(sensitivity),
        "triage_specificity": float(specificity),
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: CompositeMultiTaskLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip_norm: float = 1.0,
    scaler: "torch.amp.GradScaler | None" = None,
    max_batches: int = 0,
) -> float:
    model.train()
    total_loss = 0.0
    num_batches = len(loader)
    use_amp = scaler is not None

    for b_idx, (images, labels_severity) in enumerate(loader):
        if max_batches and b_idx >= max_batches:
            num_batches = max_batches
            break
        images = images.to(device, non_blocking=True)
        labels_severity = labels_severity.to(device, non_blocking=True)
        # Referable DR: Stage >= 2
        labels_triage = (labels_severity >= 2).long().to(device)

        optimizer.zero_grad()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(images)
        # The losses are computed in float32 for numerical stability.
        loss_dict = criterion(
            triage_logits=outputs["triage_logits"].float(),
            grade_logits=outputs["severity_logits"].float(),
            targets_grade=labels_severity,
            targets_triage=labels_triage,
        )

        loss = loss_dict["loss_total"]
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()

        if grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)

        if use_amp:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        total_loss += loss.item()

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: CompositeMultiTaskLoss,
    device: torch.device,
) -> Tuple[float, Dict[str, float]]:
    model.eval()
    total_loss = 0.0
    all_triage_preds = []
    all_triage_targets = []
    all_sev_preds = []
    all_sev_targets = []

    for images, labels_severity in loader:
        images = images.to(device)
        labels_severity = labels_severity.to(device)
        labels_triage = (labels_severity >= 2).long().to(device)

        outputs = model(images)
        loss_dict = criterion(
            triage_logits=outputs["triage_logits"],
            grade_logits=outputs["severity_logits"],
            targets_grade=labels_severity,
            targets_triage=labels_triage,
        )
        total_loss += loss_dict["loss_total"].item()

        # Predictions
        t_preds = torch.argmax(outputs["triage_logits"], dim=1).cpu().numpy()
        s_preds = torch.argmax(outputs["severity_logits"], dim=1).cpu().numpy()

        all_triage_preds.extend(t_preds)
        all_triage_targets.extend(labels_triage.cpu().numpy())
        all_sev_preds.extend(s_preds)
        all_sev_targets.extend(labels_severity.cpu().numpy())

    avg_loss = total_loss / max(len(loader), 1)
    metrics = compute_metrics(
        all_triage_preds,
        all_triage_targets,
        all_sev_preds,
        all_sev_targets,
    )
    return avg_loss, metrics


def main():
    parser = argparse.ArgumentParser(description="Train SwinV2 + FPN Multi-Task DR Model")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--backbone_lr", type=float, default=1e-5, help="Backbone learning rate")
    parser.add_argument("--head_lr", type=float, default=1e-4, help="FPN & Heads learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--transfer_checkpoint", type=str, default="models/best_model_20epoch_resumed.pth", help="Checkpoint to warm-start backbone")
    parser.add_argument("--save_path", type=str, default="models/best_model_multitask_fpn.pth", help="Save path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--history_path", type=str, default="evaluation_results_multitask_fpn/training_history.json", help="Per-epoch log")
    parser.add_argument("--no_warm_start", action="store_true", help="Start from ImageNet weights only")
    parser.add_argument("--beta_ordinal", type=float, default=0.5, help="Weight of the ordinal penalty (0 disables it)")
    parser.add_argument("--lambda_triage", type=float, default=0.4, help="Weight of the triage loss")
    parser.add_argument("--preprocess", type=str, default="raw", choices=["raw", "ben_graham", "clahe"], help="Fundus preprocessing")
    parser.add_argument("--amp", action="store_true", help="Mixed precision (float16) training")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader worker processes")
    parser.add_argument("--max_train_batches", type=int, default=0, help="Smoke test: stop each epoch after N batches")
    args = parser.parse_args()

    import json
    import random
    import numpy as np
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print("DIABETIC RETINOPATHY MULTI-TASK FPN SWIN TRANSFORMER V2 TRAINING")
    print(f"Device: {device} | Epochs: {args.epochs} | Batch Size: {args.batch_size}")
    print(f"Config: {vars(args)}")
    print("=" * 70)

    # 1. Instantiate Model & Warm-Start Backbone
    model = SwinV2_FPN_MultiTask(pretrained_backbone=True)
    transfer_path = Path(args.transfer_checkpoint)
    if not transfer_path.exists():
        transfer_path = PROJECT_ROOT / "best_model_20epoch_resumed.pth"

    if args.no_warm_start:
        print("Warm start disabled: backbone uses ImageNet weights only.")
    elif transfer_path.exists():
        model.load_backbone_weights(transfer_path)
    else:
        raise FileNotFoundError(f"Warm-start checkpoint not found: {args.transfer_checkpoint}")
    model.to(device)

    # 2. Differential Learning Rate Optimizer
    backbone_params = list(model.backbone.parameters())
    fpn_and_head_params = (
        list(model.fpn.parameters())
        + list(model.shared_bottleneck.parameters())
        + list(model.head_triage.parameters())
        + list(model.head_severity.parameters())
    )

    optimizer = AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr},
            {"params": fpn_and_head_params, "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = CompositeMultiTaskLoss(lambda_triage=args.lambda_triage, lambda_grade=1.0, beta_ordinal=args.beta_ordinal).to(device)
    scaler = torch.amp.GradScaler("cuda") if (args.amp and device.type == "cuda") else None

    # 3. Load Data
    print(f"Images: {assert_split_images_present()}")
    try:
        train_loader, val_loader = get_dataloaders(batch_size=args.batch_size, num_workers=args.workers, preprocess_mode=args.preprocess)
        print(f"Loaded {len(train_loader.dataset)} training and {len(val_loader.dataset)} validation samples.")
    except Exception as e:
        print(f"[Warning] Could not load full dataset ({e}). Ensure data/processed/splits exists.")
        return

    # 4. Training Loop
    # Guard against the label-order bug of the first checkpoint: labels must be
    # the ICDR grades 0-4 read from data/processed/splits, never folder names.
    train_labels = sorted(train_loader.dataset.df["diagnosis"].unique().tolist())
    if train_labels != [0, 1, 2, 3, 4]:
        raise ValueError(f"Expected ICDR grades 0-4, found {train_labels}")

    best_qwk = -1.0
    history = []
    Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
    Path(args.history_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler=scaler, max_batches=args.max_train_batches)
        val_loss, metrics = evaluate_epoch(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] ({elapsed:.1f}s) | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Severity QWK: {metrics['severity_qwk']:.4f} | Acc: {metrics['severity_acc']*100:.2f}% | "
            f"Triage Sens: {metrics['triage_sensitivity']*100:.1f}% | Spec: {metrics['triage_specificity']*100:.1f}%"
        )

        history.append({"epoch": epoch, "seconds": round(elapsed, 1), "train_loss": train_loss, "val_loss": val_loss, **metrics})
        Path(args.history_path).write_text(json.dumps(history, indent=2), encoding="utf-8")

        if metrics["severity_qwk"] > best_qwk:
            best_qwk = metrics["severity_qwk"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_qwk": best_qwk,
                    "metrics": metrics,
                    "label_order": "ICDR: 0 No DR, 1 Mild, 2 Moderate, 3 Severe NPDR, 4 PDR",
                    "train_csv": "data/processed/splits/train.csv",
                    "config": vars(args),
                },
                args.save_path,
            )
            print(f"  --> Saved new best checkpoint to {args.save_path} (QWK: {best_qwk:.4f})")

    print("\nTraining completed successfully.")


if __name__ == "__main__":
    main()
