"""
src/train.py
Phase 5 - Controlled 20-Epoch Training Experiment

Diabetic Retinopathy Severity Grading using Swin Transformer V2

Purpose:
Compare longer training (20 epochs) against the existing
5-epoch baseline without overwriting the original checkpoint.
"""

import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset import get_dataloaders
from model import build_model


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SEED = 42
BATCH_SIZE = 8
NUM_WORKERS = 0          # Windows/CPU safe

EPOCHS = 20              # Controlled experiment: 5 -> 20
LR = 3e-5
WEIGHT_DECAY = 0.01
GRAD_CLIP_NORM = 1.0

EARLY_STOP_PATIENCE = 6

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "models"

# IMPORTANT:
# Keep the original 5-epoch baseline untouched.
CHECKPOINT_PATH = CHECKPOINT_DIR / "best_model_20epoch.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def seed_everything(seed: int = SEED):
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# One epoch of training
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRAD_CLIP_NORM
        )

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total

    return epoch_loss, epoch_acc


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@torch.no_grad()
def validate(model, loader, criterion):
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total

    return epoch_loss, epoch_acc


# ---------------------------------------------------------------------------
# Checkpoint saving
# ---------------------------------------------------------------------------
def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch,
    best_val_acc,
    path
):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_acc": best_val_acc,
        },
        path,
    )


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------
def main():
    import argparse
    global CHECKPOINT_PATH
    parser = argparse.ArgumentParser(description="Train the single-head Swin Transformer V2 baseline")
    parser.add_argument("--save_path", type=str, default=None, help="Checkpoint path (default models/best_model_20epoch.pth)")
    args = parser.parse_args()
    if args.save_path:
        CHECKPOINT_PATH = Path(args.save_path)
        CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    seed_everything(SEED)

    print("=" * 70)
    print("Controlled 20-Epoch Swin Transformer V2 Training Experiment")
    print("=" * 70)

    print(f"Device          : {DEVICE}")
    print(f"Batch size      : {BATCH_SIZE}")
    print(f"Epochs          : {EPOCHS}")
    print(f"Learning rate   : {LR}")
    print(f"Weight decay    : {WEIGHT_DECAY}")
    print(f"Early stop      : {EARLY_STOP_PATIENCE}")
    print(f"Checkpoint      : {CHECKPOINT_PATH}")
    print("=" * 70)

    # -----------------------------------------------------------------------
    # Load data
    # -----------------------------------------------------------------------
    print("\nLoading data...")

    train_loader, val_loader = get_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        use_weighted_sampler=True,
    )

    print(
        f"Train batches: {len(train_loader)} | "
        f"Val batches: {len(val_loader)}"
    )

    # -----------------------------------------------------------------------
    # Build model
    # -----------------------------------------------------------------------
    print("\nBuilding model...")

    model = build_model(pretrained=True).to(DEVICE)

    print("Model: swinv2_cr_tiny_ns_224.sw_in1k")
    print("Pretrained: True")
    print("Classes: 5")
    print("Input size: 224x224")

    # -----------------------------------------------------------------------
    # Loss, optimizer and scheduler
    # -----------------------------------------------------------------------
    criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
    )

    # -----------------------------------------------------------------------
    # Training state
    # -----------------------------------------------------------------------
    best_val_acc = 0.0
    epochs_no_improve = 0

    print("\nStarting training...\n")

    experiment_start = time.time()

    # -----------------------------------------------------------------------
    # Epoch loop
    # -----------------------------------------------------------------------
    for epoch in range(1, EPOCHS + 1):

        epoch_start = time.time()

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )

        val_loss, val_acc = validate(
            model,
            val_loader,
            criterion,
        )

        scheduler.step()

        elapsed = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch:02d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_acc:.4f} | "
            f"LR: {current_lr:.2e} | "
            f"Time: {elapsed:.1f}s"
        )

        # -------------------------------------------------------------------
        # Save best model based on validation accuracy
        # -------------------------------------------------------------------
        if val_acc > best_val_acc:

            best_val_acc = val_acc
            epochs_no_improve = 0

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_val_acc=best_val_acc,
                path=CHECKPOINT_PATH,
            )

            print(
                f"  -> New best model saved "
                f"(val_acc={best_val_acc:.4f})"
            )

        else:
            epochs_no_improve += 1

        # -------------------------------------------------------------------
        # Early stopping
        # -------------------------------------------------------------------
        if epochs_no_improve >= EARLY_STOP_PATIENCE:

            print(
                f"\nEarly stopping triggered after "
                f"{epoch} epochs."
            )

            break

    # -----------------------------------------------------------------------
    # Final summary
    # -----------------------------------------------------------------------
    total_time = time.time() - experiment_start

    print("\n" + "=" * 70)
    print("Training experiment complete")
    print("=" * 70)

    print(
        f"Best validation accuracy: "
        f"{best_val_acc:.4f}"
    )

    print(
        f"Checkpoint saved at:\n"
        f"{CHECKPOINT_PATH}"
    )

    print(
        "\nOriginal baseline checkpoint was NOT overwritten:"
    )

    print(
        f"{PROJECT_ROOT / 'models' / 'best_model.pth'}"
    )

    print(
        f"\nTotal training time: "
        f"{total_time / 60:.1f} minutes"
    )

    print("=" * 70)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()