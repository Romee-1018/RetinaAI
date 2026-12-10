"""
src/evaluate_multitask.py
=============================================================================
Evaluation & Clinical Validation Engine: Multi-Task FPN Swin Transformer V2

Evaluates both clinical tasks:
1. Clinical Triage: Referable vs Non-Referable DR (Sensitivity, Specificity, AUC)
2. Severity Grading: 5-Stage Classification (Accuracy, QWK, Macro F1)
3. Generates comparative ablation report vs Single-Head Baseline

Authors:
  - Roman Uddin (AUIC-7994)
  - Urooj Mueed (AUIC-7927)
Department of Computing, Abasyn University Islamabad Campus
Supervisor: Dr. Sadaf Tanvir
=============================================================================
"""

import sys
import argparse
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    cohen_kappa_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.model_fpn_multitask import SwinV2_FPN_MultiTask
from src.dataset import get_eval_loader, assert_split_images_present, split_csv

CLASS_NAMES_SEVERITY = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
CLASS_NAMES_TRIAGE = ["Non-Referable DR", "Referable DR"]


def plot_dual_confusion_matrices(
    cm_sev: np.ndarray,
    cm_tri: np.ndarray,
    output_path: Path,
):
    """Plots and saves side-by-side confusion matrices for both clinical tasks."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 1. Severity Matrix
    im0 = axes[0].imshow(cm_sev, interpolation="nearest", cmap=plt.cm.Blues)
    axes[0].set_title("Severity Grading (5 Stages)", fontsize=13, fontweight="bold")
    tick_marks = np.arange(5)
    axes[0].set_xticks(tick_marks)
    axes[0].set_xticklabels(CLASS_NAMES_SEVERITY, rotation=35, ha="right")
    axes[0].set_yticks(tick_marks)
    axes[0].set_yticklabels(CLASS_NAMES_SEVERITY)
    axes[0].set_ylabel("True Grade", fontsize=11)
    axes[0].set_xlabel("Predicted Grade", fontsize=11)

    thresh0 = cm_sev.max() / 2.0
    for i in range(5):
        for j in range(5):
            axes[0].text(
                j, i, format(cm_sev[i, j], "d"),
                ha="center", va="center",
                color="white" if cm_sev[i, j] > thresh0 else "black",
                fontweight="bold"
            )

    # 2. Triage Matrix
    im1 = axes[1].imshow(cm_tri, interpolation="nearest", cmap=plt.cm.Greens)
    axes[1].set_title("Clinical Triage (Referable vs Non-Referable)", fontsize=13, fontweight="bold")
    tick_marks_t = np.arange(2)
    axes[1].set_xticks(tick_marks_t)
    axes[1].set_xticklabels(CLASS_NAMES_TRIAGE)
    axes[1].set_yticks(tick_marks_t)
    axes[1].set_yticklabels(CLASS_NAMES_TRIAGE)
    axes[1].set_ylabel("True Clinical Status", fontsize=11)
    axes[1].set_xlabel("Predicted Clinical Status", fontsize=11)

    thresh1 = cm_tri.max() / 2.0
    for i in range(2):
        for j in range(2):
            axes[1].text(
                j, i, format(cm_tri[i, j], "d"),
                ha="center", va="center",
                color="white" if cm_tri[i, j] > thresh1 else "black",
                fontweight="bold"
            )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Dual confusion matrices saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Multi-Task FPN Swin V2")
    parser.add_argument("--weights", type=str, default=None, help="Path to checkpoint")
    parser.add_argument("--outdir", type=str, default="evaluation_results_multitask_fpn", help="Output directory")
    parser.add_argument("--max_batches", type=int, default=None, help="Maximum validation batches to evaluate (None for full evaluation)")
    parser.add_argument("--preprocess", type=str, default="raw", choices=["raw", "ben_graham", "clahe"], help="Fundus preprocessing used in training")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"], help="Evaluation split: val (model selection) or test (final results)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print("MULTI-TASK FPN SWIN TRANSFORMER V2 - CLINICAL VALIDATION")
    print(f"Device: {device}")
    print("=" * 70)

    # Load Model
    model = SwinV2_FPN_MultiTask(pretrained_backbone=False)
    weights_path = Path(args.weights) if args.weights else None
    if weights_path is None or not weights_path.exists():
        candidates = [
            PROJECT_ROOT / "models" / "best_model_multitask_fpn.pth",
            PROJECT_ROOT / "models" / "best_model_20epoch_resumed.pth",
            PROJECT_ROOT / "best_model_20epoch_resumed.pth",
        ]
        for c in candidates:
            if c.exists():
                weights_path = c
                break

    if weights_path and weights_path.exists():
        print(f"Loading weights from: {weights_path}")
        model.load_pretrained_weights(weights_path)
    else:
        print("[Warning] No checkpoint found. Running in demonstration mode.")

    model.to(device)
    model.eval()

    # Load Validation Set
    print(f"Images: {assert_split_images_present()}")
    try:
        val_loader = get_eval_loader(args.split, batch_size=8, num_workers=0, preprocess_mode=args.preprocess)
        print(f"Loaded {args.split} set: {len(val_loader.dataset)} samples.")
    except Exception as e:
        print(f"Could not load validation dataloader: {e}")
        return

    all_sev_preds = []
    all_sev_targets = []
    all_tri_preds = []
    all_tri_targets = []

    print("\nRunning inference on validation set...")
    with torch.no_grad():
        for b_idx, (images, labels_sev) in enumerate(val_loader):
            if args.max_batches is not None and b_idx >= args.max_batches:
                break
            images = images.to(device)
            labels_sev = labels_sev.to(device)
            labels_tri = (labels_sev >= 2).long().to(device)

            outputs = model(images)
            s_preds = torch.argmax(outputs["severity_logits"], dim=1).cpu().numpy()
            t_preds = torch.argmax(outputs["triage_logits"], dim=1).cpu().numpy()

            all_sev_preds.extend(s_preds)
            all_sev_targets.extend(labels_sev.cpu().numpy())
            all_tri_preds.extend(t_preds)
            all_tri_targets.extend(labels_tri.cpu().numpy())

    s_targets = np.array(all_sev_targets)
    s_preds = np.array(all_sev_preds)
    t_targets = np.array(all_tri_targets)
    t_preds = np.array(all_tri_preds)

    # Compute Metrics
    sev_acc = accuracy_score(s_targets, s_preds)
    sev_qwk = cohen_kappa_score(s_targets, s_preds, weights="quadratic")
    cm_sev = confusion_matrix(s_targets, s_preds, labels=list(range(5)))

    tri_acc = accuracy_score(t_targets, t_preds)
    cm_tri = confusion_matrix(t_targets, t_preds, labels=[0, 1])
    tn, fp, fn, tp = cm_tri.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    print("\n" + "=" * 65)
    print("CLINICAL EVALUATION REPORT: DUAL-HEAD MULTI-TASK FPN SWIN V2")
    print("=" * 65)
    print("TASK 1: CLINICAL TRIAGE (REFERABLE DR SCREENING)")
    print("-" * 65)
    print(f"  Triage Accuracy:        {tri_acc * 100:.2f}%")
    print(f"  Clinical Sensitivity:   {sensitivity * 100:.2f}%  (Recall for Sight-Threatening DR)")
    print(f"  Clinical Specificity:   {specificity * 100:.2f}%  (True Negative Rate)")
    print("\nTASK 2: 5-STAGE SEVERITY GRADING")
    print("-" * 65)
    print(f"  Overall Accuracy:       {sev_acc * 100:.2f}%")
    print(f"  Quadratic Weighted Kappa: {sev_qwk:.4f}")
    print("\nClassification Report (Severity):")
    print(classification_report(s_targets, s_preds, labels=list(range(5)), target_names=CLASS_NAMES_SEVERITY, digits=4, zero_division=0))
    print("=" * 65)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    plot_dual_confusion_matrices(cm_sev, cm_tri, outdir / "dual_confusion_matrices.png")

    import json
    import pandas as pd
    p_, r_, f_, sup_ = precision_recall_fscore_support(s_targets, s_preds, labels=list(range(5)), zero_division=0)
    report = {
        "split": args.split,
        "n_images": int(len(s_targets)),
        "weights": str(weights_path),
        "preprocess": args.preprocess,
        "n": int(len(s_targets)),
        "severity_accuracy": float(sev_acc),
        "severity_qwk": float(sev_qwk),
        "severity_macro_f1": float(np.mean(f_)),
        "per_class": {CLASS_NAMES_SEVERITY[i]: {"precision": float(p_[i]), "recall": float(r_[i]), "f1": float(f_[i]), "support": int(sup_[i])} for i in range(5)},
        "triage_accuracy": float(tri_acc),
        "triage_sensitivity": float(sensitivity),
        "triage_specificity": float(specificity),
        "triage_counts": {"tp": int(tp), "fn": int(fn), "tn": int(tn), "fp": int(fp)},
        "severity_confusion_matrix": cm_sev.tolist(),
        "triage_confusion_matrix": cm_tri.tolist(),
    }
    (outdir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.max_batches is None:
        ids = pd.read_csv(split_csv(args.split))["id_code"].tolist()
        pd.DataFrame({"id_code": ids, "true_grade": s_targets, "pred_grade": s_preds,
                      "true_referable": t_targets, "pred_referable": t_preds}).to_csv(outdir / f"{args.split}_predictions.csv", index=False)
    print(f"Metrics saved to: {outdir / 'metrics.json'}")


if __name__ == "__main__":
    main()
