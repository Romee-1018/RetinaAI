
from pathlib import Path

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
)

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'src'))

try:
    from src.dataset import get_dataloaders, get_eval_loader
    from src.model import build_model
except (ImportError, ModuleNotFoundError):
    from dataset import get_dataloaders, get_eval_loader
    from model import build_model


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "models"
    / "best_model_20epoch_resumed.pth"
)

OUTPUT_DIR = PROJECT_ROOT / "evaluation_results_20epoch_resumed"

BATCH_SIZE = 8
NUM_WORKERS = 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR",
]


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

def load_trained_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{CHECKPOINT_PATH}"
        )

    print("Creating model architecture...")

    model = build_model(pretrained=False)

    print("Loading trained checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    print("Model loaded successfully.")

    print(
        f"Checkpoint epoch: "
        f"{checkpoint.get('epoch', 'unknown')}"
    )

    print(
        f"Best validation accuracy: "
        f"{checkpoint.get('best_val_acc', 'unknown')}"
    )

    return model


# ============================================================
# RUN INFERENCE
# ============================================================

@torch.no_grad()
def run_inference(model, val_loader):

    all_labels = []
    all_predictions = []

    print("\nRunning inference on validation set...")

    for batch_number, (images, labels) in enumerate(
        val_loader,
        start=1
    ):

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        all_labels.extend(
            labels.numpy().tolist()
        )

        all_predictions.extend(
            predictions.cpu().numpy().tolist()
        )

        if batch_number % 10 == 0:

            print(
                f"Processed batch {batch_number}/"
                f"{len(val_loader)}"
            )

    return (
        np.array(all_labels),
        np.array(all_predictions),
    )


# ============================================================
# CALCULATE METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    qwk = cohen_kappa_score(
        y_true,
        y_pred,
        weights="quadratic",
    )

    precision_macro, recall_macro, f1_macro, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )
    )

    precision_weighted, recall_weighted, f1_weighted, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0,
        )
    )

    precision_class, recall_class, f1_class, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=[0, 1, 2, 3, 4],
            average=None,
            zero_division=0,
        )
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3, 4],
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )

    return {
        "accuracy": accuracy,
        "qwk": qwk,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
        "precision_class": precision_class,
        "recall_class": recall_class,
        "f1_class": f1_class,
        "support": support,
        "report": report,
    }


# ============================================================
# PRINT RESULTS
# ============================================================

def print_results(metrics):

    print("\n" + "=" * 65)
    print("PHASE 6 - MODEL EVALUATION RESULTS")
    print("=" * 65)

    print(
        f"Overall Accuracy          : "
        f"{metrics['accuracy']:.4f} "
        f"({metrics['accuracy'] * 100:.2f}%)"
    )

    print(
        f"Quadratic Weighted Kappa : "
        f"{metrics['qwk']:.4f}"
    )

    print(
        f"Macro Precision          : "
        f"{metrics['precision_macro']:.4f}"
    )

    print(
        f"Macro Recall             : "
        f"{metrics['recall_macro']:.4f}"
    )

    print(
        f"Macro F1-score           : "
        f"{metrics['f1_macro']:.4f}"
    )

    print(
        f"Weighted Precision       : "
        f"{metrics['precision_weighted']:.4f}"
    )

    print(
        f"Weighted Recall          : "
        f"{metrics['recall_weighted']:.4f}"
    )

    print(
        f"Weighted F1-score        : "
        f"{metrics['f1_weighted']:.4f}"
    )

    print("\nPer-Class Performance:")
    print("-" * 65)

    for i, class_name in enumerate(CLASS_NAMES):

        print(
            f"{i} - {class_name:<18} "
            f"Precision: {metrics['precision_class'][i]:.4f}  "
            f"Recall: {metrics['recall_class'][i]:.4f}  "
            f"F1: {metrics['f1_class'][i]:.4f}  "
            f"Support: {metrics['support'][i]}"
        )

    print("\nClassification Report:")
    print("-" * 65)

    print(metrics["report"])


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(y_true, y_pred, metrics):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    report_path = (
        OUTPUT_DIR
        / "classification_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "Diabetic Retinopathy - Model Evaluation\n"
        )

        file.write("=" * 60 + "\n\n")

        file.write(
            f"Overall Accuracy: "
            f"{metrics['accuracy']:.4f}\n"
        )

        file.write(
            f"Quadratic Weighted Kappa: "
            f"{metrics['qwk']:.4f}\n"
        )

        file.write(
            f"Macro Precision: "
            f"{metrics['precision_macro']:.4f}\n"
        )

        file.write(
            f"Macro Recall: "
            f"{metrics['recall_macro']:.4f}\n"
        )

        file.write(
            f"Macro F1-score: "
            f"{metrics['f1_macro']:.4f}\n"
        )

        file.write(
            f"Weighted F1-score: "
            f"{metrics['f1_weighted']:.4f}\n\n"
        )

        file.write("Classification Report\n")
        file.write("-" * 60 + "\n")
        file.write(metrics["report"])

    # --------------------------------------------------------
    # Predictions CSV
    # --------------------------------------------------------

    predictions_df = pd.DataFrame(
        {
            "true_label": y_true,
            "predicted_label": y_pred,
        }
    )

    predictions_path = (
        OUTPUT_DIR
        / f"{SPLIT}_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False,
    )

    # --------------------------------------------------------
    # Confusion Matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3, 4],
    )

    cm_path = (
        OUTPUT_DIR
        / "confusion_matrix.npy"
    )

    np.save(
        cm_path,
        cm
    )

    # --------------------------------------------------------
    # Confusion Matrix PNG
    # --------------------------------------------------------

    plt.figure(figsize=(8, 6))

    plt.imshow(cm)

    plt.title(
        f"Confusion Matrix - APTOS {SPLIT.capitalize()} Set"
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    plt.xticks(
        range(5),
        CLASS_NAMES,
        rotation=45,
        ha="right",
    )

    plt.yticks(
        range(5),
        CLASS_NAMES,
    )

    for i in range(5):

        for j in range(5):

            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
            )

    plt.colorbar()

    plt.tight_layout()

    cm_png_path = (
        OUTPUT_DIR
        / "confusion_matrix.png"
    )

    plt.savefig(
        cm_png_path,
        dpi=150,
    )

    plt.close()

    # --------------------------------------------------------
    # Print saved locations
    # --------------------------------------------------------

    print("\nResults saved successfully:")

    print(
        f"Classification report: "
        f"{report_path}"
    )

    print(
        f"Predictions CSV       : "
        f"{predictions_path}"
    )

    print(
        f"Confusion matrix      : "
        f"{cm_png_path}"
    )

    print(
        f"Confusion matrix data : "
        f"{cm_path}"
    )


# ============================================================
# MAIN
# ============================================================

SPLIT = "val"


def write_summary(y_true, y_pred):
    """Compact metrics (with the referral decision derived from the grade) in summary.json."""
    import json
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])
    ref_t, ref_p = np.asarray(y_true) >= 2, np.asarray(y_pred) >= 2
    tp, pos = int((ref_t & ref_p).sum()), int(ref_t.sum())
    tn, neg = int((~ref_t & ~ref_p).sum()), int((~ref_t).sum())
    _, _, f1m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    summary = {"split": SPLIT, "weights": str(CHECKPOINT_PATH), "n_images": int(len(y_true)),
               "accuracy": float(accuracy_score(y_true, y_pred)),
               "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
               "macro_f1": float(f1m), "sens": tp / pos, "spec": tn / neg,
               "tp": tp, "pos": pos, "tn": tn, "neg": neg, "cm": cm.tolist()}
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


def main():
    import argparse
    global CHECKPOINT_PATH, OUTPUT_DIR, SPLIT
    parser = argparse.ArgumentParser(description="Evaluate the single-head baseline")
    parser.add_argument("--weights", type=str, default=None, help="Checkpoint (default models/best_model_20epoch_resumed.pth)")
    parser.add_argument("--outdir", type=str, default=None, help="Output folder")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"],
                        help="val (model selection) or test (final results)")
    args = parser.parse_args()
    if args.weights:
        CHECKPOINT_PATH = Path(args.weights)
    if args.outdir:
        OUTPUT_DIR = Path(args.outdir)
    SPLIT = args.split

    print("=" * 65)
    print("Phase 6 - Model Evaluation")
    print("Diabetic Retinopathy Severity Grading")
    print("=" * 65)

    # 1. Load validation data

    print("\nLoading validation dataset...")

    val_loader = get_eval_loader(
        SPLIT,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    print(
        f"Validation images: "
        f"{len(val_loader.dataset)}"
    )

    # 2. Load trained model

    model = load_trained_model()

    # 3. Run inference

    y_true, y_pred = run_inference(
        model,
        val_loader,
    )

    # 4. Calculate metrics

    metrics = calculate_metrics(
        y_true,
        y_pred,
    )

    # 5. Print results

    print_results(metrics)

    # 6. Save results

    save_results(
        y_true,
        y_pred,
        metrics,
    )
    write_summary(y_true, y_pred)

    print("\n" + "=" * 65)
    print("PHASE 6 COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()