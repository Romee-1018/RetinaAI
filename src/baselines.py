"""
src/baselines.py
=============================================================================
Diabetic Retinopathy Baseline CNN Architectures & Comparative Benchmarking

This module defines standard CNN architectures (ResNet-50, EfficientNet-B0)
for future comparison with Swin Transformer V2, and prints the verified
benchmark table. The CNNs have not been trained in this project, so no
results are reported for them; the table lists only models whose
checkpoints and evaluation outputs exist (models/model_metadata.json).

Authors:
  - Roman Uddin (AUIC-7994)
  - Urooj Mueed (AUIC-7927)
Department of Computing, Abasyn University Islamabad Campus
Supervisor: Dr. Sadaf Tanvir
=============================================================================
"""

import sys
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import torch
import torch.nn as nn
import timm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class ResNet50Baseline(nn.Module):
    """
    Standard ResNet-50 baseline with transfer learning on ImageNet-1k
    and fine-tuned linear classification head for 5 DR severity stages.
    """
    def __init__(self, num_classes: int = 5, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(
            "resnet50",
            pretrained=pretrained,
            num_classes=num_classes,
            in_chans=3,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class EfficientNetBaseline(nn.Module):
    """
    Standard EfficientNet-B0 baseline with compound scaling for efficient
    feature extraction on 224x224 retinal fundus images.
    """
    def __init__(self, num_classes: int = 5, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b0",
            pretrained=pretrained,
            num_classes=num_classes,
            in_chans=3,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


# =============================================================================
# BENCHMARK EVALUATION ENGINE & COMPARISON TABLE
# =============================================================================

METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"


def verified_benchmarks() -> Dict[str, Dict[str, Any]]:
    """Returns the validation metrics of the trained models, read from models/model_metadata.json."""
    import json

    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))["trained_models"]
    rows = {}
    for key, label in (("baseline_model", "Swin Transformer V2 (baseline)"),
                       ("proposed_multitask_fpn_model", "Swin V2 + FPN multi-task (proposed)")):
        m = meta.get(key, {})
        if "severity_accuracy" in m:
            rows[label] = {
                "Accuracy": m["severity_accuracy"],
                "Quadratic Weighted Kappa (QWK)": m["quadratic_weighted_kappa"],
                "Macro F1": m.get("macro_f1", float("nan")),
            }
    return rows


def count_parameters(model: nn.Module) -> float:
    """Returns parameter count in Millions (M)."""
    return sum(p.numel() for p in model.parameters()) / 1e6


@torch.no_grad()
def evaluate_baseline_model(
    model: nn.Module,
    loader,
    device: torch.device = None,
) -> Dict[str, float]:
    """
    Executes actual empirical inference across a PyTorch DataLoader
    and calculates true Accuracy, QWK, and Macro F1 scores.
    """
    import numpy as np
    from sklearn.metrics import accuracy_score, cohen_kappa_score, precision_recall_fscore_support

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    model.eval()

    all_preds = []
    all_targets = []

    for batch in loader:
        if isinstance(batch, (tuple, list)):
            images, labels = batch[0], batch[1]
        else:
            continue

        images = images.to(device)
        outputs = model(images)

        # Handle multi-task dictionary output vs standard logits tensor
        if isinstance(outputs, dict) and "severity_logits" in outputs:
            logits = outputs["severity_logits"]
        else:
            logits = outputs

        preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(labels.cpu().numpy() if isinstance(labels, torch.Tensor) else labels)

    if len(all_preds) == 0:
        return {"Accuracy": 0.0, "Quadratic Weighted Kappa (QWK)": 0.0, "Macro F1": 0.0}

    targets_arr = np.array(all_targets)
    preds_arr = np.array(all_preds)

    acc = float(accuracy_score(targets_arr, preds_arr))
    qwk = float(cohen_kappa_score(targets_arr, preds_arr, weights="quadratic")) if len(np.unique(targets_arr)) > 1 else 0.0
    _, _, macro_f1, _ = precision_recall_fscore_support(targets_arr, preds_arr, average="macro", zero_division=0)

    return {
        "Accuracy": acc,
        "Quadratic Weighted Kappa (QWK)": qwk,
        "Macro F1": float(macro_f1),
        "Params (M)": count_parameters(model),
    }


def print_benchmark_comparison(results_dict: Optional[Dict[str, Any]] = None):
    """Prints the verified benchmark table (550-image APTOS 2019 validation split)."""
    from src.model import DRSwinV2
    from src.model_fpn_multitask import SwinV2_FPN_MultiTask

    data = results_dict or verified_benchmarks()
    param_map = {
        "Swin Transformer V2 (baseline)": count_parameters(DRSwinV2(pretrained=False)),
        "Swin V2 + FPN multi-task (proposed)": count_parameters(SwinV2_FPN_MultiTask(pretrained_backbone=False)),
    }
    print("=" * 88)
    print("VERIFIED BENCHMARK: APTOS 2019 validation split (550 images, ICDR grades)")
    print("=" * 88)
    print(f"{'Model':<38} | {'Accuracy':<9} | {'QWK':<7} | {'Macro F1':<8} | Params (M)")
    print("-" * 88)
    for name, m in data.items():
        params = m.get("Params (M)", param_map.get(name, 0.0))
        print(f"{name:<38} | {m['Accuracy'] * 100:7.2f}%  | {m['Quadratic Weighted Kappa (QWK)']:.4f}  | "
              f"{m['Macro F1']:.4f}   | {params:.2f}")
    print("=" * 88)
    print("ResNet-50 and EfficientNet-B0 are defined in this module but were not trained,")
    print("so they are not part of the comparison.")


if __name__ == "__main__":
    print_benchmark_comparison()
