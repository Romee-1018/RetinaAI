"""
src/model.py
=============================================================================
Diabetic Retinopathy Severity Grading using Swin Transformer V2
Single-Head Baseline Architecture

Features:
- Native 224x224 Swin Transformer V2 (swinv2_cr_tiny_ns_224.sw_in1k)
- Hierarchical shifted-window self-attention with cosine continuous relative position bias
- Multi-stage feature extraction across 4 hierarchical stages (96, 192, 384, 768 dims)
- Linear classification head for 5-stage ICDR severity grading

Authors:
  - Roman Uddin (AUIC-7994)
  - Urooj Mueed (AUIC-7927)
Department of Computing, Abasyn University Islamabad Campus
Supervisor: Dr. Sadaf Tanvir
=============================================================================
"""

import sys
from pathlib import Path
from typing import Optional, Dict, Any, Tuple

import torch
import torch.nn as nn
import timm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Native 224x224 SwinV2-CR variant (avoids 256x256 window mismatch)
MODEL_NAME = "swinv2_cr_tiny_ns_224.sw_in1k"
NUM_CLASSES = 5  # 5 ICDR Diabetic Retinopathy classes (0 to 4)


class DRSwinV2(nn.Module):
    """
    Swin Transformer V2 for Diabetic Retinopathy 5-stage severity classification.
    Serves as the rigorous comparative baseline against the proposed Multi-Task FPN model.
    """
    def __init__(
        self,
        model_name: str = MODEL_NAME,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        drop_rate: float = 0.2,
    ):
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes

        # Swin Transformer V2 backbone + classifier head
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes,
            in_chans=3,
            drop_rate=drop_rate,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass computing 5-class severity logits."""
        return self.backbone(x)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts penultimate pooled feature representation."""
        return self.backbone.forward_features(x)

    def freeze_backbone(self):
        """Freezes backbone stages 0-3 for linear head fine-tuning."""
        for name, param in self.backbone.named_parameters():
            if "head" not in name:
                param.requires_grad = False
        print("[DRSwinV2] Backbone parameters frozen.")

    def unfreeze_backbone(self):
        """Unfreezes all model parameters for full differential fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("[DRSwinV2] Full model unfrozen.")

    def count_parameters(self) -> Dict[str, float]:
        """Returns total and trainable parameter counts in Millions."""
        total = sum(p.numel() for p in self.parameters()) / 1e6
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad) / 1e6
        return {"total_m": total, "trainable_m": trainable}


def build_model(pretrained: bool = True, checkpoint_path: Optional[str] = None) -> DRSwinV2:
    """Builder function for the DRSwinV2 baseline model."""
    model = DRSwinV2(pretrained=pretrained)
    if checkpoint_path is not None:
        p = Path(checkpoint_path)
        if p.is_file():
            print(f"[build_model] Restoring checkpoint from {p.name}...")
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            model.load_state_dict(sd)
    model.eval()
    return model


if __name__ == "__main__":
    device = torch.device("cpu")
    model = build_model(pretrained=False).to(device)
    dummy_input = torch.randn(2, 3, 224, 224).to(device)

    with torch.no_grad():
        output = model(dummy_input)

    params = model.count_parameters()
    print("=" * 60)
    print("Swin Transformer V2 Baseline Architecture Self-Test:")
    print(f"  Model Variant:       {MODEL_NAME}")
    print(f"  Input Shape:         {dummy_input.shape}")
    print(f"  Output Shape:        {output.shape} (Expected [2, 5])")
    print(f"  Total Parameters:    {params['total_m']:.2f}M")
    print("=" * 60)

    assert output.shape == (2, 5), f"Expected (2, 5), got {output.shape}"
    print("Model test passed successfully.")
