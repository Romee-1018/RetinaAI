"""
src/model_fpn_multitask.py
=============================================================================
Novel Swin Transformer V2 with Feature Pyramid Network (FPN) & Multi-Task Heads
For Diabetic Retinopathy Clinical Triage & Severity Grading

Key Innovations:
1. Multi-Stage Feature Extraction: Taps all 4 hierarchical stages of Swin V2:
   - Stage 1 (56x56, 96 dims): Captures microaneurysms and capillary bleeds.
   - Stage 2 (28x28, 192 dims): Captures blot hemorrhages and hard exudates.
   - Stage 3 (14x14, 384 dims): Captures venous beading and soft cotton wool spots.
   - Stage 4 (7x7, 768 dims): Captures global context and neovascularization.
2. Top-Down Feature Pyramid Network (FPN):
   - Lateral 1x1 convolutions map all stages to a unified 256-dim feature space.
   - Top-down bilinear upsampling + element-wise skip connections fuse deep
     semantic context with high-resolution spatial lesion coordinates.
   - 3x3 anti-aliasing convolutions eliminate upsampling boundary artifacts.
3. Multi-Task Learning (Dual Heads):
   - Head 1 (Clinical Triage): Binary classification (Non-Referable vs Referable DR).
   - Head 2 (Severity Grading): 5-class ordinal classification (Stages 0 to 4).
4. Backbone Weight Transfer Utility:
   - Initializes Swin stages directly from the trained baseline checkpoint.

Authors:
  - Roman Uddin (AUIC-7994)
  - Urooj Mueed (AUIC-7927)
Department of Computing, Abasyn University Islamabad Campus
Supervisor: Dr. Sadaf Tanvir
=============================================================================
"""

import sys
from pathlib import Path
from typing import Dict, Tuple, List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import re
import timm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

BACKBONE_NAME = "swinv2_cr_tiny_ns_224.sw_in1k"
FPN_OUT_CHANNELS = 256


class FeaturePyramidNetwork(nn.Module):
    """
    Top-Down Feature Pyramid Network with lateral skip connections.
    Fuses multi-scale feature maps from Swin stages:
        C1: (B, 96,  56, 56)
        C2: (B, 192, 28, 28)
        C3: (B, 384, 14, 14)
        C4: (B, 768,  7,  7)
    Outputs:
        P1, P2, P3, P4 all with channel dimension 256.
    """
    def __init__(
        self,
        in_channels_list: List[int] = [96, 192, 384, 768],
        out_channels: int = FPN_OUT_CHANNELS,
    ):
        super().__init__()
        c1, c2, c3, c4 = in_channels_list

        # Lateral 1x1 convolutions to project all stages to out_channels
        self.lateral_c4 = nn.Conv2d(c4, out_channels, kernel_size=1)
        self.lateral_c3 = nn.Conv2d(c3, out_channels, kernel_size=1)
        self.lateral_c2 = nn.Conv2d(c2, out_channels, kernel_size=1)
        self.lateral_c1 = nn.Conv2d(c1, out_channels, kernel_size=1)

        # Smooth 3x3 convolutions to reduce aliasing from upsampling
        self.smooth_p4 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.smooth_p3 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.smooth_p2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.smooth_p1 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(
        self,
        c1: torch.Tensor,
        c2: torch.Tensor,
        c3: torch.Tensor,
        c4: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Top-down pathway
        p4 = self.lateral_c4(c4)

        p3 = self.lateral_c3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.lateral_c2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.lateral_c1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False)

        # Anti-aliasing smoothing
        p4 = self.smooth_p4(p4)
        p3 = self.smooth_p3(p3)
        p2 = self.smooth_p2(p2)
        p1 = self.smooth_p1(p1)

        return p1, p2, p3, p4


class SwinV2_FPN_MultiTask(nn.Module):
    """
    Swin Transformer V2 + Feature Pyramid Network + Multi-Task Clinical Heads.
    """
    def __init__(
        self,
        backbone_name: str = BACKBONE_NAME,
        num_classes_severity: int = 5,
        num_classes_triage: int = 2,
        fpn_dim: int = FPN_OUT_CHANNELS,
        pretrained_backbone: bool = True,
        dropout_rate: float = 0.3,
    ):
        super().__init__()
        # Load Swin Transformer V2 backbone (features only)
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained_backbone,
            features_only=True,
        )

        # Feature channels of the 4 Swin stages: [96, 192, 384, 768]
        feature_info = self.backbone.feature_info
        in_channels = [info["num_chs"] for info in feature_info]
        self.in_channels = in_channels

        # Multi-scale FPN module
        self.fpn = FeaturePyramidNetwork(in_channels_list=in_channels, out_channels=fpn_dim)

        # Global average pooling
        self.gap = nn.AdaptiveAvgPool2d(1)

        # Multi-scale fused embedding: 4 pyramid levels * 256 = 1024 dims
        fused_dim = fpn_dim * 4

        # Shared representation bottleneck
        self.shared_bottleneck = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )

        # Head 1: Clinical Triage (Referable DR vs Non-Referable DR)
        self.head_triage = nn.Sequential(
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(128, num_classes_triage),
        )

        # Head 2: Ordinal Severity Grading (5 DR Stages)
        self.head_severity = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes_severity),
        )

    def extract_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs the Swin Transformer V2 backbone and returns 4 stage feature maps."""
        features = self.backbone(x)
        # timm features_only returns list of 4 feature maps in NCHW format
        c1, c2, c3, c4 = features
        return c1, c2, c3, c4

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass yielding:
            triage_logits: [B, 2] (Class 0: Non-Referable, Class 1: Referable)
            severity_logits: [B, 5] (Stage 0 to 4)
            pyramid_features: Dict of P1, P2, P3, P4 for explainability and inspection
        """
        c1, c2, c3, c4 = self.extract_features(x)
        p1, p2, p3, p4 = self.fpn(c1, c2, c3, c4)

        # Global average pool each pyramid scale
        v1 = self.gap(p1).flatten(1)  # [B, 256]
        v2 = self.gap(p2).flatten(1)  # [B, 256]
        v3 = self.gap(p3).flatten(1)  # [B, 256]
        v4 = self.gap(p4).flatten(1)  # [B, 256]

        # Multi-scale concatenated feature descriptor
        fused = torch.cat([v1, v2, v3, v4], dim=1)  # [B, 1024]

        # Shared bottleneck
        bottleneck = self.shared_bottleneck(fused)  # [B, 512]

        # Dual head predictions
        triage_logits = self.head_triage(bottleneck)      # [B, 2]
        severity_logits = self.head_severity(bottleneck)  # [B, 5]

        return {
            "triage_logits": triage_logits,
            "severity_logits": severity_logits,
            "p1": p1,
            "p2": p2,
            "p3": p3,
            "p4": p4,
            "bottleneck": bottleneck,
        }

    def load_backbone_weights(self, checkpoint_path: Union[str, Path]):
        """
        Warm-starts the transformer backbone from the trained baseline checkpoint.
        Transfers all learned retinal features into stages 1-4.
        """
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

        print(f"[SwinV2_FPN_MultiTask] Transferring weights from {checkpoint_path.name}...")
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

        # Filter backbone weights matching our feature extractor
        backbone_dict = {}
        transferred_count = 0
        # The baseline names its stages "stages.N"; the features_only backbone
        # used here names them "stages_N". Map the keys so the weights really load.
        own_keys = set(self.backbone.state_dict().keys())
        for k, v in state_dict.items():
            if k.startswith("backbone.") and not k.startswith("backbone.head"):
                key_in_model = re.sub(r"^stages\.(\d+)\.", lambda mt: f"stages_{mt.group(1)}.", k[len("backbone."):])
                if key_in_model in own_keys:
                    backbone_dict[key_in_model] = v

        missing, unexpected = self.backbone.load_state_dict(backbone_dict, strict=False)
        transferred_count = len(backbone_dict)
        print(
            f"[SwinV2_FPN_MultiTask] Transferred {transferred_count} of {len(own_keys)} backbone tensors "
            f"({len(missing)} left at their initial values)."
        )
        if transferred_count < 0.9 * len(own_keys):
            raise RuntimeError("Backbone warm start failed: most weights did not match.")
        return transferred_count

    def load_pretrained_weights(self, checkpoint_path: Union[str, Path]):
        """
        Intelligently loads weights from either:
        1. Full Multi-Task FPN checkpoint: Restores backbone, FPN lateral/smooth convs,
           shared bottleneck, and dual clinical heads.
        2. Single-Head Baseline checkpoint: Transfers pre-trained backbone stages 1-4.
        """
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

        # Detect whether this checkpoint contains FPN and Multi-Task head weights
        has_fpn_heads = (
            "head_severity.0.weight" in state_dict
            or "head_severity.3.weight" in state_dict
            or "fpn.lateral_c4.weight" in state_dict
        )

        if has_fpn_heads:
            print(f"[SwinV2_FPN_MultiTask] Restoring complete multi-task FPN weights from {checkpoint_path.name}...")
            missing, unexpected = self.load_state_dict(state_dict, strict=False)
            print(f"[SwinV2_FPN_MultiTask] Checkpoint loaded successfully. Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}.")
            return len(state_dict)
        else:
            print(f"[SwinV2_FPN_MultiTask] Checkpoint is single-head baseline. Transferring backbone weights only...")
            return self.load_backbone_weights(checkpoint_path)


def build_multitask_fpn_model(pretrained_backbone: bool = True, checkpoint_to_load: Optional[str] = None):
    """Builder function for the Multi-Task FPN Swin V2 model."""
    model = SwinV2_FPN_MultiTask(pretrained_backbone=pretrained_backbone)
    if checkpoint_to_load is not None:
        model.load_pretrained_weights(checkpoint_to_load)
    return model


if __name__ == "__main__":
    device = torch.device("cpu")
    model = build_multitask_fpn_model(pretrained_backbone=False).to(device)
    dummy = torch.randn(2, 3, 224, 224).to(device)

    out = model(dummy)
    print("SwinV2_FPN_MultiTask Architecture Self-Test:")
    print(f"  Input Shape:          {dummy.shape}")
    print(f"  Triage Logits:        {out['triage_logits'].shape}  (Batch, 2)")
    print(f"  Severity Logits:      {out['severity_logits'].shape} (Batch, 5)")
    print(f"  FPN P1 Shape:         {out['p1'].shape} (High-res lesion scale)")
    print(f"  FPN P4 Shape:         {out['p4'].shape} (Deep semantic context scale)")
    print("Multi-Task FPN Model self-test passed successfully.")
