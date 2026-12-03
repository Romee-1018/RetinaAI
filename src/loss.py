"""
src/loss.py
=============================================================================
Composite Multi-Task Ordinal Focal Loss Engine for Diabetic Retinopathy

Designed to solve:
1. Sight-Threatening Triage Sensitivity (Binary Focal Loss on Referable DR).
2. Extreme Class Imbalance (Class-Weighted Focal Loss on 5 DR Stages).
3. Ordinal Distance Awareness (Quadratic Ordinal Penalty Loss directly
   embedding the Quadratic Weighted Kappa clinical penalty into gradients).

Authors:
  - Roman Uddin (AUIC-7994)
  - Urooj Mueed (AUIC-7927)
Department of Computing, Abasyn University Islamabad Campus
Supervisor: Dr. Sadaf Tanvir
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional


class BinaryFocalLoss(nn.Module):
    """
    Binary Focal Loss for Clinical Triage (Referable vs Non-Referable DR).
    Heavily penalizes false negatives on vision-threatening cases.
    """
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: [B, 1] or [B, 2], targets: [B]
        if logits.shape[-1] == 2:
            ce_loss = F.cross_entropy(logits, targets, reduction="none")
            p = torch.exp(-ce_loss)
            # targets is binary tensor [B] (0: Non-Referable, 1: Referable)
            # Apply alpha weighting: alpha for referable class 1, (1 - alpha) for class 0
            targets_f = targets.float()
            alpha_t = targets_f * self.alpha + (1.0 - targets_f) * (1.0 - self.alpha)
            focal_loss = alpha_t * ((1.0 - p) ** self.gamma) * ce_loss
        else:
            probs = torch.sigmoid(logits.squeeze(-1))
            targets = targets.float()
            bce_loss = F.binary_cross_entropy_with_logits(logits.squeeze(-1), targets, reduction="none")
            p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
            alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
            focal_loss = alpha_t * ((1.0 - p_t) ** self.gamma) * bce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class MultiClassFocalLoss(nn.Module):
    """
    Multi-Class Focal Loss with Class-Frequency Weighting to counter severe DR imbalance.
    """
    def __init__(
        self,
        num_classes: int = 5,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.reduction = reduction
        # Default inverse class frequency weights derived from APTOS 2019 distribution
        if alpha is None:
            # Classes: [No DR, Mild, Moderate, Severe, Proliferative]
            # Inverse frequencies normalized: [0.35, 1.30, 0.65, 2.50, 1.60]
            self.register_buffer("alpha", torch.tensor([0.35, 1.30, 0.65, 2.50, 1.60], dtype=torch.float32))
        else:
            self.register_buffer("alpha", alpha)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: [B, num_classes], targets: [B]
        probs = F.softmax(logits, dim=1)
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

        alpha_t = self.alpha[targets] if self.alpha is not None else 1.0
        focal_loss = alpha_t * ((1.0 - p_t) ** self.gamma) * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class QuadraticOrdinalPenaltyLoss(nn.Module):
    """
    Quadratic Ordinal Distance Penalty:
    In medical DR grading, misclassifying Stage 0 as Stage 4 is far worse than
    misclassifying Stage 0 as Stage 1. This loss penalizes expected severity distance
    quadratically, directly mirroring Quadratic Weighted Kappa (QWK) in backprop:
    
        L_ord = E_{c ~ p} [ (c - target)^2 ]
    """
    def __init__(self, num_classes: int = 5, reduction: str = "mean", normalize_squared: bool = False):
        super().__init__()
        self.num_classes = num_classes
        self.reduction = reduction
        self.normalize_squared = normalize_squared
        self.register_buffer("class_indices", torch.arange(num_classes, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: [B, 5], targets: [B] (int values 0-4)
        probs = F.softmax(logits, dim=1)  # [B, 5]
        targets_f = targets.float().unsqueeze(1)  # [B, 1]

        # Ensure class_indices matches device and dtype
        class_indices = self.class_indices.to(device=logits.device, dtype=probs.dtype)

        # Squared ordinal distance matrix: (c - target)^2
        distances = (class_indices.unsqueeze(0) - targets_f) ** 2  # [B, 5]
        
        # Expected quadratic distance under predicted probability distribution
        # Normalizing by (num_classes - 1) preserves gradient scale for ordinal guidance
        divisor = float((self.num_classes - 1) ** 2) if self.normalize_squared else float(self.num_classes - 1)
        ordinal_penalty = torch.sum(probs * distances, dim=1) / max(divisor, 1.0)

        if self.reduction == "mean":
            return ordinal_penalty.mean()
        elif self.reduction == "sum":
            return ordinal_penalty.sum()
        return ordinal_penalty


class CompositeMultiTaskLoss(nn.Module):
    """
    Full Multi-Task Loss combining Clinical Triage and Ordinal Severity Grading:
    
        L_total = lambda_triage * L_triage + lambda_grade * (L_focal + beta_ord * L_ord)
    """
    def __init__(
        self,
        lambda_triage: float = 0.4,
        lambda_grade: float = 1.0,
        beta_ordinal: float = 0.5,
    ):
        super().__init__()
        self.lambda_triage = lambda_triage
        self.lambda_grade = lambda_grade
        self.beta_ordinal = beta_ordinal

        self.triage_loss_fn = BinaryFocalLoss(alpha=0.75, gamma=2.0)
        self.grade_focal_fn = MultiClassFocalLoss(gamma=2.0)
        self.grade_ordinal_fn = QuadraticOrdinalPenaltyLoss()

    def forward(
        self,
        triage_logits: torch.Tensor,
        grade_logits: torch.Tensor,
        targets_grade: torch.Tensor,
        targets_triage: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        targets_grade: [B] containing severity stages 0, 1, 2, 3, 4
        targets_triage: Optional [B] binary tensor (0 for Stage 0-1, 1 for Stage 2-4).
                        If None, computed automatically from targets_grade >= 2.
        """
        if targets_triage is None:
            # Referable DR: Stage >= 2 (Moderate, Severe, Proliferative)
            targets_triage = (targets_grade >= 2).long()

        loss_triage = self.triage_loss_fn(triage_logits, targets_triage)
        loss_focal = self.grade_focal_fn(grade_logits, targets_grade)
        loss_ordinal = self.grade_ordinal_fn(grade_logits, targets_grade)

        loss_grade_total = loss_focal + self.beta_ordinal * loss_ordinal
        loss_total = self.lambda_triage * loss_triage + self.lambda_grade * loss_grade_total

        return {
            "loss_total": loss_total,
            "loss_triage": loss_triage,
            "loss_grade_focal": loss_focal,
            "loss_grade_ordinal": loss_ordinal,
            "loss_grade_total": loss_grade_total,
        }


if __name__ == "__main__":
    # Test loss function with dummy batch
    batch_size = 4
    t_logits = torch.randn(batch_size, 2)
    g_logits = torch.randn(batch_size, 5)
    labels = torch.tensor([0, 2, 3, 4], dtype=torch.long)

    criterion = CompositeMultiTaskLoss()
    losses = criterion(t_logits, g_logits, labels)
    print("Multi-Task Loss Self-Test:")
    for k, v in losses.items():
        print(f"  {k:<20}: {v.item():.4f}")
    assert losses["loss_total"].item() > 0
    print("Loss engine self-test passed successfully.")
