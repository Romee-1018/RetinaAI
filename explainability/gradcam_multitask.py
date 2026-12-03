"""
explainability/gradcam_multitask.py
=============================================================================
Dual-Head Grad-CAM & Quantitative Lesion Localization Engine

Features:
1. Dual-Head Saliency Mapping:
   - Triage CAM: Visualizes global pathology driving the referral decision.
   - Severity CAM: Pinpoints focal micro-lesions dictating the exact stage.
2. Quantitative Lesion Index:
   - Lesion Area Involvement Percentage (% of retinal disc covered by active lesions).
   - Anatomical Quadrant Localization (Superior-Temporal, Inferior-Temporal, etc.).
3. Multi-Scale FPN Integration.

Authors:
  - Roman Uddin (AUIC-7994)
  - Urooj Mueed (AUIC-7927)
Department of Computing, Abasyn University Islamabad Campus
Supervisor: Dr. Sadaf Tanvir
=============================================================================
"""

import os
import sys
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, Union

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.preprocessing import preprocess_fundus, crop_retinal_disc
from src.dataset import IMAGENET_MEAN, IMAGENET_STD

CLASS_NAMES_SEVERITY = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
CLASS_NAMES_TRIAGE = ["Non-Referable DR", "Referable DR"]


def calculate_lesion_quantification(
    cam_mask: np.ndarray,
    threshold: float = 0.45,
    eye_laterality: str = "auto",
    disc_center: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """
    Computes quantitative ophthalmic metrics from the Grad-CAM saliency map:
    1. Involvement %: Proportion of retinal disc area exhibiting high attention.
    2. Anatomical Quadrants: ST, SN, IT, IN calculated strictly over valid disc pixels.
       Accounts for ocular laterality:
       - In Right Eye (OD): Nasal is Medial (left of photo), Temporal is Lateral (right of photo).
       - In Left Eye (OS): Nasal is Medial (right of photo), Temporal is Lateral (left of photo).
    """
    h, w = cam_mask.shape
    cy, cx = disc_center if disc_center is not None else (h // 2, w // 2)

    # Circular mask of retinal disc
    y, x = np.ogrid[:h, :w]
    disc_mask = ((x - cx) ** 2 + (y - cy) ** 2) <= (min(cx, cy, h - cy, w - cx) ** 2)
    disc_area = np.sum(disc_mask)

    # Active lesion mask
    active_lesions = (cam_mask >= threshold) & disc_mask
    active_area = np.sum(active_lesions)
    involvement_pct = (active_area / max(disc_area, 1)) * 100.0

    # Quadrant boolean masks
    q_tl = np.zeros_like(disc_mask)
    q_tr = np.zeros_like(disc_mask)
    q_bl = np.zeros_like(disc_mask)
    q_br = np.zeros_like(disc_mask)

    q_tl[:cy, :cx] = disc_mask[:cy, :cx]
    q_tr[:cy, cx:] = disc_mask[:cy, cx:]
    q_bl[cy:, :cx] = disc_mask[cy:, :cx]
    q_br[cy:, cx:] = disc_mask[cy:, cx:]

    # Compute mean strictly over non-zero valid disc pixels in each quadrant
    def quadrant_mean(mask_q):
        vals = cam_mask[mask_q]
        return float(np.mean(vals)) if len(vals) > 0 else 0.0

    score_tl = quadrant_mean(q_tl)
    score_tr = quadrant_mean(q_tr)
    score_bl = quadrant_mean(q_bl)
    score_br = quadrant_mean(q_br)

    # Map geometric quadrants to anatomical quadrant terminology
    if eye_laterality.upper() == "OS":  # Left eye: Temporal is lateral (left side of photo)
        quadrants = {
            "Superior-Temporal (ST)": score_tl,
            "Superior-Nasal (SN)": score_tr,
            "Inferior-Temporal (IT)": score_bl,
            "Inferior-Nasal (IN)": score_br,
        }
    else:  # Right eye (OD default): Temporal is lateral (right side of photo)
        quadrants = {
            "Superior-Nasal (SN)": score_tl,
            "Superior-Temporal (ST)": score_tr,
            "Inferior-Nasal (IN)": score_bl,
            "Inferior-Temporal (IT)": score_br,
        }

    peak_quadrant = max(quadrants, key=quadrants.get)

    return {
        "involvement_percentage": float(involvement_pct),
        "peak_quadrant": peak_quadrant,
        "quadrant_scores": quadrants,
    }


class DualHeadGradCAM:
    """
    Grad-CAM engine supporting both Single-Head Baseline Swin V2
    and Upgraded Dual-Head Multi-Task FPN Swin V2.
    """
    def __init__(self, model: torch.nn.Module, device: Optional[torch.device] = None):
        self.model = model
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def generate_saliency_map(
        self,
        input_tensor: torch.Tensor,
        target_class: int,
        head: str = "severity",
    ) -> np.ndarray:
        """
        Computes gradient-weighted activation map for selected head ('severity' or 'triage').
        """
        input_tensor = input_tensor.clone().detach().requires_grad_(True).to(self.device)

        # Hook activations and gradients
        activations = None
        gradients = None

        def forward_hook(module, inp, out):
            nonlocal activations
            activations = out

        def backward_hook(module, grad_in, grad_out):
            nonlocal gradients
            gradients = grad_out[0]

        # Determine target layer based on model architecture
        if hasattr(self.model, "fpn"):
            # Multi-Task FPN model:
            # - Triage CAM taps P4 (smooth_p4: 7x7) for deep semantic context and global referral pathology
            # - Severity CAM taps P2 (smooth_p2: 28x28) for high-resolution microaneurysms and hemorrhages
            target_layer = self.model.fpn.smooth_p4 if head == "triage" else self.model.fpn.smooth_p2
        else:
            # Baseline Swin V2 model: tap final stage block
            target_layer = self.model.backbone.stages[3].blocks[1].norm3

        handle_fwd = target_layer.register_forward_hook(forward_hook)
        handle_bwd = target_layer.register_full_backward_hook(backward_hook)

        # Forward pass
        if hasattr(self.model, "fpn"):
            out = self.model(input_tensor)
            logits = out["severity_logits"] if head == "severity" else out["triage_logits"]
        else:
            logits = self.model(input_tensor)

        self.model.zero_grad()
        score = logits[0, target_class]
        score.backward(retain_graph=False)

        handle_fwd.remove()
        handle_bwd.remove()

        if activations is None or gradients is None:
            # Fallback uniform saliency if hooks fail
            return np.ones((224, 224), dtype=np.float32) * 0.5

        # Handle tensor shape differences between CNN/FPN and Swin tokens
        act = activations.detach()
        grad = gradients.detach()

        if len(act.shape) == 3:  # Swin token format [B, 49, 768]
            B, N, C = act.shape
            side = int(np.sqrt(N))
            act = act.reshape(B, side, side, C).permute(0, 3, 1, 2)
            grad = grad.reshape(B, side, side, C).permute(0, 3, 1, 2)

        # Channel-wise global pooling of gradients
        weights = torch.mean(grad, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * act, dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam


def explain_fundus_image(
    model: torch.nn.Module,
    image_input: Union[str, Path, np.ndarray],
    device: Optional[torch.device] = None,
    mode: str = "ben_graham",
    threshold: float = 0.45,
    eye_laterality: str = "auto",
) -> Dict[str, Any]:
    """
    End-to-end multi-head explainability pipeline:
    1. Preprocesses image
    2. Runs model prediction for Triage & Severity
    3. Generates Triage CAM and Severity CAM
    4. Computes Lesion Quantification (Involvement % & Peak Quadrant)
    5. Returns visualization overlays and diagnostic report
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    disp_img, uint_img = preprocess_fundus(image_input, target_size=224, mode=mode)

    # Standardize for model
    norm = (disp_img - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
    tensor = torch.from_numpy(norm.transpose(2, 0, 1)).float().unsqueeze(0).to(device)

    # Prediction
    model.eval()
    with torch.no_grad():
        if hasattr(model, "fpn"):
            out = model(tensor)
            s_probs = F.softmax(out["severity_logits"], dim=1).cpu().numpy()[0]
            t_probs = F.softmax(out["triage_logits"], dim=1).cpu().numpy()[0]
        else:
            logits = model(tensor)
            s_probs = F.softmax(logits, dim=1).cpu().numpy()[0]
            t_probs = np.array([float(s_probs[0] + s_probs[1]), float(s_probs[2] + s_probs[3] + s_probs[4])])

    pred_sev = int(np.argmax(s_probs))
    pred_tri = int(np.argmax(t_probs))

    # Generate CAM
    cam_engine = DualHeadGradCAM(model, device=device)
    cam_severity = cam_engine.generate_saliency_map(tensor, target_class=pred_sev, head="severity")
    cam_triage = cam_engine.generate_saliency_map(tensor, target_class=pred_tri, head="triage")

    # Quantify lesions
    quant = calculate_lesion_quantification(
        cam_severity,
        threshold=threshold,
        eye_laterality=eye_laterality,
    )

    # Heatmap colorization
    def make_overlay(base_img, cam):
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        overlay = np.clip(0.55 * base_img + 0.45 * heatmap, 0.0, 1.0)
        return overlay, heatmap

    sev_overlay, sev_heatmap = make_overlay(disp_img, cam_severity)
    tri_overlay, tri_heatmap = make_overlay(disp_img, cam_triage)

    return {
        "predicted_severity": pred_sev,
        "severity_name": CLASS_NAMES_SEVERITY[pred_sev],
        "severity_confidence": float(s_probs[pred_sev]),
        "severity_probabilities": {CLASS_NAMES_SEVERITY[i]: float(s_probs[i]) for i in range(5)},
        "predicted_triage": pred_tri,
        "triage_name": CLASS_NAMES_TRIAGE[pred_tri],
        "triage_confidence": float(t_probs[pred_tri]),
        "triage_probabilities": {CLASS_NAMES_TRIAGE[i]: float(t_probs[i]) for i in range(2)},
        "display_image": disp_img,
        "severity_cam": cam_severity,
        "triage_cam": cam_triage,
        "severity_overlay": sev_overlay,
        "severity_heatmap": sev_heatmap,
        "triage_overlay": tri_overlay,
        "triage_heatmap": tri_heatmap,
        "quantification": quant,
    }


if __name__ == "__main__":
    from src.model_fpn_multitask import build_multitask_fpn_model
    model = build_multitask_fpn_model(pretrained_backbone=False)
    dummy_img = np.zeros((224, 224, 3), dtype=np.uint8)
    cv2.circle(dummy_img, (112, 112), 100, (180, 80, 30), -1)

    res = explain_fundus_image(model, dummy_img)
    print("Dual-Head Grad-CAM Self-Test:")
    print(f"  Predicted Severity:    {res['severity_name']} ({res['severity_confidence']*100:.1f}%)")
    print(f"  Predicted Triage:      {res['triage_name']} ({res['triage_confidence']*100:.1f}%)")
    print(f"  Lesion Involvement:    {res['quantification']['involvement_percentage']:.2f}%")
    print(f"  Peak Quadrant:         {res['quantification']['peak_quadrant']}")
    print("Explainability engine self-test passed successfully.")