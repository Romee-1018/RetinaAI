"""
src/inference.py
=============================================================================
Diabetic Retinopathy Severity Grading using Swin Transformer V2
Inference Engine & Explainability Pipeline

Authors:
  - Roman Uddin (AUIC-7994)
  - Urooj Mueed (AUIC-7927)
Department of Computing, Abasyn University Islamabad Campus
Supervisor: Dr. Sadaf Tanvir
=============================================================================
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import build_model, DRSwinV2, MODEL_NAME, NUM_CLASSES
from src.dataset import crop_black_border, IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD

# PyTorch Grad-CAM imports
try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    from pytorch_grad_cam.utils.image import show_cam_on_image
    GRADCAM_AVAILABLE = True
except ImportError:
    GRADCAM_AVAILABLE = False


# =============================================================================
# CLINICAL CONSTANTS & ICDR GUIDELINES
# =============================================================================

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR",
]

CLINICAL_PROFILES = {
    0: {
        "title": "Stage 0: No Diabetic Retinopathy",
        "badge_color": "green",
        "risk_level": "None / Low",
        "clinical_findings": "No retinal abnormalities, microaneurysms, or hemorrhages detected.",
        "action_recommendation": "Routine annual follow-up screening with primary care physician or optometrist.",
    },
    1: {
        "title": "Stage 1: Mild Non-Proliferative DR (NPDR)",
        "badge_color": "blue",
        "risk_level": "Low / Monitor",
        "clinical_findings": "Isolated microaneurysms detected in retinal capillaries.",
        "action_recommendation": "Recommend glycemic control optimization and repeat dilated fundus exam in 6-12 months.",
    },
    2: {
        "title": "Stage 2: Moderate Non-Proliferative DR (NPDR)",
        "badge_color": "amber",
        "risk_level": "Moderate",
        "clinical_findings": "Multiple microaneurysms, blot hemorrhages, venous beading, or hard exudates.",
        "action_recommendation": "Referral to ophthalmology clinic within 2 to 3 months for comprehensive dilated fundus examination.",
    },
    3: {
        "title": "Stage 3: Severe Non-Proliferative DR (NPDR)",
        "badge_color": "orange",
        "risk_level": "High / Critical",
        "clinical_findings": "Severe intraretinal hemorrhages (4-2-1 rule: 4 quadrants of hemorrhages, 2 quadrants of venous beading, or 1 quadrant of IRMA).",
        "action_recommendation": "Urgent referral to retina specialist within 2 to 4 weeks. High risk of progression to proliferative stage.",
    },
    4: {
        "title": "Stage 4: Proliferative Diabetic Retinopathy (PDR)",
        "badge_color": "red",
        "risk_level": "Urgent / Severe Sight-Threatening",
        "clinical_findings": "Pathological neovascularization of the retina or optic disc, preretinal/vitreous hemorrhages, or fibrovascular proliferation.",
        "action_recommendation": "Immediate ophthalmic intervention required (pan-retinal laser photocoagulation or anti-VEGF intravitreal therapy) to prevent irreversible vision loss.",
    },
}


# =============================================================================
# SWIN GRAD-CAM RESHAPE TRANSFORM
# =============================================================================

def swin_reshape_transform(tensor: torch.Tensor) -> torch.Tensor:
    """
    Transforms Swin Transformer V2 2D token representation [B, 49, 768]
    back into a 4D spatial feature map [B, 768, 7, 7] for Grad-CAM.
    If tensor is already 4D [B, C, H, W], returns as-is.
    """
    if len(tensor.shape) == 4:
        return tensor
    if len(tensor.shape) == 3:
        B, num_tokens, C = tensor.shape
        H = W = int(np.sqrt(num_tokens))
        result = tensor.reshape(B, H, W, C)
        result = result.permute(0, 3, 1, 2)
        return result
    return tensor


# =============================================================================
# INFERENCE ENGINE CLASS
# =============================================================================

class DRInferenceEngine:
    """
    End-to-end inference engine for Swin Transformer V2 DR severity classification
    and Grad-CAM explainability heatmap generation.
    """

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[torch.device] = None,
    ):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        self.checkpoint_path = self._resolve_checkpoint_path(checkpoint_path)
        self.model = self._load_model()
        self.target_layer = self._get_target_layer()

    def _resolve_checkpoint_path(self, user_path: Optional[Union[str, Path]]) -> Path:
        """Find the model weights file across known standard paths."""
        candidates = [
            user_path,
            PROJECT_ROOT / "models" / "best_model_multitask_fpn.pth",
            PROJECT_ROOT / "best_model_multitask_fpn.pth",
            PROJECT_ROOT / "models" / "best_model_20epoch_resumed.pth",
            PROJECT_ROOT / "best_model_20epoch_resumed.pth",
            PROJECT_ROOT / "models" / "best_model_20epoch.pth",
        ]
        for c in candidates:
            if c is not None and Path(c).is_file():
                return Path(c)
        raise FileNotFoundError(
            f"Model weights not found. Searched in: {[str(c) for c in candidates if c]}"
        )

    def _load_model(self):
        """Instantiate architecture (Multi-Task FPN or Baseline Swin V2) and load trained checkpoint."""
        print(f"[DRInferenceEngine] Loading weights from {self.checkpoint_path}...")
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint

        # Detect whether checkpoint is multi-task FPN or single-head baseline
        has_fpn_heads = (
            "head_severity.0.weight" in state_dict
            or "head_severity.3.weight" in state_dict
            or "fpn.lateral_c4.weight" in state_dict
        )

        if has_fpn_heads:
            from src.model_fpn_multitask import SwinV2_FPN_MultiTask
            model = SwinV2_FPN_MultiTask(pretrained_backbone=False)
            model.load_pretrained_weights(self.checkpoint_path)
            self.is_multitask = True
            print(f"[DRInferenceEngine] Multi-Task FPN Swin V2 loaded successfully on {self.device}.")
        else:
            model = build_model(pretrained=False)
            model.load_state_dict(state_dict)
            self.is_multitask = False
            print(f"[DRInferenceEngine] Single-Head Swin V2 Baseline loaded successfully on {self.device}.")

        model.to(self.device)
        model.eval()
        return model

    def _get_target_layer(self):
        """Identify target layer for Grad-CAM explainability."""
        if hasattr(self.model, "fpn"):
            return self.model.fpn.smooth_p2
        try:
            return self.model.backbone.stages[3].blocks[1].norm3
        except Exception:
            return self.model.backbone.stages[-1].blocks[-1]

    def preprocess_image(self, image_input: Union[str, Path, np.ndarray]) -> Tuple[np.ndarray, torch.Tensor]:
        """
        Loads and preprocesses fundus photograph:
        1. Reads image in RGB format
        2. Crops black border to focus on retinal disk
        3. Resizes to 224x224
        4. Applies ImageNet standardization
        5. Returns (display_rgb_float32, normalized_tensor)
        """
        if isinstance(image_input, (str, Path)):
            bgr = cv2.imread(str(image_input))
            if bgr is None:
                raise ValueError(f"Could not read image from {image_input}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        elif isinstance(image_input, np.ndarray):
            rgb = image_input.copy()
            if len(rgb.shape) == 2:
                rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
            elif rgb.shape[2] == 4:
                rgb = cv2.cvtColor(rgb, cv2.COLOR_RGBA2RGB)
        else:
            raise TypeError("Expected image path or numpy array.")

        # Black border crop
        cropped_rgb = crop_black_border(rgb, tol=7)

        # Resize to standard model input dimensions (224x224)
        resized_rgb = cv2.resize(cropped_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

        # Float32 normalized for display [0.0, 1.0]
        display_img = resized_rgb.astype(np.float32) / 255.0

        # Standardize for model using ImageNet mean & std
        mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        std = np.array(IMAGENET_STD, dtype=np.float32)
        norm_img = (display_img - mean) / std

        # Convert to PyTorch Tensor [1, 3, 224, 224]
        tensor = torch.from_numpy(norm_img.transpose(2, 0, 1)).float().unsqueeze(0)
        return display_img, tensor.to(self.device)

    def predict(
        self,
        image_input: Union[str, Path, np.ndarray],
        generate_cam: bool = True,
    ) -> Dict[str, Any]:
        """
        Performs full diagnostic inference:
        - Class prediction & confidence
        - Class probability distribution
        - Grad-CAM heatmap visualization
        - Clinical findings & recommendation
        """
        display_img, input_tensor = self.preprocess_image(image_input)

        with torch.no_grad():
            outputs = self.model(input_tensor)
            if isinstance(outputs, dict) and "severity_logits" in outputs:
                s_logits = outputs["severity_logits"]
                t_logits = outputs["triage_logits"]
                probs = F.softmax(s_logits, dim=1).cpu().numpy()[0]
                t_probs = F.softmax(t_logits, dim=1).cpu().numpy()[0]
            else:
                probs = F.softmax(outputs, dim=1).cpu().numpy()[0]
                t_probs = np.array([float(probs[0] + probs[1]), float(probs[2] + probs[3] + probs[4])])

        pred_class = int(np.argmax(probs))
        confidence = float(probs[pred_class])
        class_name = CLASS_NAMES[pred_class]
        clinical_info = CLINICAL_PROFILES[pred_class]

        pred_triage = int(np.argmax(t_probs))
        triage_name = "Referable DR (Specialist Referral Required)" if pred_triage == 1 or pred_class >= 2 else "Non-Referable DR (Routine Annual Monitoring)"
        triage_conf = float(t_probs[pred_triage])

        prob_dict = {CLASS_NAMES[i]: float(probs[i]) for i in range(NUM_CLASSES)}

        cam_overlay = None
        cam_heatmap = None
        grayscale_cam = None

        if generate_cam:
            try:
                if getattr(self, "is_multitask", False):
                    from explainability.gradcam_multitask import DualHeadGradCAM
                    cam_engine = DualHeadGradCAM(self.model, device=self.device)
                    grayscale_cam = cam_engine.generate_saliency_map(input_tensor, target_class=pred_class, head="severity")
                elif GRADCAM_AVAILABLE:
                    targets = [ClassifierOutputTarget(pred_class)]
                    with GradCAM(
                        model=self.model,
                        target_layers=[self.target_layer],
                        reshape_transform=swin_reshape_transform,
                    ) as cam:
                        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]

                if grayscale_cam is not None:
                    heatmap_bgr = cv2.applyColorMap(
                        np.uint8(255 * grayscale_cam), cv2.COLORMAP_JET
                    )
                    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                    cam_heatmap = heatmap_rgb
                    cam_overlay = np.clip(0.5 * display_img + 0.5 * heatmap_rgb, 0.0, 1.0)
            except Exception as e:
                print(f"[Warning] Grad-CAM computation failed: {e}")

        return {
            "predicted_class": pred_class,
            "class_name": class_name,
            "confidence": confidence,
            "triage_name": triage_name,
            "triage_confidence": triage_conf,
            "probabilities": prob_dict,
            "clinical_info": clinical_info,
            "display_image": display_img,
            "cam_overlay": cam_overlay,
            "cam_heatmap": cam_heatmap,
            "grayscale_cam": grayscale_cam,
        }


# =============================================================================
# CLI INTERFACE
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Diabetic Retinopathy Swin Transformer V2 Inference & Grad-CAM"
    )
    parser.add_argument("--image", type=str, required=True, help="Path to retinal fundus image")
    parser.add_argument("--weights", type=str, default=None, help="Path to model weights checkpoint")
    parser.add_argument("--outdir", type=str, default="inference_output", help="Output directory")
    args = parser.parse_args()

    # Reconfigure stdout for utf-8 safety on Windows cmd/powershell
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    engine = DRInferenceEngine(checkpoint_path=args.weights)
    result = engine.predict(args.image, generate_cam=True)

    print("\n" + "=" * 60)
    print("DIABETIC RETINOPATHY DIAGNOSTIC RESULT")
    print("=" * 60)
    print(f"Image:            {args.image}")
    print(f"Predicted Grade:  Class {result['predicted_class']} ({result['class_name']})")
    print(f"Severity Conf:    {result['confidence'] * 100:.2f}%")
    print(f"Clinical Triage:  {result.get('triage_name', 'N/A')} ({result.get('triage_confidence', 0.0)*100:.1f}%)")
    print("-" * 60)
    print("Class Probabilities:")
    for cname, p in result["probabilities"].items():
        bar = "#" * int(p * 30)
        print(f"  {cname:<18}: {p * 100:5.2f}% | {bar}")
    print("-" * 60)
    print(f"Risk Level:       {result['clinical_info']['risk_level']}")
    print(f"Findings:         {result['clinical_info']['clinical_findings']}")
    print(f"Recommendation:   {result['clinical_info']['action_recommendation']}")
    print("=" * 60)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Save output visualization
    if result["cam_overlay"] is not None:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(result["display_image"])
        axes[0].set_title("Input Retinal Fundus")
        axes[0].axis("off")

        axes[1].imshow(result["cam_heatmap"])
        axes[1].set_title("Swin V2 Attention Heatmap")
        axes[1].axis("off")

        axes[2].imshow(result["cam_overlay"])
        axes[2].set_title(f"Grad-CAM Overlay ({result['class_name']} - {result['confidence']*100:.1f}%)")
        axes[2].axis("off")

        plt.tight_layout()
        save_path = outdir / f"result_{Path(args.image).stem}.png"
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"Diagnostic visualization saved to: {save_path}\n")


if __name__ == "__main__":
    main()
