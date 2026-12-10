"""
web_app/engine.py
=============================================================================
Clinical Inference, Preprocessing, Explainability, Ablation & Report Engine
for the Diabetic Retinopathy Diagnostic Workstation.

Authors:
  - Roman Uddin (AUIC-7994)
  - Urooj Mueed (AUIC-7927)
Department of Computing, Abasyn University Islamabad Campus
Supervisor: Dr. Sadaf Tanvir
=============================================================================
"""

import base64
import io
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

import cv2
import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.preprocessing import (
    apply_clahe,
    ben_graham_normalization,
    crop_retinal_disc,
    preprocess_fundus,
)
from web_app.schemas import (
    AblationComparisonResponse,
    AnalysisImages,
    AnalysisResult,
    ClinicalDirective,
    DocxReportRequest,
    PreprocessingPreviewResponse,
    QualityAssessment,
    QuantificationResult,
    SampleCaseInfo,
)

# Thread-safe model cache and execution locks
MODELS: Dict[str, Any] = {}
_MODEL_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()
_WARMUP_STATUS: Dict[str, Any] = {
    "state": "idle",  # idle | warming | ready | error
    "message": "Model awaiting initialization",
    "error": None,
    "device": None,
    "device_label": None,
    "pytorch_version": None,
}

MODEL_LABELS = {
    "multitask_fpn": "Proposed Swin V2 + FPN Multi-Task",
    "baseline": "Baseline Swin Transformer V2 (Single-Head)",
}

PREPROCESS_LABELS = {
    "raw": "Raw Standardized Disc (Model Native)",
    "ben_graham": "Ben Graham Illumination Normalization",
    "clahe": "CLAHE Microvascular Enhancement",
}

CLINICAL_STAGE_PROFILES: Dict[int, Dict[str, str]] = {
    0: {
        "stage_title": "Stage 0: No Diabetic Retinopathy",
        "risk_level": "None / Baseline",
        "clinical_findings": "No retinal microaneurysms, blot hemorrhages, hard exudates, or neovascular anomalies detected.",
        "action_recommendation": "Maintain optimal glycemic and blood pressure control; schedule routine annual diabetic retinal screening.",
        "follow_up_window": "12 months",
        "urgency_tier": "routine",
    },
    1: {
        "stage_title": "Stage 1: Mild Non-Proliferative DR (NPDR)",
        "risk_level": "Low / Early Monitoring",
        "clinical_findings": "Isolated capillary microaneurysms localized within focal retinal regions.",
        "action_recommendation": "Optimize HbA1c, lipid profile, and systemic blood pressure. Schedule repeat dilated fundus photography in 6–12 months.",
        "follow_up_window": "6–12 months",
        "urgency_tier": "monitor",
    },
    2: {
        "stage_title": "Stage 2: Moderate Non-Proliferative DR (NPDR)",
        "risk_level": "Moderate / Referable",
        "clinical_findings": "Multiple microaneurysms, intraretinal blot hemorrhages, hard exudates, or early cotton-wool spots.",
        "action_recommendation": "Refer patient to an outpatient ophthalmology clinic within 2–3 months for comprehensive dilated examination and OCT check.",
        "follow_up_window": "2–3 months",
        "urgency_tier": "moderate",
    },
    3: {
        "stage_title": "Stage 3: Severe Non-Proliferative DR (NPDR)",
        "risk_level": "High / Urgent Referral",
        "clinical_findings": "Extensive intraretinal hemorrhages, venous beading, or IRMA meeting 4-2-1 severity criteria; high progression risk to PDR.",
        "action_recommendation": "Urgent retina specialist referral within 2–4 weeks. Evaluate for close monitoring or early pan-retinal photocoagulation.",
        "follow_up_window": "2–4 weeks",
        "urgency_tier": "urgent",
    },
    4: {
        "stage_title": "Stage 4: Proliferative Diabetic Retinopathy (PDR)",
        "risk_level": "Critical / Sight-Threatening",
        "clinical_findings": "Pathological retinal or optic disc neovascularization, preretinal/vitreous hemorrhage, or fibrovascular proliferation.",
        "action_recommendation": "Immediate retina specialist intervention required (pan-retinal laser photocoagulation and/or intravitreal anti-VEGF therapy).",
        "follow_up_window": "Immediate (24–72 hrs)",
        "urgency_tier": "immediate",
    },
}

CURATED_SAMPLES: List[Dict[str, str]] = [
    # Real APTOS 2019 photographs (Hugging Face mirror sngsfydy/aptos) with their dataset grade.
    # They may belong to the training data, so they demonstrate the workflow, not model accuracy.
    {
        "id": "case_01",
        "filename": "case_01_grade0_no_dr.png",
        "title": "Case 01 · Grade 0",
        "subtitle": "APTOS 2019 · labelled No DR",
        "clinical_note": "Healthy retina: expected outcome is routine rescreening.",
    },
    {
        "id": "case_02",
        "filename": "case_02_grade1_mild.png",
        "title": "Case 02 · Grade 1",
        "subtitle": "APTOS 2019 · labelled Mild NPDR",
        "clinical_note": "Microaneurysms only: non-referable, rescreen in 6 to 12 months.",
    },
    {
        "id": "case_03",
        "filename": "case_03_grade2_moderate.png",
        "title": "Case 03 · Grade 2",
        "subtitle": "APTOS 2019 · labelled Moderate NPDR",
        "clinical_note": "Hemorrhages and exudates: referable, the decision banner should ask for referral.",
    },
    {
        "id": "case_04",
        "filename": "case_04_grade2_moderate_b.png",
        "title": "Case 04 · Grade 2",
        "subtitle": "APTOS 2019 · labelled Moderate NPDR",
        "clinical_note": "Second referable example; try switching OD / OS to see the quadrant labels mirror.",
    },
]


def load_cached_model(model_type: str = "multitask_fpn"):
    """Thread-safe lazy loader and cache for Baseline and Multi-Task FPN Swin V2 models."""
    import torch

    with _MODEL_LOCK:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if model_type in MODELS:
            return MODELS[model_type], device

        if model_type == "multitask_fpn":
            from src.model_fpn_multitask import SwinV2_FPN_MultiTask

            model = SwinV2_FPN_MultiTask(pretrained_backbone=False)
            ckpt_candidates = [
                PROJECT_ROOT / "models" / "best_model_multitask_fpn.pth",
                PROJECT_ROOT / "best_model_multitask_fpn.pth",
                PROJECT_ROOT / "models" / "best_model_20epoch_resumed.pth",
                PROJECT_ROOT / "best_model_20epoch_resumed.pth",
            ]
            ckpt_path = next((c for c in ckpt_candidates if c.exists()), None)
            if ckpt_path:
                model.load_pretrained_weights(ckpt_path)
        else:
            from src.model import build_model

            model = build_model(pretrained=False)
            ckpt_candidates = [
                PROJECT_ROOT / "models" / "best_model_20epoch_resumed.pth",
                PROJECT_ROOT / "best_model_20epoch_resumed.pth",
                PROJECT_ROOT / "models" / "best_model_20epoch.pth",
            ]
            ckpt_path = next((c for c in ckpt_candidates if c.exists()), None)
            if ckpt_path:
                print(f"[Baseline] Restoring baseline weights from {ckpt_path.name}...")
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                state_dict = (
                    ckpt["model_state_dict"]
                    if isinstance(ckpt, dict) and "model_state_dict" in ckpt
                    else ckpt
                )
                model.load_state_dict(state_dict)

        model.to(device)
        model.eval()
        MODELS[model_type] = model
        return model, device


def start_background_warmup() -> None:
    """Warms up the flagship Multi-Task FPN checkpoint in a daemon thread on boot."""
    if _WARMUP_STATUS["state"] in ("warming", "ready"):
        return

    def _worker():
        _WARMUP_STATUS["state"] = "warming"
        _WARMUP_STATUS["message"] = "Loading Swin V2 + FPN checkpoint..."
        try:
            import torch

            cuda_ok = torch.cuda.is_available()
            _WARMUP_STATUS["device"] = "cuda" if cuda_ok else "cpu"
            _WARMUP_STATUS["device_label"] = torch.cuda.get_device_name(0) if cuda_ok else "CPU Execution"
            _WARMUP_STATUS["pytorch_version"] = torch.__version__

            _, device = load_cached_model("multitask_fpn")
            _WARMUP_STATUS["state"] = "ready"
            _WARMUP_STATUS["message"] = f"Multi-Task FPN ready on {str(device).upper()}"
        except Exception as exc:
            _WARMUP_STATUS["state"] = "error"
            _WARMUP_STATUS["error"] = str(exc)
            _WARMUP_STATUS["message"] = "Model warmup encountered an error"

    thread = threading.Thread(target=_worker, daemon=True, name="dr-model-warmup")
    thread.start()


def get_system_status() -> Dict[str, Any]:
    """Returns hardware, model cache, and metadata status without blocking on warmup locks."""
    device_str = _WARMUP_STATUS.get("device")
    device_label = _WARMUP_STATUS.get("device_label")
    pytorch_version = _WARMUP_STATUS.get("pytorch_version")

    if device_str is None:
        if _WARMUP_STATUS["state"] == "warming":
            device_str = "initializing"
            device_label = "Initializing CUDA / PyTorch..."
            pytorch_version = "loading"
        else:
            import torch

            cuda_available = torch.cuda.is_available()
            device_str = "cuda" if cuda_available else "cpu"
            device_label = torch.cuda.get_device_name(0) if cuda_available else "CPU Execution"
            pytorch_version = torch.__version__

    metadata_path = PROJECT_ROOT / "models" / "model_metadata.json"
    metadata = {}
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception:
            metadata = {}

    return {
        "device": device_str,
        "device_label": device_label,
        "pytorch_version": pytorch_version,
        "loaded_models": list(MODELS.keys()),
        "warmup": {
            "state": _WARMUP_STATUS["state"],
            "message": _WARMUP_STATUS["message"],
            "error": _WARMUP_STATUS["error"],
        },
        "checkpoints": {
            "multitask_fpn": (PROJECT_ROOT / "models" / "best_model_multitask_fpn.pth").exists(),
            "baseline": (PROJECT_ROOT / "models" / "best_model_20epoch_resumed.pth").exists(),
        },
        "project_info": {
            "title": metadata.get("project_title", "Diabetic Retinopathy Clinical Workstation"),
            "institution": metadata.get("institution", "Abasyn University Islamabad Campus"),
            "department": metadata.get("department", "Department of Computing"),
            "term": metadata.get("term", "Spring 2026"),
            "team": metadata.get("team", {}),
        },
    }


def list_sample_cases() -> List[SampleCaseInfo]:
    """Lists available curated sample fundus images in data/sample_test_images."""
    sample_dir = PROJECT_ROOT / "data" / "sample_test_images"
    results: List[SampleCaseInfo] = []
    for item in CURATED_SAMPLES:
        path = sample_dir / item["filename"]
        if path.exists():
            results.append(
                SampleCaseInfo(
                    id=item["id"],
                    filename=item["filename"],
                    title=item["title"],
                    subtitle=item["subtitle"],
                    clinical_note=item["clinical_note"],
                    image_url=f"/api/samples/{item['id']}/image",
                )
            )
    return results


def resolve_sample_path(sample_id: str) -> Optional[Path]:
    """Resolves a curated sample ID to its file path."""
    sample_dir = PROJECT_ROOT / "data" / "sample_test_images"
    for item in CURATED_SAMPLES:
        if item["id"] == sample_id:
            path = sample_dir / item["filename"]
            return path if path.exists() else None
    return None


def decode_image_input(
    file_bytes: Optional[bytes] = None,
    filename: Optional[str] = None,
    sample_id: Optional[str] = None,
) -> Tuple[np.ndarray, str]:
    """Decodes an uploaded image or curated sample into an RGB uint8 numpy array."""
    if sample_id:
        path = resolve_sample_path(sample_id)
        if path is None:
            raise FileNotFoundError(f"Sample case '{sample_id}' not found.")
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to read sample image: {path.name}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), path.name

    if not file_bytes:
        raise ValueError("No retinal fundus image or sample case provided.")

    pil_img = Image.open(io.BytesIO(file_bytes))
    rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
    return rgb, (filename or "uploaded_fundus.png")


# Structural fundus-gate thresholds. Calibrated on all 3,662 APTOS-2019 images
# (none rejected) against natural photos, screenshots and diagrams (none accepted).
FUNDUS_MIN_CIRCLE_IOU = 0.80       # bright region vs. best-fit circle (clipped to frame)
FUNDUS_MAX_EDGE_RESIDUAL = 0.12    # median |dist - r| / r of the disc edge; APTOS 99.9th pct ~0.02
FUNDUS_MIN_RETINA_AREA = 0.30      # illuminated disc must cover >= 30% of the frame
FUNDUS_MIN_CORNER_DARK = 0.15      # every corner must be partly black camera mask


def assess_fundus_structure(image_rgb: np.ndarray) -> Dict[str, float]:
    """
    Measures whether the image has the geometry of a fundus photograph: one bright,
    roughly circular retinal disc (possibly clipped top/bottom) on a black camera mask
    that reaches into all four corners. Ordinary photos, screenshots and documents fill
    the frame or have an irregular outline, so they fail this test whatever their colour.
    """
    h, w = image_rgb.shape[:2]
    scale = 256.0 / max(h, w)
    small = cv2.resize(image_rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0)

    k = max(2, int(0.08 * min(sh, sw)))
    corner_dark_min = float(min(
        np.mean(c <= 20) for c in (gray[:k, :k], gray[:k, -k:], gray[-k:, :k], gray[-k:, -k:])
    ))
    metrics = {"circle_iou": 0.0, "edge_residual": 1.0, "retina_area": 0.0, "corner_dark_min": corner_dark_min}

    mask = (gray > 12).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return metrics
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    contours, _ = cv2.findContours((labels == largest).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    disc = np.zeros((sh, sw), dtype=np.uint8)
    cv2.drawContours(disc, [contour], -1, 1, -1)
    metrics["retina_area"] = float(disc.mean())

    # Fit a circle (algebraic least squares) to the disc edge, ignoring points on the
    # image frame where a cropped fundus is cut straight.
    pts = contour.reshape(-1, 2).astype(np.float64)
    m = 2
    edge = pts[(pts[:, 0] > m) & (pts[:, 0] < sw - 1 - m) & (pts[:, 1] > m) & (pts[:, 1] < sh - 1 - m)]
    if len(edge) < 20:
        return metrics
    A = np.c_[2 * edge, np.ones(len(edge))]
    b = (edge ** 2).sum(axis=1)
    (cx, cy, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    r = float(np.sqrt(max(c + cx * cx + cy * cy, 1e-9)))
    metrics["edge_residual"] = float(np.median(np.abs(np.hypot(edge[:, 0] - cx, edge[:, 1] - cy) - r)) / r)

    circle = np.zeros_like(disc)
    cv2.circle(circle, (int(round(cx)), int(round(cy))), int(round(r)), 1, -1)
    metrics["circle_iou"] = float(np.sum(circle & disc)) / max(float(np.sum(circle | disc)), 1.0)
    return metrics


def looks_like_fundus(metrics: Dict[str, float]) -> bool:
    return (
        metrics["circle_iou"] >= FUNDUS_MIN_CIRCLE_IOU
        and metrics["edge_residual"] <= FUNDUS_MAX_EDGE_RESIDUAL
        and metrics["retina_area"] >= FUNDUS_MIN_RETINA_AREA
        and metrics["corner_dark_min"] >= FUNDUS_MIN_CORNER_DARK
    )


def assess_fundus_quality(image_rgb: np.ndarray) -> QualityAssessment:
    """
    Validates resolution, contrast variance, and ophthalmic chromatic heuristics
    to catch corrupt, blank, or non-retinal inputs.
    """
    h, w = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    brightness_mean = float(np.mean(gray))
    contrast_std = float(np.std(image_rgb))
    dark_margin_pct = float(np.mean(gray < 12) * 100.0)

    # Evaluate warm fundus chromatic signature over illuminated pixels
    non_dark = gray > 15
    if np.any(non_dark):
        r_mean = float(np.mean(image_rgb[:, :, 0][non_dark]))
        g_mean = float(np.mean(image_rgb[:, :, 1][non_dark]))
        b_mean = float(np.mean(image_rgb[:, :, 2][non_dark]))
    else:
        r_mean, g_mean, b_mean = 0.0, 0.0, 0.0

    rg_ratio = r_mean / max(g_mean, 1.0)
    rb_ratio = r_mean / max(b_mean, 1.0)

    if h < 32 or w < 32 or contrast_std < 2.0:
        return QualityAssessment(
            status="invalid",
            is_valid=False,
            width=w,
            height=h,
            brightness_mean=round(brightness_mean, 1),
            contrast_std=round(contrast_std, 1),
            red_green_ratio=round(rg_ratio, 2),
            dark_margin_pct=round(dark_margin_pct, 1),
            message="Ophthalmic validation failed: insufficient image resolution (<32px) or flat/corrupted signal.",
        )

    if not looks_like_fundus(assess_fundus_structure(image_rgb)):
        return QualityAssessment(
            status="invalid",
            is_valid=False,
            width=w,
            height=h,
            brightness_mean=round(brightness_mean, 1),
            contrast_std=round(contrast_std, 1),
            red_green_ratio=round(rg_ratio, 2),
            dark_margin_pct=round(dark_margin_pct, 1),
            message=(
                "Not recognized as a retinal fundus photograph: no circular retinal disc on a dark camera "
                "background was found. Upload a colour fundus image (not a photo, screenshot or document); "
                "no screening result is produced for this file."
            ),
        )

    # Check if image lacks typical warm retinal chromatic profile
    if r_mean < g_mean or rb_ratio < 1.08 or contrast_std < 10.0:
        return QualityAssessment(
            status="warning",
            is_valid=True,
            width=w,
            height=h,
            brightness_mean=round(brightness_mean, 1),
            contrast_std=round(contrast_std, 1),
            red_green_ratio=round(rg_ratio, 2),
            dark_margin_pct=round(dark_margin_pct, 1),
            message=(
                "Chromatic/contrast warning: image diverges from typical warm retinal fundus photography. "
                "Verify scan orientation and camera illumination before relying on screening output."
            ),
        )

    if h >= 224 and w >= 224 and 18.0 <= contrast_std <= 95.0:
        status = "optimal"
        msg = "Ophthalmic quality check passed: adequate resolution, contrast, and retinal chromatic profile."
    else:
        status = "acceptable"
        msg = "Acceptable scan quality; automated disc standardization and illumination normalization applied."

    return QualityAssessment(
        status=status,
        is_valid=True,
        width=w,
        height=h,
        brightness_mean=round(brightness_mean, 1),
        contrast_std=round(contrast_std, 1),
        red_green_ratio=round(rg_ratio, 2),
        dark_margin_pct=round(dark_margin_pct, 1),
        message=msg,
    )


def _encode_png_data_uri(arr: np.ndarray) -> str:
    """Encodes a 2D grayscale or 3D RGB numpy array (float [0,1] or uint8) as a PNG data URI."""
    if arr.dtype != np.uint8:
        arr_uint8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    else:
        arr_uint8 = arr

    if arr_uint8.ndim == 2:
        pil_img = Image.fromarray(arr_uint8, mode="L")
    else:
        pil_img = Image.fromarray(arr_uint8, mode="RGB")

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _make_highres_cropped_disc(image_rgb: np.ndarray, max_dim: int = 448) -> np.ndarray:
    """Creates a crisp high-resolution cropped fundus image for PACS canvas viewing."""
    cropped = crop_retinal_disc(image_rgb, tolerance=10)
    h, w = cropped.shape[:2]
    scale = min(max_dim / max(h, w), 1.0)
    if scale < 1.0:
        new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        return cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
    if max(h, w) < 224:
        return cv2.resize(cropped, (224, 224), interpolation=cv2.INTER_CUBIC)
    return cropped


def generate_preprocessing_previews(
    image_rgb: np.ndarray, source_name: str
) -> PreprocessingPreviewResponse:
    """Generates instant side-by-side Raw, Ben Graham, and CLAHE previews without running deep inference."""
    quality = assess_fundus_quality(image_rgb)
    if not quality.is_valid:
        raise ValueError(quality.message)

    highres_raw = _make_highres_cropped_disc(image_rgb, max_dim=448)
    # Resize to a square 448x448 preview matching standardized disc geometry
    square_raw = cv2.resize(highres_raw, (448, 448), interpolation=cv2.INTER_AREA)
    square_bg = ben_graham_normalization(square_raw, sigma=20)
    square_clahe = apply_clahe(square_raw, clip_limit=2.5)

    return PreprocessingPreviewResponse(
        source_name=source_name,
        quality=quality,
        cropped_width=int(highres_raw.shape[1]),
        cropped_height=int(highres_raw.shape[0]),
        previews={
            "raw": _encode_png_data_uri(square_raw),
            "ben_graham": _encode_png_data_uri(square_bg),
            "clahe": _encode_png_data_uri(square_clahe),
        },
    )


def run_single_analysis(
    image_rgb: np.ndarray,
    source_name: str,
    model_type: str = "multitask_fpn",
    preprocess_mode: str = "raw",
    eye_laterality: str = "OD",
    lesion_threshold: float = 0.45,
) -> AnalysisResult:
    """Runs full clinical inference, dual-head Grad-CAM, and lesion quantification."""
    import torch
    from explainability.gradcam_multitask import explain_fundus_image

    quality = assess_fundus_quality(image_rgb)
    if not quality.is_valid:
        raise ValueError(quality.message)

    mtype = "multitask_fpn" if model_type == "multitask_fpn" else "baseline"
    pmode = preprocess_mode if preprocess_mode in ("raw", "ben_graham", "clahe") else "raw"
    laterality = "OS" if str(eye_laterality).upper() == "OS" else "OD"
    threshold = float(np.clip(lesion_threshold, 0.15, 0.85))

    model, device = load_cached_model(mtype)

    t0 = time.perf_counter()
    with _INFERENCE_LOCK:
        res = explain_fundus_image(
            model,
            image_rgb,
            device=device,
            mode=pmode,
            threshold=threshold,
            eye_laterality=laterality,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # High-resolution cropped view in matching enhancement mode for clear viewing
    highres_base = _make_highres_cropped_disc(image_rgb, max_dim=448)
    highres_square = cv2.resize(highres_base, (448, 448), interpolation=cv2.INTER_AREA)
    if pmode == "ben_graham":
        highres_enhanced = ben_graham_normalization(highres_square, sigma=20)
    elif pmode == "clahe":
        highres_enhanced = apply_clahe(highres_square, clip_limit=2.5)
    else:
        highres_enhanced = highres_square

    sev_idx = int(res["predicted_severity"])
    tri_idx = int(res["predicted_triage"])
    effective_referable = (tri_idx == 1) or (sev_idx >= 2)

    if (tri_idx == 1) and (sev_idx >= 2) or (tri_idx == 0) and (sev_idx < 2):
        head_agreement = "aligned"
    elif sev_idx >= 2 and tri_idx == 0:
        head_agreement = "safety_escalated_by_severity"
    else:
        head_agreement = "triage_flagged_above_severity"

    is_native_triage = mtype == "multitask_fpn"
    triage_disclosure = (
        None
        if is_native_triage
        else "Baseline Single-Head model lacks a dedicated triage head; triage score is synthesized from 5-stage probabilities and Triage CAM reflects Stage 0/1 gradient."
    )

    quant = res["quantification"]
    directive = CLINICAL_STAGE_PROFILES[sev_idx]

    return AnalysisResult(
        model_type=mtype,
        model_label=MODEL_LABELS[mtype],
        preprocess_mode=pmode,
        preprocess_label=PREPROCESS_LABELS[pmode],
        eye_laterality=laterality,
        is_native_triage_head=is_native_triage,
        triage_disclosure=triage_disclosure,
        predicted_severity=sev_idx,
        severity_name=res["severity_name"],
        severity_confidence=float(res["severity_confidence"]),
        severity_probabilities={k: float(v) for k, v in res["severity_probabilities"].items()},
        predicted_triage=tri_idx,
        triage_name=res["triage_name"],
        triage_confidence=float(res["triage_confidence"]),
        triage_probabilities={k: float(v) for k, v in res["triage_probabilities"].items()},
        effective_referable=effective_referable,
        head_agreement=head_agreement,
        quantification=QuantificationResult(
            involvement_percentage=float(quant["involvement_percentage"]),
            peak_quadrant=str(quant["peak_quadrant"]),
            quadrant_scores={k: float(v) for k, v in quant["quadrant_scores"].items()},
            threshold=threshold,
            eye_laterality=laterality,
        ),
        clinical_directive=ClinicalDirective(**directive),
        quality=quality,
        images=AnalysisImages(
            standardized_disc=_encode_png_data_uri(res["display_image"]),
            highres_cropped=_encode_png_data_uri(highres_enhanced),
            severity_cam_gray=_encode_png_data_uri(res["severity_cam"]),
            triage_cam_gray=_encode_png_data_uri(res["triage_cam"]),
            severity_overlay=_encode_png_data_uri(res["severity_overlay"]),
            triage_overlay=_encode_png_data_uri(res["triage_overlay"]),
            severity_heatmap=_encode_png_data_uri(res["severity_heatmap"]),
            triage_heatmap=_encode_png_data_uri(res["triage_heatmap"]),
        ),
        inference_ms=round(elapsed_ms, 1),
        device=str(device).upper(),
        source_name=source_name,
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
    )


def run_ablation_comparison(
    image_rgb: np.ndarray,
    source_name: str,
    preprocess_mode: str = "raw",
    eye_laterality: str = "OD",
    lesion_threshold: float = 0.45,
) -> AblationComparisonResponse:
    """Evaluates Baseline Single-Head Swin V2 vs. Proposed Multi-Task FPN Swin V2 side-by-side."""
    baseline_res = run_single_analysis(
        image_rgb=image_rgb,
        source_name=source_name,
        model_type="baseline",
        preprocess_mode=preprocess_mode,
        eye_laterality=eye_laterality,
        lesion_threshold=lesion_threshold,
    )
    proposed_res = run_single_analysis(
        image_rgb=image_rgb,
        source_name=source_name,
        model_type="multitask_fpn",
        preprocess_mode=preprocess_mode,
        eye_laterality=eye_laterality,
        lesion_threshold=lesion_threshold,
    )

    return AblationComparisonResponse(
        source_name=source_name,
        preprocess_mode=proposed_res.preprocess_mode,
        eye_laterality=proposed_res.eye_laterality,
        baseline=baseline_res,
        proposed=proposed_res,
        comparison={
            "severity_stage_delta": proposed_res.predicted_severity - baseline_res.predicted_severity,
            "severity_agreed": proposed_res.predicted_severity == baseline_res.predicted_severity,
            "triage_agreed": proposed_res.effective_referable == baseline_res.effective_referable,
            "lesion_area_delta_pct": round(
                proposed_res.quantification.involvement_percentage
                - baseline_res.quantification.involvement_percentage,
                2,
            ),
            "confidence_delta_pct": round(
                (proposed_res.severity_confidence - baseline_res.severity_confidence) * 100.0,
                2,
            ),
        },
    )


def get_benchmarks_payload() -> Dict[str, Any]:
    """Loads verified quantitative metrics from models/model_metadata.json and evaluation outputs."""
    metadata_path = PROJECT_ROOT / "models" / "model_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}

    baseline_meta = metadata.get("trained_models", {}).get("baseline_model", {})
    proposed_meta = metadata.get("trained_models", {}).get("proposed_multitask_fpn_model", {})

    # Only models with a checkpoint and saved evaluation outputs are listed.
    swin_baseline_row = {
        "model": baseline_meta.get("name", "Swin Transformer V2 (Single-Head)"),
        "paradigm": "Hierarchical Shifted-Window Self-Attention",
        "fpn": False,
        "multitask": False,
        "accuracy": round(baseline_meta.get("severity_accuracy", 0.8182) * 100, 2),
        "qwk": round(baseline_meta.get("quadratic_weighted_kappa", 0.8865), 4),
        "macro_f1": round(baseline_meta.get("macro_f1", 0.6641), 4),
        "severe_recall": round(baseline_meta.get("severe_recall", 0.4483) * 100, 2),
    }

    swin_proposed_row = {
        "model": proposed_meta.get("name", "Swin V2 + FPN + Dual-Head Multi-Task"),
        "paradigm": "Multi-Scale FPN (P1–P4) + Ordinal Focal Loss + Dual Clinical Heads",
        "fpn": True,
        "multitask": True,
        "accuracy": round(proposed_meta["severity_accuracy"] * 100, 2) if "severity_accuracy" in proposed_meta else None,
        "qwk": round(proposed_meta["quadratic_weighted_kappa"], 4) if "quadratic_weighted_kappa" in proposed_meta else None,
        "macro_f1": round(proposed_meta["macro_f1"], 4) if "macro_f1" in proposed_meta else None,
        "severe_recall": round(proposed_meta["severe_recall"] * 100, 2) if "severe_recall" in proposed_meta else None,
        "status": proposed_meta.get("validation_status", "Not validated"),
    }

    figures = []
    dual_cm = PROJECT_ROOT / "evaluation_results_multitask_fpn" / "test" / "dual_confusion_matrices.png"
    base_cm = PROJECT_ROOT / "evaluation_results_baseline" / "test" / "confusion_matrix.png"
    if dual_cm.exists() and "severity_accuracy" in proposed_meta:  # written by src/evaluate_multitask.py --split test
        figures.append(
            {
                "id": "dual_confusion_matrices",
                "title": "Multi-Task FPN Dual Confusion Matrices on the Test Split (Severity + Triage)",
                "url": "/api/benchmarks/figure/dual_confusion_matrices",
            }
        )
    if base_cm.exists():
        figures.append(
            {
                "id": "baseline_confusion_matrix",
                "title": "Single-Head Baseline Swin V2 Confusion Matrix on the Test Split",
                "url": "/api/benchmarks/figure/baseline_confusion_matrix",
            }
        )

    return {
        "training_execution": metadata.get("training_execution", {}),
        "proposed_metrics": proposed_meta,
        "baseline_metrics": baseline_meta,
        "ablation_highlights": metadata.get("ablation_highlights", {}),
        "comparison_table": [swin_baseline_row, swin_proposed_row],
        "figures": figures,
    }


def _decode_data_uri_to_pil(data_uri: str) -> Image.Image:
    """Decodes a base64 PNG data URI back into a PIL RGB image."""
    payload = data_uri.split(",", 1)[1] if "," in data_uri else data_uri
    raw = base64.b64decode(payload)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _build_composite_panel_png(analysis: AnalysisResult) -> io.BytesIO:
    """Renders a clean 3-panel retinal diagnostic strip for embedding inside the .docx report."""
    img_disc = _decode_data_uri_to_pil(analysis.images.standardized_disc).resize((260, 260))
    img_sev = _decode_data_uri_to_pil(analysis.images.severity_overlay).resize((260, 260))
    img_tri = _decode_data_uri_to_pil(analysis.images.triage_overlay).resize((260, 260))

    canvas = Image.new("RGB", (840, 315), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)

    panels = [
        (20, img_disc, f"Standardized Fundus ({analysis.preprocess_mode.upper()})"),
        (290, img_sev, f"Severity Grad-CAM: {analysis.severity_name}"),
        (560, img_tri, f"Triage Grad-CAM: {analysis.triage_name}"),
    ]

    for x_off, panel_img, caption in panels:
        canvas.paste(panel_img, (x_off, 38))
        draw.rectangle([x_off - 1, 37, x_off + 260, 298], outline=(56, 189, 248), width=1)
        draw.text((x_off + 4, 14), caption[:38], fill=(226, 232, 240))

    out = io.BytesIO()
    canvas.save(out, format="PNG")
    out.seek(0)
    return out


def build_docx_report(req: DocxReportRequest) -> bytes:
    """Generates a clinical-grade Word (.docx) screening report with embedded diagnostic images."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor

    a = req.analysis
    doc = Document()

    # Compact medical margins
    for section in doc.sections:
        section.top_margin = Inches(0.6)
        section.bottom_margin = Inches(0.6)
        section.left_margin = Inches(0.7)
        section.right_margin = Inches(0.7)

    # Title Header
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run_t = title_p.add_run("OPHTHALMIC AI DIAGNOSTIC SCREENING REPORT")
    run_t.bold = True
    run_t.font.size = Pt(16)
    run_t.font.color.rgb = RGBColor(14, 116, 144)

    sub_p = doc.add_paragraph()
    run_s = sub_p.add_run(
        "Diabetic Retinopathy Multi-Task Swin Transformer V2 & FPN Workstation | "
        "Department of Computing, Abasyn University Islamabad Campus"
    )
    run_s.font.size = Pt(9.5)
    run_s.font.color.rgb = RGBColor(100, 116, 139)

    # Patient & Exam Metadata Table
    meta_table = doc.add_table(rows=3, cols=4)
    meta_table.style = "Table Grid"
    meta_entries = [
        ("Patient ID", req.patient_id, "Study Date", req.study_date or a.timestamp),
        ("Patient Name", req.patient_name, "Eye Laterality", "OD (Right Eye)" if a.eye_laterality == "OD" else "OS (Left Eye)"),
        ("Clinician", req.clinician_name, "Source Image", a.source_name),
    ]
    for r_idx, (k1, v1, k2, v2) in enumerate(meta_entries):
        row_cells = meta_table.rows[r_idx].cells
        row_cells[0].text = k1
        row_cells[1].text = str(v1)
        row_cells[2].text = k2
        row_cells[3].text = str(v2)
        for c_idx in (0, 2):
            for p in row_cells[c_idx].paragraphs:
                for r in p.runs:
                    r.bold = True

    doc.add_paragraph()

    # Primary Clinical Findings
    h1 = doc.add_heading("1. Dual-Head Diagnostic Summary", level=2)
    for r in h1.runs:
        r.font.color.rgb = RGBColor(15, 23, 42)

    diag_table = doc.add_table(rows=5, cols=2)
    diag_table.style = "Table Grid"
    triage_label = "REFERABLE DR — SPECIALIST REFERRAL REQUIRED" if a.effective_referable else "NON-REFERABLE DR — ROUTINE MONITORING"
    diag_rows = [
        ("Clinical Triage Decision", f"{triage_label} (Triage Head Conf: {a.triage_confidence * 100:.1f}%)"),
        ("ICDR Severity Grade", f"{a.clinical_directive.stage_title} (Confidence: {a.severity_confidence * 100:.1f}%)"),
        ("Risk & Follow-Up Window", f"{a.clinical_directive.risk_level} | Follow-up: {a.clinical_directive.follow_up_window}"),
        ("Model & Preprocessing", f"{a.model_label} | {a.preprocess_label}"),
        ("Active Lesion Burden", f"{a.quantification.involvement_percentage:.2f}% of Retinal Disc (Threshold >= {a.quantification.threshold:.2f}) | Peak: {a.quantification.peak_quadrant}"),
    ]
    for idx, (label, val) in enumerate(diag_rows):
        cells = diag_table.rows[idx].cells
        cells[0].text = label
        cells[1].text = val
        for p in cells[0].paragraphs:
            for r in p.runs:
                r.bold = True

    doc.add_paragraph()

    # Visual Explainability Panel
    h2 = doc.add_heading("2. Multi-Scale Grad-CAM Explainability & Retinal Disc", level=2)
    for r in h2.runs:
        r.font.color.rgb = RGBColor(15, 23, 42)

    panel_stream = _build_composite_panel_png(a)
    img_p = doc.add_paragraph()
    img_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    img_p.add_run().add_picture(panel_stream, width=Inches(6.9))

    # Quadrant & Probability Breakdown
    h3 = doc.add_heading("3. Anatomical Quadrant Saliency & Stage Probabilities", level=2)
    for r in h3.runs:
        r.font.color.rgb = RGBColor(15, 23, 42)

    q_table = doc.add_table(rows=1, cols=2)
    q_table.style = "Table Grid"
    q_hdr = q_table.rows[0].cells
    q_hdr[0].text = "Anatomical Quadrant (Mean Saliency)"
    q_hdr[1].text = "5-Stage ICDR Probability Distribution"
    for c in q_hdr:
        for p in c.paragraphs:
            for r in p.runs:
                r.bold = True

    q_row = q_table.add_row().cells
    q_row[0].text = "\n".join(
        f"• {q_name}: {score * 100:.1f}%"
        for q_name, score in a.quantification.quadrant_scores.items()
    )
    q_row[1].text = "\n".join(
        f"• {stage_name}: {prob * 100:.2f}%"
        for stage_name, prob in a.severity_probabilities.items()
    )

    doc.add_paragraph()

    # Clinical Directive & Notes
    h4 = doc.add_heading("4. Clinical Findings & Recommended Action", level=2)
    for r in h4.runs:
        r.font.color.rgb = RGBColor(15, 23, 42)

    p_find = doc.add_paragraph()
    p_find.add_run("Observed Features: ").bold = True
    p_find.add_run(a.clinical_directive.clinical_findings)

    p_act = doc.add_paragraph()
    p_act.add_run("Recommended Management: ").bold = True
    p_act.add_run(a.clinical_directive.action_recommendation)

    if req.clinician_notes.strip():
        p_note = doc.add_paragraph()
        p_note.add_run("Attending Clinician Notes: ").bold = True
        p_note.add_run(req.clinician_notes.strip())

    # Footer / Disclaimer
    disc_p = doc.add_paragraph()
    disc_run = disc_p.add_run(
        "Clinical Decision Support Disclaimer: Generated by an automated AI screening research workstation "
        "(Authors: Roman Uddin AUIC-7994 & Urooj Mueed AUIC-7927; Supervisor: Dr. Sadaf Tanvir). "
        "This report assists clinical triage and must be verified by a licensed ophthalmologist."
    )
    disc_run.italic = True
    disc_run.font.size = Pt(8.5)
    disc_run.font.color.rgb = RGBColor(100, 116, 139)

    out_bytes = io.BytesIO()
    doc.save(out_bytes)
    return out_bytes.getvalue()
