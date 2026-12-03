"""
Phase 7: Grad-CAM Explainability
Diabetic Retinopathy Severity Grading using Swin Transformer V2
"""

from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Make project root importable BEFORE importing src
sys.path.insert(0, str(PROJECT_ROOT))


from src.model import build_model
from src.dataset import (
    crop_black_border,
    get_val_transforms,
)


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT_PATH = (
    PROJECT_ROOT / "models" / "best_model_20epoch_resumed.pth"
)

candidate_images = [
    PROJECT_ROOT / "data" / "raw" / "aptos" / "000c1434d8d7.png",
    Path("F:/DiabeticRetinopathyDataset/images/retina_00000.png"),
    PROJECT_ROOT / "data" / "sample_test_images" / "case_01_retina_moderate.png",
]
IMAGE_PATH = next((p for p in candidate_images if p.exists()), candidate_images[0])

OUTPUT_DIR = (
    PROJECT_ROOT
    / "explainability"
    / "outputs"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR",
]


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("Grad-CAM Explainability")
print("=" * 60)

print("\nLoading model...")

model = build_model(pretrained=False)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

if "model_state_dict" in checkpoint:
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
else:
    model.load_state_dict(
        checkpoint
    )

model = model.to(DEVICE)
model.eval()

print("Model loaded successfully.")


# ============================================================
# VERIFY TARGET LAYER
# ============================================================

target_layer = (
    model.backbone
    .stages[3]
    .blocks[1]
    .norm3
)

print(
    "\nTarget layer:",
    target_layer
)


# ============================================================
# LOAD IMAGE
# ============================================================

if not IMAGE_PATH.exists():
    raise FileNotFoundError(
        f"Image not found:\n{IMAGE_PATH}"
    )

print(
    "\nImage:",
    IMAGE_PATH.name
)

original_bgr = cv2.imread(
    str(IMAGE_PATH),
    cv2.IMREAD_COLOR
)

if original_bgr is None:
    raise ValueError(
        f"Could not read image:\n{IMAGE_PATH}"
    )


# OpenCV BGR -> RGB
original_rgb = cv2.cvtColor(
    original_bgr,
    cv2.COLOR_BGR2RGB
)


# ============================================================
# SAME PREPROCESSING AS VALIDATION DATASET
# ============================================================

# IMPORTANT:
# dataset.py already performs black-border cropping
# before validation transforms.

cropped_rgb = crop_black_border(
    original_rgb
)

val_transform = get_val_transforms()

result = val_transform(
    image=cropped_rgb
)

input_tensor = result["image"]

# Add batch dimension
input_tensor = (
    input_tensor
    .unsqueeze(0)
    .to(DEVICE)
)


print(
    "Input tensor shape:",
    input_tensor.shape
)


# ============================================================
# MODEL PREDICTION
# ============================================================

with torch.no_grad():
    output = model(
        input_tensor
    )

probabilities = torch.softmax(
    output,
    dim=1
)

predicted_class = int(
    torch.argmax(
        probabilities,
        dim=1
    ).item()
)

confidence = float(
    probabilities[0, predicted_class].item()
)

print(
    "\nPredicted class:",
    predicted_class
)

print(
    "Prediction:",
    CLASS_NAMES[predicted_class]
)

print(
    f"Confidence: {confidence * 100:.2f}%"
)


# ============================================================
# GRAD-CAM
# ============================================================

print("\nGenerating Grad-CAM...")

def reshape_transform(tensor):
    """
    Swin Transformer output:

        [B, 49, 768]

    Convert to:

        [B, 768, 7, 7]
    """

    result = tensor.reshape(
        tensor.size(0),
        7,
        7,
        tensor.size(2)
    )

    result = result.permute(
        0,
        3,
        1,
        2
    )

    return result


targets = [
    ClassifierOutputTarget(
        predicted_class
    )
]


with GradCAM(
    model=model,
    target_layers=[target_layer],
    reshape_transform=reshape_transform
) as cam:

    grayscale_cam = cam(
        input_tensor=input_tensor,
        targets=targets
    )

    grayscale_cam = (
        grayscale_cam[0]
    )


# ============================================================
# PREPARE DISPLAY IMAGE
# ============================================================

display_image = cv2.resize(
    cropped_rgb,
    (224, 224),
    interpolation=cv2.INTER_AREA
)

display_image = (
    display_image.astype(
        np.float32
    ) / 255.0
)


# ============================================================
# CREATE HEATMAP
# ============================================================

heatmap = cv2.applyColorMap(
    np.uint8(
        255 * grayscale_cam
    ),
    cv2.COLORMAP_JET
)

heatmap = cv2.cvtColor(
    heatmap,
    cv2.COLOR_BGR2RGB
)

heatmap = (
    heatmap.astype(
        np.float32
    ) / 255.0
)


# ============================================================
# OVERLAY
# ============================================================

overlay = (
    0.5 * display_image
    + 0.5 * heatmap
)

overlay = np.clip(
    overlay,
    0,
    1
)


# ============================================================
# SAVE RESULT
# ============================================================

output_path = (
    OUTPUT_DIR
    / f"{IMAGE_PATH.stem}_gradcam.png"
)

plt.figure(
    figsize=(10, 5)
)

plt.subplot(
    1,
    2,
    1
)

plt.imshow(
    display_image
)

plt.title(
    "Input Image"
)

plt.axis("off")


plt.subplot(
    1,
    2,
    2
)

plt.imshow(
    overlay
)

plt.title(
    f"Grad-CAM: {CLASS_NAMES[predicted_class]}\n"
    f"Confidence: {confidence * 100:.2f}%"
)

plt.axis("off")

plt.tight_layout()

plt.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# SUCCESS
# ============================================================

print(
    "\nGrad-CAM generated successfully!"
)

print(
    "Saved to:"
)

print(
    output_path
)

print(
    "\n" + "=" * 60
)