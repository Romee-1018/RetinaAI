"""
Phase 7 - Multi-image Grad-CAM
Diabetic Retinopathy Severity Grading using Swin Transformer V2

Generates Grad-CAM for one reproducible validation image
from each DR severity class (0-4).
"""

from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
import torch

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Make project root importable before importing src
sys.path.insert(0, str(PROJECT_ROOT))


from src.model import build_model
from src.dataset import (
    crop_black_border,
    get_val_transforms,
    IMG_SIZE,
    RAW_IMAGE_DIR,
)


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cpu")

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "models"
   / "best_model_20epoch_resumed.pth"

)

VAL_CSV = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "splits"
    / "val.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "explainability"
    / "outputs"
    / "multiple"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SEED = 42

CLASS_NAMES = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR",
}


# ============================================================
# SWIN GRAD-CAM RESHAPE
# ============================================================

def reshape_transform(tensor):
    """
    Convert Swin Transformer output:

        [B, 49, 768]

    into:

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


# ============================================================
# LOAD MODEL
# ============================================================

def load_trained_model():

    print("Loading trained model...")

    model = build_model(
        pretrained=False
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain "
            "'model_state_dict'."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    print("Model loaded successfully.")

    return model


# ============================================================
# SELECT ONE IMAGE PER CLASS
# ============================================================

def select_one_image_per_class():

    if not VAL_CSV.exists():
        raise FileNotFoundError(
            f"Validation CSV not found:\n{VAL_CSV}"
        )

    df = pd.read_csv(
        VAL_CSV
    )

    required_columns = {
        "id_code",
        "diagnosis"
    }

    if not required_columns.issubset(
        df.columns
    ):
        raise ValueError(
            "val.csv must contain columns: "
            "id_code and diagnosis"
        )

    selected = {}

    for class_id in range(5):

        class_rows = df[
            df["diagnosis"] == class_id
        ]

        if len(class_rows) == 0:

            print(
                f"WARNING: No validation image "
                f"found for class {class_id}."
            )

            continue

        # Reproducible random selection
        selected_row = class_rows.sample(
            n=1,
            random_state=SEED
        ).iloc[0]

        selected[class_id] = {
            "id_code": str(
                selected_row["id_code"]
            ).strip(),
            "true_class": int(
                selected_row["diagnosis"]
            ),
        }

    return selected


# ============================================================
# PREPROCESS IMAGE
# ============================================================

def preprocess_image(
    image_path,
    val_transform
):

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found:\n{image_path}"
        )

    image_bgr = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR
    )

    if image_bgr is None:
        raise ValueError(
            f"Could not read image:\n{image_path}"
        )

    # BGR -> RGB
    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB
    )

    # EXACT preprocessing from dataset.py
    cropped_rgb = crop_black_border(
        image_rgb
    )

    transformed = val_transform(
        image=cropped_rgb
    )

    input_tensor = transformed[
        "image"
    ]

    input_tensor = (
        input_tensor
        .unsqueeze(0)
        .to(DEVICE)
    )

    # Display-only image.
    # This is NOT used as model input.
    display_image = cv2.resize(
        cropped_rgb,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_AREA
    )

    display_image = (
        display_image.astype(
            np.float32
        ) / 255.0
    )

    return input_tensor, display_image


# ============================================================
# TARGET LAYER SANITY CHECK
# ============================================================

def verify_target_layer(
    model
):

    target_layer = (
        model.backbone
        .stages[3]
        .blocks[1]
        .norm3
    )

    captured_shape = {}

    def hook(
        module,
        inputs,
        output
    ):
        captured_shape["shape"] = (
            output.shape
        )

    handle = target_layer.register_forward_hook(
        hook
    )

    dummy_input = torch.randn(
        1,
        3,
        IMG_SIZE,
        IMG_SIZE
    ).to(DEVICE)

    with torch.no_grad():
        model(dummy_input)

    handle.remove()

    shape = captured_shape.get(
        "shape"
    )

    print(
        "\nTarget layer:",
        target_layer
    )

    print(
        "Target output shape:",
        shape
    )

    expected = (
        shape is not None
        and shape[1] == 49
        and shape[2] == 768
    )

    if not expected:
        raise RuntimeError(
            "Unexpected target layer output. "
            f"Got: {shape}, expected [B, 49, 768]."
        )

    print(
        "Target layer verification PASSED."
    )

    return target_layer


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print(
        "Multi-image Grad-CAM | "
        "Swin Transformer V2"
    )
    print("=" * 60)

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = load_trained_model()

    # --------------------------------------------------------
    # Verify target layer
    # --------------------------------------------------------

    target_layer = verify_target_layer(
        model
    )

    # --------------------------------------------------------
    # Validation transform
    # --------------------------------------------------------

    val_transform = get_val_transforms(
        img_size=IMG_SIZE
    )

    # --------------------------------------------------------
    # Select images
    # --------------------------------------------------------

    print(
        "\nSelecting one validation image "
        "from each class..."
    )

    selected = (
        select_one_image_per_class()
    )

    print(
        f"Selected {len(selected)} images."
    )

    for class_id, info in selected.items():

        print(
            f"Class {class_id} "
            f"({CLASS_NAMES[class_id]}): "
            f"{info['id_code']}.png"
        )

    # --------------------------------------------------------
    # Grad-CAM
    # --------------------------------------------------------

    results = []

    print(
        "\nGenerating Grad-CAM..."
    )

    with GradCAM(
        model=model,
        target_layers=[target_layer],
        reshape_transform=reshape_transform
    ) as cam:

        for class_id, info in selected.items():

            image_id = info[
                "id_code"
            ]

            true_class = info[
                "true_class"
            ]

            image_path = (
                RAW_IMAGE_DIR
                / f"{image_id}.png"
            )

            print(
                "\n" + "-" * 60
            )

            print(
                f"Class {class_id}: "
                f"{CLASS_NAMES[class_id]}"
            )

            print(
                f"Image: {image_id}.png"
            )

            try:

                # ------------------------------------------------
                # Preprocess
                # ------------------------------------------------

                input_tensor, display_image = (
                    preprocess_image(
                        image_path,
                        val_transform
                    )
                )

                # ------------------------------------------------
                # Prediction
                # ------------------------------------------------

                with torch.no_grad():

                    logits = model(
                        input_tensor
                    )

                    probabilities = (
                        torch.softmax(
                            logits,
                            dim=1
                        )
                    )

                    predicted_class = int(
                        torch.argmax(
                            probabilities,
                            dim=1
                        ).item()
                    )

                    confidence = float(
                        probabilities[
                            0,
                            predicted_class
                        ].item()
                    )

                print(
                    f"Actual: "
                    f"{CLASS_NAMES[true_class]}"
                )

                print(
                    f"Predicted: "
                    f"{CLASS_NAMES[predicted_class]}"
                )

                print(
                    f"Confidence: "
                    f"{confidence * 100:.2f}%"
                )

                # ------------------------------------------------
                # Grad-CAM
                # ------------------------------------------------

                targets = [
                    ClassifierOutputTarget(
                        predicted_class
                    )
                ]

                grayscale_cam = cam(
                    input_tensor=input_tensor,
                    targets=targets
                )[0]

                # ------------------------------------------------
                # Overlay
                # ------------------------------------------------

                visualization = (
                    show_cam_on_image(
                        display_image,
                        grayscale_cam,
                        use_rgb=True
                    )
                )

                # ------------------------------------------------
                # Save
                # ------------------------------------------------

                output_path = (
                    OUTPUT_DIR
                    / (
                        f"class{class_id}_"
                        f"{image_id}_gradcam.png"
                    )
                )

                cv2.imwrite(
                    str(output_path),
                    cv2.cvtColor(
                        visualization,
                        cv2.COLOR_RGB2BGR
                    )
                )

                print(
                    f"Saved: {output_path}"
                )

                # ------------------------------------------------
                # Store result
                # ------------------------------------------------

                results.append({
                    "id_code": image_id,
                    "true_class": true_class,
                    "true_label": (
                        CLASS_NAMES[
                            true_class
                        ]
                    ),
                    "predicted_class": (
                        predicted_class
                    ),
                    "predicted_label": (
                        CLASS_NAMES[
                            predicted_class
                        ]
                    ),
                    "confidence": confidence,
                    "correct": (
                        predicted_class
                        == true_class
                    ),
                    "output_file": str(
                        output_path
                    ),
                })

            except Exception as error:

                print(
                    f"ERROR processing "
                    f"{image_id}: {error}"
                )

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------

    if results:

        summary_df = pd.DataFrame(
            results
        )

        summary_path = (
            OUTPUT_DIR
            / "summary.csv"
        )

        summary_df.to_csv(
            summary_path,
            index=False
        )

        print(
            "\nSummary saved to:"
        )

        print(
            summary_path
        )

    # --------------------------------------------------------
    # Complete
    # --------------------------------------------------------

    print(
        "\n" + "=" * 60
    )

    print(
        "Multi-image Grad-CAM completed!"
    )

    print(
        f"Output folder:\n{OUTPUT_DIR}"
    )

    print(
        "=" * 60
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()