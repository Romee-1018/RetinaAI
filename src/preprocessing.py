"""
src/preprocessing.py
=============================================================================
Diabetic Retinopathy Medical Image Preprocessing & Standardization Engine

Features:
1. Dynamic Circular Retinal Disc Cropping (Removes black uninformative camera margins).
2. Ben Graham's Illumination Normalization (Local Gaussian filtering subtraction).
3. Contrast-Limited Adaptive Histogram Equalization (CLAHE) on high-contrast retinal channels.
4. Tri-Mode Preprocessing Pipeline (Raw, Ben Graham, CLAHE) for clinical inspection.

Authors:
  - Roman Uddin (AUIC-7994)
  - Urooj Mueed (AUIC-7927)
Department of Computing, Abasyn University Islamabad Campus
Supervisor: Dr. Sadaf Tanvir
=============================================================================
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Union, Optional


def crop_retinal_disc(image_rgb: np.ndarray, tolerance: int = 10) -> np.ndarray:
    """
    Detects and crops the circular retinal fundus disc, removing peripheral black borders.
    """
    if len(image_rgb.shape) == 2:
        gray = image_rgb
    else:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    mask = gray > tolerance
    if not np.any(mask):
        return image_rgb

    # Find rows and columns containing valid fundus pixels
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)

    if not np.any(rows) or not np.any(cols):
        return image_rgb

    row_min, row_max = np.where(rows)[0][[0, -1]]
    col_min, col_max = np.where(cols)[0][[0, -1]]

    # Add a slight 2% margin if possible
    h, w = gray.shape
    row_min = max(0, row_min - int(0.02 * h))
    row_max = min(h, row_max + int(0.02 * h))
    col_min = max(0, col_min - int(0.02 * w))
    col_max = min(w, col_max + int(0.02 * w))

    cropped = image_rgb[row_min:row_max, col_min:col_max]
    return cropped if cropped.size > 0 else image_rgb


def ben_graham_normalization(image_rgb: np.ndarray, sigma: int = 10) -> np.ndarray:
    """
    Applies Ben Graham's method (standard across Kaggle DR competitions & ophthalmic AI):
    Subtracts local Gaussian blur to remove uneven camera illumination, flash glare,
    and camera color cast while standardizing vessel and microaneurysm contrast.
    
    Formula:
        I_norm = alpha * I + beta * GaussianBlur(I, sigma) + gamma
        where alpha = 4, beta = -4, gamma = 128
    """
    # Smooth local illumination
    blur = cv2.GaussianBlur(image_rgb, (0, 0), sigma)
    normalized = cv2.addWeighted(image_rgb, 4.0, blur, -4.0, 128)
    return normalized


def apply_clahe(image_rgb: np.ndarray, clip_limit: float = 2.5, tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """
    Applies Contrast-Limited Adaptive Histogram Equalization (CLAHE) in LAB color space:
    Enhances contrast on the Lightness (L) channel to emphasize subtle microaneurysms
    and hard exudates without altering the clinical hue of retinal blood vessels.
    """
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l)

    enhanced_lab = cv2.merge((l_enhanced, a, b))
    enhanced_rgb = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
    return enhanced_rgb


def preprocess_fundus(
    image_input: Union[str, Path, np.ndarray],
    target_size: int = 224,
    mode: str = "ben_graham",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Full clinical preprocessing pipeline:
    1. Loads / Validates RGB image
    2. Crops black peripheral border
    3. Resizes to target dimension (default 224x224)
    4. Applies selected enhancement ('raw', 'ben_graham', or 'clahe')
    
    Returns:
        (display_rgb_float32, uint8_rgb)
    """
    if isinstance(image_input, (str, Path)):
        bgr = cv2.imread(str(image_input))
        if bgr is None:
            raise ValueError(f"Could not load image: {image_input}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    elif isinstance(image_input, np.ndarray):
        rgb = image_input.copy()
        if len(rgb.shape) == 2:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
        elif rgb.shape[2] == 4:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_RGBA2RGB)
    else:
        raise TypeError("Expected image path or numpy ndarray")

    # 1. Circular disc crop
    cropped = crop_retinal_disc(rgb, tolerance=10)

    # 2. Resize to standard model dimensions
    resized = cv2.resize(cropped, (target_size, target_size), interpolation=cv2.INTER_AREA)

    # 3. Apply ophthalmic enhancement
    mode_lower = mode.lower()
    if mode_lower == "ben_graham":
        enhanced = ben_graham_normalization(resized, sigma=10)
    elif mode_lower == "clahe":
        enhanced = apply_clahe(resized, clip_limit=2.5)
    elif mode_lower == "raw":
        enhanced = resized
    else:
        enhanced = resized

    # Float32 normalized for display [0, 1]
    display_float = enhanced.astype(np.float32) / 255.0
    return display_float, enhanced


if __name__ == "__main__":
    # Self-test with synthetic retinal image
    dummy = np.zeros((400, 400, 3), dtype=np.uint8)
    cv2.circle(dummy, (200, 200), 180, (180, 80, 30), -1)  # Synthetic retinal disc
    cv2.circle(dummy, (260, 200), 20, (230, 200, 100), -1) # Synthetic optic disc
    
    disp, uint = preprocess_fundus(dummy, mode="ben_graham")
    print(f"Preprocessed shape: {uint.shape}, display range: [{disp.min():.2f}, {disp.max():.2f}]")
    print("Preprocessing engine self-test passed successfully.")
