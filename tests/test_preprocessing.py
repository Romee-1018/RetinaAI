"""Unit tests: fundus preprocessing (src/preprocessing.py)."""

import numpy as np
import pytest

from src.preprocessing import apply_clahe, ben_graham_normalization, crop_retinal_disc, preprocess_fundus


def test_ut01_crop_removes_black_border(synthetic_fundus):
    cropped = crop_retinal_disc(synthetic_fundus)
    # disc diameter is 300 px; crop keeps the disc plus a 2% margin
    assert cropped.shape[0] < 400 and cropped.shape[1] < 400
    assert cropped.shape[0] >= 300 and cropped.shape[1] >= 300


def test_ut02_crop_all_black_returns_input_unchanged():
    black = np.zeros((100, 100, 3), dtype=np.uint8)
    assert crop_retinal_disc(black) is black


def test_ut03_ben_graham_keeps_shape_and_dtype(synthetic_fundus):
    out = ben_graham_normalization(synthetic_fundus)
    assert out.shape == synthetic_fundus.shape
    assert out.dtype == np.uint8
    # background (flat black) maps to mid-grey 128 after local-mean subtraction
    assert abs(int(out[5, 5].mean()) - 128) <= 2


def test_ut04_clahe_keeps_shape_and_changes_contrast(synthetic_fundus):
    out = apply_clahe(synthetic_fundus)
    assert out.shape == synthetic_fundus.shape
    assert not np.array_equal(out, synthetic_fundus)


@pytest.mark.parametrize("mode", ["raw", "ben_graham", "clahe"])
def test_ut05_pipeline_outputs_224_for_each_mode(sample_rgb, mode):
    display, uint8_img = preprocess_fundus(sample_rgb, target_size=224, mode=mode)
    assert uint8_img.shape == (224, 224, 3)
    assert display.dtype == np.float32
    assert 0.0 <= display.min() and display.max() <= 1.0


def test_ut06_pipeline_accepts_grayscale(synthetic_fundus):
    gray = synthetic_fundus[:, :, 0]
    _, out = preprocess_fundus(gray, mode="raw")
    assert out.shape == (224, 224, 3)


def test_ut07_pipeline_rejects_unsupported_input():
    with pytest.raises(TypeError):
        preprocess_fundus(12345)  # type: ignore[arg-type]
