"""Unit tests: image-quality gate and model loading/forward pass."""

import cv2
import numpy as np
import pytest
import torch

from web_app.engine import assess_fundus_quality, load_cached_model


def test_ut08_quality_rejects_tiny_image():
    q = assess_fundus_quality(np.full((20, 20, 3), 120, dtype=np.uint8))
    assert q.status == "invalid" and not q.is_valid


def test_ut09_quality_rejects_flat_image():
    q = assess_fundus_quality(np.full((300, 300, 3), 90, dtype=np.uint8))
    assert q.status == "invalid" and not q.is_valid


def test_ut10_quality_warns_on_non_retinal_colours():
    # Fundus-shaped (disc on black) but with a strong blue cast, unlike a fundus photo.
    rng = np.random.default_rng(1)
    blue = np.zeros((300, 300, 3), dtype=np.uint8)
    cv2.circle(blue, (150, 150), 130, (40, 120, 250), -1)
    noise = rng.integers(0, 30, size=blue.shape, dtype=np.uint8)
    blue = np.where(blue > 0, cv2.add(blue, noise), blue)
    q = assess_fundus_quality(blue)
    assert q.status == "warning" and q.is_valid


def test_ut11_quality_accepts_real_fundus(sample_rgb):
    q = assess_fundus_quality(sample_rgb)
    assert q.is_valid and q.status in ("optimal", "acceptable")


def test_ut18_quality_accepts_synthetic_fundus_disc(synthetic_fundus):
    assert assess_fundus_quality(synthetic_fundus).is_valid


def test_ut19_quality_rejects_natural_photograph():
    from sklearn.datasets import load_sample_image

    for name in ("china.jpg", "flower.jpg"):
        q = assess_fundus_quality(load_sample_image(name))
        assert q.status == "invalid" and not q.is_valid, name
        assert "Not recognized as a retinal fundus" in q.message


def test_ut20_quality_rejects_warm_non_circular_subject():
    # An orange, irregular subject on black (e.g. a ginger cat photographed at night):
    # warm colours and dark corners, but no circular retinal disc.
    rng = np.random.default_rng(2)
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    body = np.array([[90, 300], [140, 140], [110, 60], [170, 110], [230, 110], [290, 60], [260, 140], [320, 300]])
    cv2.fillPoly(img, [body], (200, 110, 40))
    img = np.where(img > 0, cv2.add(img, rng.integers(0, 40, size=img.shape, dtype=np.uint8)), img)
    q = assess_fundus_quality(img)
    assert q.status == "invalid" and not q.is_valid


def test_ut21_quality_rejects_frame_filling_warm_image():
    # A warm, textured image with no black camera mask (most phone photos look like this).
    rng = np.random.default_rng(3)
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    img[:] = (190, 100, 50)
    img = cv2.add(img, rng.integers(0, 50, size=img.shape, dtype=np.uint8))
    q = assess_fundus_quality(img)
    assert q.status == "invalid" and not q.is_valid


def test_ut12_multitask_checkpoint_loads_completely():
    from src.model_fpn_multitask import SwinV2_FPN_MultiTask
    from web_app.engine import PROJECT_ROOT

    ckpt = torch.load(PROJECT_ROOT / "models" / "best_model_multitask_fpn.pth", map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    missing, unexpected = SwinV2_FPN_MultiTask(pretrained_backbone=False).load_state_dict(state, strict=False)
    assert missing == [] and unexpected == []


@pytest.mark.parametrize("model_type,keys", [("multitask_fpn", ("triage_logits", "severity_logits")), ("baseline", None)])
def test_ut13_forward_pass_shapes(model_type, keys):
    model, device = load_cached_model(model_type)
    x = torch.randn(2, 3, 224, 224, device=device)
    with torch.no_grad():
        out = model(x)
    if keys:
        assert out["triage_logits"].shape == (2, 2)
        assert out["severity_logits"].shape == (2, 5)
    else:
        logits = out if isinstance(out, torch.Tensor) else out[0]
        assert logits.shape == (2, 5)
