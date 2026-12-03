"""Unit tests: image-quality gate and model loading/forward pass."""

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
    rng = np.random.default_rng(1)
    blue = rng.integers(0, 255, size=(300, 300, 3), dtype=np.uint8)
    blue[:, :, 2] = 250  # strong blue cast, unlike a fundus photo
    blue[:, :, 0] = 40
    q = assess_fundus_quality(blue)
    assert q.status == "warning" and q.is_valid


def test_ut11_quality_accepts_real_fundus(sample_rgb):
    q = assess_fundus_quality(sample_rgb)
    assert q.is_valid and q.status in ("optimal", "acceptable")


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
