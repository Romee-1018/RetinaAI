"""Unit tests for the training safeguards added after the label-order and warm-start bugs."""

import importlib

import pandas as pd
import pytest
import torch

from tests.conftest import PROJECT_ROOT

BASELINE = PROJECT_ROOT / "models" / "best_model_20epoch_resumed.pth"


@pytest.mark.skipif(not BASELINE.exists(), reason="baseline checkpoint not present")
def test_ut14_warm_start_transfers_whole_backbone():
    """The baseline names stages 'stages.N'; the FPN backbone uses 'stages_N'.
    Every backbone tensor must load, and must equal the baseline's value."""
    from src.model_fpn_multitask import SwinV2_FPN_MultiTask

    model = SwinV2_FPN_MultiTask(pretrained_backbone=False)
    n = model.load_backbone_weights(BASELINE)
    assert n == len(model.backbone.state_dict())

    sd = torch.load(BASELINE, map_location="cpu", weights_only=False)["model_state_dict"]
    ref = sd["backbone.stages.3.blocks.1.attn.qkv.weight"]
    assert torch.equal(model.backbone.state_dict()["stages_3.blocks.1.attn.qkv.weight"], ref)


def test_ut15_warm_start_rejects_unrelated_checkpoint(tmp_path):
    from src.model_fpn_multitask import SwinV2_FPN_MultiTask

    bad = tmp_path / "bad.pth"
    torch.save({"model_state_dict": {"backbone.unrelated.weight": torch.zeros(1)}}, bad)
    with pytest.raises(RuntimeError, match="warm start failed"):
        SwinV2_FPN_MultiTask(pretrained_backbone=False).load_backbone_weights(bad)


def test_ut16_split_guard_reports_missing_images(tmp_path, monkeypatch):
    """Training must stop instead of silently using sample images."""
    images = tmp_path / "images"
    images.mkdir()
    pd.DataFrame({"id_code": ["aaa", "bbb"], "diagnosis": [0, 2]}).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame({"id_code": ["ccc"], "diagnosis": [4]}).to_csv(tmp_path / "val.csv", index=False)
    (images / "aaa.png").write_bytes(b"")

    monkeypatch.setenv("DR_DATASET_DIR", str(tmp_path))
    monkeypatch.delenv("DR_IMAGE_DIR", raising=False)
    import src.dataset as dataset

    dataset = importlib.reload(dataset)
    try:
        with pytest.raises(FileNotFoundError, match="2 split images are missing"):
            dataset.assert_split_images_present()
    finally:
        monkeypatch.delenv("DR_DATASET_DIR")
        importlib.reload(dataset)


def test_ut17_splits_use_icdr_grades():
    """The splits must carry the ICDR grades 0-4, not alphabetical folder indices."""
    for name in ("train", "val"):
        df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "splits" / f"{name}.csv")
        assert list(df.columns) == ["id_code", "diagnosis"]
        assert sorted(df["diagnosis"].unique()) == [0, 1, 2, 3, 4]
        # No DR is the largest class in APTOS 2019; under the alphabetical order it would be index 2.
        assert df["diagnosis"].value_counts().idxmax() == 0
