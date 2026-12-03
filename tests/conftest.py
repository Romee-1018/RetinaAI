"""Shared fixtures for the RetinaAI test suite."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SAMPLE_DIR = PROJECT_ROOT / "data" / "sample_test_images"


@pytest.fixture(scope="session")
def sample_path() -> Path:
    path = SAMPLE_DIR / "case_03_grade2_moderate.png"
    assert path.exists(), f"missing sample image {path}"
    return path


@pytest.fixture(scope="session")
def sample_rgb(sample_path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(sample_path)), cv2.COLOR_BGR2RGB)


@pytest.fixture(scope="session")
def synthetic_fundus() -> np.ndarray:
    """A 400x400 orange disc on a black background, the basic shape of a fundus photo."""
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    cv2.circle(img, (200, 200), 150, (190, 90, 40), -1)
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 40, size=img.shape, dtype=np.uint8)
    return np.where(img > 0, cv2.add(img, noise), img)


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from web_app.app import create_app

    with TestClient(create_app(warmup_on_boot=False)) as c:
        yield c
