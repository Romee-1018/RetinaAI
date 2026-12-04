"""Integration tests: FastAPI endpoints (web_app/app.py) exercised through the full engine."""

import io
import zipfile

import pytest


@pytest.fixture(scope="module")
def sample_id(client):
    samples = client.get("/api/samples").json()["samples"]
    assert samples, "no sample cases served"
    return samples[0]["id"]


def test_it01_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_it02_system_status_reports_checkpoints(client):
    body = client.get("/api/system/status").json()
    assert body["checkpoints"] == {"multitask_fpn": True, "baseline": True}
    assert body["device"] in ("cuda", "cpu")


def test_it03_sample_list_and_image(client, sample_id):
    r = client.get(f"/api/samples/{sample_id}/image")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"


def test_it04_unknown_sample_returns_404(client):
    assert client.get("/api/samples/does-not-exist/image").status_code == 404


def test_it05_preprocess_preview_returns_three_modes(client, sample_id):
    r = client.post("/api/preprocess-preview", data={"sample_id": sample_id})
    assert r.status_code == 200
    previews = r.json()["previews"]
    assert set(previews) == {"raw", "ben_graham", "clahe"}
    assert all(v.startswith("data:image/png;base64,") for v in previews.values())


@pytest.mark.parametrize("model_type", ["multitask_fpn", "baseline"])
def test_it06_analyze_sample(client, sample_id, model_type):
    r = client.post("/api/analyze", data={"sample_id": sample_id, "model_type": model_type})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model_type"] == model_type
    assert 0 <= body["predicted_severity"] <= 4
    assert abs(sum(body["severity_probabilities"].values()) - 1.0) < 1e-3
    assert abs(sum(body["triage_probabilities"].values()) - 1.0) < 1e-3
    # safety rule: grade 2 or higher must always be referable
    if body["predicted_severity"] >= 2:
        assert body["effective_referable"] is True
    assert body["images"]["severity_overlay"].startswith("data:image/png;base64,")


def test_it07_analyze_uploaded_file(client, sample_path):
    with open(sample_path, "rb") as fh:
        r = client.post(
            "/api/analyze",
            files={"file": ("upload.png", fh, "image/png")},
            data={"preprocess_mode": "ben_graham", "eye_laterality": "OS"},
        )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["source_name"] == "upload.png"
    assert body["eye_laterality"] == "OS" and body["preprocess_mode"] == "ben_graham"


def test_it08_analyze_rejects_blank_image(client):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (300, 300), (90, 90, 90)).save(buf, format="PNG")
    r = client.post("/api/analyze", files={"file": ("blank.png", buf.getvalue(), "image/png")})
    assert r.status_code == 422


def test_it16_analyze_rejects_non_fundus_photo(client):
    from sklearn.datasets import load_sample_image
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(load_sample_image("china.jpg")).save(buf, format="JPEG")
    r = client.post("/api/analyze", files={"file": ("photo.jpg", buf.getvalue(), "image/jpeg")})
    assert r.status_code == 422
    assert "Not recognised as a retinal fundus" in r.text


def test_it09_analyze_rejects_non_image_file(client):
    r = client.post("/api/analyze", files={"file": ("notes.txt", b"not an image", "text/plain")})
    assert r.status_code == 400


def test_it10_analyze_without_input(client):
    assert client.post("/api/analyze", data={}).status_code == 400


def test_it11_ablation_runs_both_models(client, sample_id):
    r = client.post("/api/ablation", data={"sample_id": sample_id})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["baseline"]["model_type"] == "baseline"
    assert body["proposed"]["model_type"] == "multitask_fpn"
    assert isinstance(body["comparison"]["severity_agreed"], bool)


def test_it12_benchmarks_payload(client):
    body = client.get("/api/benchmarks").json()
    assert "proposed_metrics" in body and "baseline_metrics" in body
    assert body["comparison_table"]


def test_it13_unknown_benchmark_figure_404(client):
    assert client.get("/api/benchmarks/figure/nope").status_code == 404


def test_it14_docx_report_is_valid_word_file(client, sample_id):
    analysis = client.post("/api/analyze", data={"sample_id": sample_id}).json()
    r = client.post(
        "/api/report/docx",
        json={"analysis": analysis, "patient_id": "TEST-001", "clinician_notes": "Test note"},
    )
    assert r.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        xml = z.read("word/document.xml").decode("utf8")
    assert "TEST-001" in xml and "Test note" in xml


def test_it15_spa_fallback_and_unknown_api(client):
    assert client.get("/api/unknown-route").status_code == 404
    r = client.get("/screening")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
