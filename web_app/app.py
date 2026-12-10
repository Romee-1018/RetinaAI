"""
web_app/app.py
=============================================================================
FastAPI Clinical Server & Static SPA Host for the
Diabetic Retinopathy Diagnostic Workstation.

Serves:
  - REST API endpoints under /api/*
  - Production-built React + Vite SPA from frontend/dist on http://127.0.0.1:7860

Developed for:
  Final Year Project (FYP) - Abasyn University Islamabad Campus
  Department of Computing, Spring 2026
Team:
  - Roman Uddin (AUIC-7994)
  - Urooj Mueed (AUIC-7927)
Supervisor:
  - Dr. Sadaf Tanvir
=============================================================================
"""

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from web_app.engine import (
    build_docx_report,
    decode_image_input,
    generate_preprocessing_previews,
    get_benchmarks_payload,
    get_system_status,
    list_sample_cases,
    load_cached_model,
    resolve_sample_path,
    run_ablation_comparison,
    run_single_analysis,
    start_background_warmup,
)
from web_app.schemas import (
    AblationComparisonResponse,
    AnalysisResult,
    DocxReportRequest,
    PreprocessingPreviewResponse,
)

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


async def _decode_request_image(
    file: Optional[UploadFile],
    sample_id: Optional[str],
):
    """Extracts RGB numpy image from uploaded multipart file or curated sample ID."""
    file_bytes = await file.read() if file is not None else None
    filename = file.filename if file is not None else None
    try:
        return decode_image_input(
            file_bytes=file_bytes,
            filename=filename,
            sample_id=sample_id or None,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image input: {exc}") from exc


def create_app(warmup_on_boot: bool = True) -> FastAPI:
    """Creates and configures the FastAPI application."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if warmup_on_boot:
            start_background_warmup()
        yield

    app = FastAPI(
        title="RetinaAI — Diabetic Retinopathy Clinical Workstation",
        version="2.0.0",
        description="Multi-Task Swin Transformer V2 & Feature Pyramid Network (FPN) Ophthalmic Screening API",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:7860",
            "http://localhost:7860",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health_check():
        return {"status": "ok", "service": "retina-ai-workstation"}

    @app.get("/api/system/status")
    def system_status():
        return get_system_status()

    @app.get("/api/samples")
    def samples_list():
        return {"samples": [s.model_dump() for s in list_sample_cases()]}

    @app.get("/api/samples/{sample_id}/image")
    def sample_image(sample_id: str):
        path = resolve_sample_path(sample_id)
        if path is None:
            raise HTTPException(status_code=404, detail="Sample image not found")
        return FileResponse(path, media_type="image/png")

    @app.post("/api/preprocess-preview", response_model=PreprocessingPreviewResponse)
    async def preprocess_preview(
        file: Optional[UploadFile] = File(default=None),
        sample_id: Optional[str] = Form(default=None),
    ):
        image_rgb, source_name = await _decode_request_image(file, sample_id)
        try:
            return generate_preprocessing_previews(image_rgb, source_name)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/analyze", response_model=AnalysisResult)
    async def analyze_fundus(
        file: Optional[UploadFile] = File(default=None),
        sample_id: Optional[str] = Form(default=None),
        model_type: str = Form(default="multitask_fpn"),
        preprocess_mode: str = Form(default="raw"),
        eye_laterality: str = Form(default="OD"),
        lesion_threshold: float = Form(default=0.45),
    ):
        image_rgb, source_name = await _decode_request_image(file, sample_id)
        try:
            return run_single_analysis(
                image_rgb=image_rgb,
                source_name=source_name,
                model_type=model_type,
                preprocess_mode=preprocess_mode,
                eye_laterality=eye_laterality,
                lesion_threshold=lesion_threshold,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/ablation", response_model=AblationComparisonResponse)
    async def ablation_compare(
        file: Optional[UploadFile] = File(default=None),
        sample_id: Optional[str] = Form(default=None),
        preprocess_mode: str = Form(default="raw"),
        eye_laterality: str = Form(default="OD"),
        lesion_threshold: float = Form(default=0.45),
    ):
        image_rgb, source_name = await _decode_request_image(file, sample_id)
        try:
            return run_ablation_comparison(
                image_rgb=image_rgb,
                source_name=source_name,
                preprocess_mode=preprocess_mode,
                eye_laterality=eye_laterality,
                lesion_threshold=lesion_threshold,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/benchmarks")
    def benchmarks():
        return get_benchmarks_payload()

    @app.get("/api/benchmarks/figure/{figure_id}")
    def benchmark_figure(figure_id: str):
        figure_map = {
            "dual_confusion_matrices": PROJECT_ROOT / "evaluation_results_multitask_fpn" / "test" / "dual_confusion_matrices.png",
            "baseline_confusion_matrix": PROJECT_ROOT / "evaluation_results_baseline" / "test" / "confusion_matrix.png",
        }
        path = figure_map.get(figure_id)
        if path is None or not path.exists():
            raise HTTPException(status_code=404, detail="Benchmark figure not found")
        return FileResponse(path, media_type="image/png")

    @app.post("/api/report/docx")
    def export_docx_report(req: DocxReportRequest):
        docx_bytes = build_docx_report(req)
        safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in req.patient_id).strip("_") or "patient"
        filename = f"DR_Screening_Report_{safe_id}.docx"
        return Response(
            content=docx_bytes,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    # Serve compiled React + Vite SPA assets when frontend/dist exists
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="spa-assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")

        index_file = FRONTEND_DIST / "index.html"
        if full_path:
            candidate = (FRONTEND_DIST / full_path).resolve()
            try:
                if candidate.is_file() and candidate.is_relative_to(FRONTEND_DIST.resolve()):
                    return FileResponse(candidate)
            except Exception:
                pass

        if index_file.exists():
            # index.html names the hashed bundles, so it must never be cached
            return FileResponse(index_file, headers={"Cache-Control": "no-cache"})

        return HTMLResponse(
            content=(
                "<html><body style='font-family:sans-serif;background:#0b111a;color:#e2e8f0;padding:40px;'>"
                "<h2>RetinaAI Clinical Workstation — Frontend Build Pending</h2>"
                "<p>Run <code>npm install &amp;&amp; npm run build</code> inside <code>frontend/</code> to generate the UI bundle.</p>"
                "<p>API docs remain live at <a href='/docs' style='color:#38bdf8;'>/docs</a>.</p>"
                "</body></html>"
            ),
            status_code=200,
        )

    return app


def _find_available_port(host: str = "127.0.0.1", preferred_port: int = 7860, max_attempts: int = 10) -> int:
    """Returns preferred_port if bindable, otherwise finds the next open port in range."""
    import socket

    for offset in range(max_attempts):
        candidate = preferred_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, candidate))
                return candidate
            except OSError:
                continue
    return preferred_port


def main():
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    preferred_port = int(os.environ.get("PORT", "7860"))
    port = _find_available_port(host=host, preferred_port=preferred_port)

    app = create_app(warmup_on_boot=True)
    print("=" * 72, flush=True)
    print("RETINA-AI CLINICAL DIAGNOSTIC WORKSTATION (FastAPI + React/Vite)", flush=True)
    print("Authors: Roman Uddin (AUIC-7994) & Urooj Mueed (AUIC-7927)", flush=True)
    if port != preferred_port:
        print(f"[Notice] Port {preferred_port} is in use; binding cleanly on port {port}.", flush=True)
    print(f"Serving locally at http://{host}:{port}", flush=True)
    print("=" * 72, flush=True)
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
