@echo off
TITLE Diabetic Retinopathy Screening Web Interface
echo ============================================================
echo Starting Diabetic Retinopathy Clinical Screening App
echo Model: Swin Transformer V2 (swinv2_cr_tiny_ns_224)
echo Authors: Roman Uddin (7994) and Urooj Mueed (7927)
echo Abasyn University Islamabad Campus
echo ============================================================
echo.

IF EXIST ".venv\Scripts\python.exe" (
    echo Using Virtual Environment Python...
    ".venv\Scripts\python.exe" app.py
) ELSE (
    echo Using System Python...
    python app.py
)

pause
