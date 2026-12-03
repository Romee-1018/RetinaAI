@echo off
TITLE Diabetic Retinopathy Model Evaluator
echo ============================================================
echo Running Model Evaluation on APTOS 2019 Validation Set
echo Model: Swin Transformer V2 (swinv2_cr_tiny_ns_224)
echo Authors: Roman Uddin (7994) and Urooj Mueed (7927)
echo Abasyn University Islamabad Campus
echo ============================================================
echo.

IF EXIST ".venv\Scripts\python.exe" (
    echo Using Virtual Environment Python...
    ".venv\Scripts\python.exe" src\evaluate.py
) ELSE (
    echo Using System Python...
    python src\evaluate.py
)

echo.
echo Evaluation finished. Reports saved to evaluation_results_20epoch_resumed\
pause
