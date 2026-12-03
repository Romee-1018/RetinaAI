@echo off
TITLE Multi-Task FPN Swin V2 Dual-Head Clinical Evaluator
echo ============================================================
echo Running Multi-Task FPN Dual-Head Evaluation
echo Model: Swin Transformer V2 + Feature Pyramid Network (FPN)
echo Tasks: 1) Clinical Triage (Referable DR)  2) 5-Stage Severity
echo Authors: Roman Uddin (7994) and Urooj Mueed (7927)
echo Abasyn University Islamabad Campus
echo ============================================================
echo.

IF EXIST ".venv\Scripts\python.exe" (
    echo Using Virtual Environment Python...
    ".venv\Scripts\python.exe" src\evaluate_multitask.py
) ELSE (
    echo Using System Python...
    python src\evaluate_multitask.py
)

echo.
echo Dual-head evaluation complete. Reports saved to evaluation_results_multitask_fpn\
pause
