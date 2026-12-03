@echo off
TITLE Diabetic Retinopathy FYP Environment Setup
echo ============================================================
echo Diabetic Retinopathy Severity Grading using Swin Transformer
echo Automatic Python Environment Setup and Dependency Installer
echo Abasyn University Islamabad Campus
echo ============================================================
echo.

IF NOT EXIST ".venv\Scripts\python.exe" (
    echo [1/3] Creating Python Virtual Environment...
    python -m venv .venv
    IF ERRORLEVEL 1 (
        echo [ERROR] Failed to create virtual environment. Ensure Python 3.10+ is installed and on PATH.
        pause
        exit /b 1
    )
    echo Virtual environment created successfully.
) ELSE (
    echo [1/3] Existing virtual environment found.
)

echo.
echo [2/3] Installing PyTorch with CUDA 12.4 Acceleration...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
IF ERRORLEVEL 1 (
    echo [WARNING] CUDA PyTorch installation encountered an issue. Falling back to CPU PyTorch...
    ".venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
)

echo.
echo [3/3] Installing Project Requirements...
".venv\Scripts\python.exe" -m pip install --default-timeout=180 -r requirements.txt

echo.
echo ============================================================
echo SETUP COMPLETE!
echo You can now run the web interface by double-clicking:
echo   run_app.bat
echo Or run model evaluation by double-clicking:
echo   run_evaluation.bat
echo ============================================================
pause
