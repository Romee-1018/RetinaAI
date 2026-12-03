# User Manual & Clinical Workstation Operation Guide

**Project Title:** Diabetic Retinopathy Clinical Triage & Severity Grading using Multi-Task Swin Transformer V2 and Feature Pyramid Network (FPN)  
**Department of Computing, Abasyn University Islamabad Campus**  
**Team:** Roman Uddin (AUIC-7994) & Urooj Mueed (AUIC-7927)  
**Supervisor:** Dr. Sadaf Tanvir  

---

## 🚀 Quick Start (One-Click Launch on Windows)

We provide pre-configured batch scripts for instant, error-free demonstration:

1. **Launch the Clinical Diagnostic Workstation**:
   Double click [`run_app.bat`](../run_app.bat) or run:
   ```powershell
   python app.py
   ```
   Open your browser at `http://127.0.0.1:7860`.

2. **Run Dual-Head Multi-Task Clinical Evaluation**:
   Double click [`run_multitask_evaluation.bat`](../run_multitask_evaluation.bat) or run:
   ```powershell
   python src/evaluate_multitask.py
   ```

3. **Run Single-Head Baseline Validation**:
   Double click [`run_evaluation.bat`](../run_evaluation.bat) or run:
   ```powershell
   python src/evaluate.py
   ```

4. **One-Click Automated Environment Installer**:
   Double click [`setup_environment.bat`](../setup_environment.bat) to automatically create `.venv`, install CUDA-enabled PyTorch, and install all dependencies.

---

## 🖥️ Operating the Clinical Workstation (Web UI)

When you launch `app.py` (or `run_app.bat`), FastAPI serves the interactive React/Vite PACS workstation at `http://127.0.0.1:7860` across 4 operational workspaces:

### 1. Diagnostic Workstation (Primary Screening)
- **Ocular Laterality (`OD` / `OS`)**: Calibrates Nasal vs. Temporal retinal quadrant localization for Right (`OD`) or Left (`OS`) fundus photographs.
- **Model Ablation Selector**: Switch between **Proposed Swin V2 + FPN Multi-Task** (Dual-Head) and **Baseline Swin Transformer V2 (Single-Head)**.
- **Ophthalmic Preprocessing**: Choose **Raw Standardized Disc**, **Ben Graham Illumination Normalization**, or **CLAHE Microvascular Enhancement**.
- **Interactive PACS Saliency Viewer**: Inspect the **Standardized Fundus Disc**, **Severity Grad-CAM (FPN P2)**, and **Triage Grad-CAM (FPN P4)** side-by-side or in **Inspect & Zoom (1.0×–4.0×)** mode, with real-time **CAM Opacity**, **Colormap**, **Quadrant Crosshair**, and **Lesion Threshold ($\tau$)** controls.
- **Anatomical Quadrant Saliency Map**: Displays live lesion involvement % and quadrant intensity across **ST, SN, IT, IN**.

### 2. Preprocessing Lab
- Instant 3-up side-by-side comparison of **Raw Cropped Disc**, **Ben Graham ($\sigma=20$)**, and **CLAHE (LAB L-channel)** with scan quality telemetry before running inference.

### 3. Ablation & Benchmarks
- **Live Head-to-Head Comparison**: Run both Baseline Single-Head Swin V2 and Proposed Multi-Task FPN Swin V2 simultaneously on the active fundus image, alongside verified validation benchmarks and confusion matrices.

### 4. Clinical Report & Export Center
- Attach **Patient ID**, **Patient Name**, **Attending Clinician**, and **Clinical Remarks**, then either print/save as PDF or download an official formatted **`.docx` Screening Report** with embedded diagnostic figures.

---

## 💻 Command-Line (CLI) Execution Guide

### 1. Standalone Single-Image Inference
Grade any digital fundus photograph and export multi-panel diagnostic figures:
```powershell
python src/inference.py --image data/sample_test_images/case_03_grade2_moderate.png --outdir inference_output
```

### 2. Retraining on Local GPU or Google Colab
To train or fine-tune the Multi-Task FPN architecture with differential learning rates:
```powershell
python src/train_multitask_fpn.py --epochs 10 --batch_size 16 --amp --seed 7
```
**Key Arguments:**
- `--epochs`: Number of epochs (default: 20; the shipped model used 10).
- `--batch_size`: Batch size (default: 8; 16 with `--amp` fits in 8 GB VRAM).
- `--transfer_checkpoint`: Path to warm-start backbone weights (default: `models/best_model_20epoch_resumed.pth`).
- `--save_path`: Path for output weights (default: `models/best_model_multitask_fpn.pth`).

### 3. Verified Benchmark Table
Print the validation metrics of the baseline and the proposed model (read from `models/model_metadata.json`):
```powershell
python src/baselines.py
```

### 4. Interactive Jupyter / Colab Demonstration
Open [`notebooks/DR_Grading_SwinTransformer_Pipeline.ipynb`](../notebooks/DR_Grading_SwinTransformer_Pipeline.ipynb) in Jupyter Lab, VS Code, or Google Colab to execute the interactive step-by-step pipeline.

---

## 📁 Repository Map

The full directory tree is in the [README](../README.md#-repository-directory-structure). The model checkpoints are not stored in git; download them from the [v1.0 release](https://github.com/Romee-1018/RetinaAI/releases/tag/v1.0) into `models/`.
