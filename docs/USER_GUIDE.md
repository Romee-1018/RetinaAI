# User Manual & Clinical Workstation Operation Guide

**Project Title:** Diabetic Retinopathy Clinical Triage & Severity Grading using Multi-Task Swin Transformer V2 and Feature Pyramid Network (FPN)  
**Department of Computing, Abasyn University Islamabad Campus**  
**Team:** Roman Uddin (AUIC-7994) & Urooj Mueed (AUIC-7927)  
**Supervisor:** Dr. Sadaf Tanvir  

---

## 🚀 Quick Start (One-Click Launch on Windows)

We provide pre-configured batch scripts for instant, error-free demonstration:

1. **Launch the Clinical Diagnostic Workstation**:
   Double click [`run_app.bat`](file:///c:/Users/arsal/Desktop/Roman-FYP/run_app.bat) or run:
   ```powershell
   python app.py
   ```
   Open your browser at `http://127.0.0.1:7860`.

2. **Run Dual-Head Multi-Task Clinical Evaluation**:
   Double click [`run_multitask_evaluation.bat`](file:///c:/Users/arsal/Desktop/Roman-FYP/run_multitask_evaluation.bat) or run:
   ```powershell
   python src/evaluate_multitask.py
   ```

3. **Run Single-Head Baseline Validation**:
   Double click [`run_evaluation.bat`](file:///c:/Users/arsal/Desktop/Roman-FYP/run_evaluation.bat) or run:
   ```powershell
   python src/evaluate.py
   ```

4. **One-Click Automated Environment Installer**:
   Double click [`setup_environment.bat`](file:///c:/Users/arsal/Desktop/Roman-FYP/setup_environment.bat) to automatically create `.venv`, install CUDA-enabled PyTorch, and install all dependencies.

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
python src/inference.py --image data/sample_test_images/case_01_retina_moderate.png --outdir inference_output
```

### 2. Retraining on Local GPU or Google Colab
To train or fine-tune the Multi-Task FPN architecture with differential learning rates:
```powershell
python src/train_multitask_fpn.py --epochs 20 --batch_size 8 --backbone_lr 1e-5 --head_lr 1e-4
```
**Key Arguments:**
- `--epochs`: Number of training iterations (default: 20).
- `--batch_size`: Batch size (default: 8 for 8GB VRAM).
- `--transfer_checkpoint`: Path to warm-start backbone weights (default: `models/best_model_20epoch_resumed.pth`).
- `--save_path`: Path for output weights (default: `models/best_model_multitask_fpn.pth`).

### 3. Comparative CNN Baseline Benchmarking
Print the benchmark evaluation table comparing Swin Transformer V2 against ResNet-50 and EfficientNet-B0:
```powershell
python src/baselines.py
```

### 4. Interactive Jupyter / Colab Demonstration
Open [`notebooks/DR_Grading_SwinTransformer_Pipeline.ipynb`](file:///c:/Users/arsal/Desktop/Roman-FYP/notebooks/DR_Grading_SwinTransformer_Pipeline.ipynb) in Jupyter Lab, VS Code, or Google Colab to execute the interactive step-by-step pipeline.

---

## 📁 Repository Map

```text
Roman-FYP/
├── app.py                                   # Root Web App Launcher
├── setup_environment.bat                    # One-Click Environment Setup
├── run_app.bat                              # One-Click Web Interface Runner
├── run_evaluation.bat                       # One-Click Baseline Evaluator
├── run_multitask_evaluation.bat             # One-Click Dual-Head Multi-Task Evaluator
├── README.md                                # Flagship Presentation Documentation
├── requirements.txt                         # Pinned Python Dependencies
│
├── data/
│   ├── processed/splits/                    # Stratified Train/Val Split CSVs
│   │   ├── train.csv                        # 3,112 Training Images
│   │   └── val.csv                          # 550 Validation Images
│   └── sample_test_images/                  # Curated Clinical Fundus Test Cases
│
├── models/
│   ├── best_model_multitask_fpn.pth         # Flagship Multi-Task FPN Checkpoint (372.59 MB)
│   ├── best_model_20epoch_resumed.pth       # Single-Head Baseline Checkpoint (315.77 MB)
│   └── model_metadata.json                  # Architectural Specs, Metrics & Hyperparams
│
├── src/
│   ├── model.py                             # Baseline Swin Transformer V2
│   ├── model_fpn_multitask.py               # Proposed Swin V2 + FPN Multi-Task
│   ├── loss.py                              # Composite Multi-Task Ordinal Focal Loss
│   ├── preprocessing.py                     # Ben Graham Illumination & CLAHE
│   ├── dataset.py                           # Dynamic Preprocessing & PyTorch Dataloaders
│   ├── train.py                             # Baseline Training Engine
│   ├── train_from_scratch.py                # Single-Head Production Training Pipeline
│   ├── train_multitask_fpn.py               # Multi-Task FPN Training Engine
│   ├── evaluate.py                          # Single-Head Evaluation Engine
│   ├── evaluate_multitask.py                # Dual-Head Evaluation Engine
│   ├── inference.py                         # Production CLI Inference Engine
│   └── baselines.py                         # ResNet-50 & EfficientNet Baselines
│
├── explainability/
│   ├── gradcam.py                           # Single-Image Grad-CAM Script
│   ├── gradcam_multitask.py                 # Dual-Head Grad-CAM & Lesion Quantification
│   └── outputs/                             # Visual Overlays & Saliency Maps
│
├── web_app/
│   └── app.py                               # Comprehensive Clinical Diagnostic Workstation
│
├── notebooks/
│   ├── create_splits.py                     # Stratified 85/15 Dataset Split Generator
│   ├── prepare_f_drive_dataset.py           # Parquet-to-Image Unpacker & Split Generator
│   ├── verify_aptos_data.py                 # Automated Dataset Integrity Verification
│   └── DR_Grading_SwinTransformer_Pipeline.ipynb # Self-Contained Google Colab Notebook
│
└── docs/
    ├── FYP_Final_Report_AUIC_7994_7927.docx # Official Abasyn University FYP Final Report (.docx)
    ├── FYP. Proposal_final 7994.7927.docx   # Official FYP Proposal Document (.docx)
    ├── generate_official_fyp_doc.py         # Automated University Document Generator
    ├── SYSTEM_ARCHITECTURE.md               # Detailed Architectural & Mathematical Spec
    ├── VIVA_DEFENSE_QUESTIONS.md            # Top 28 Viva Q&A for FYP Examination
    ├── USER_GUIDE.md                        # Execution & Operational Manual
    └── RESEARCH_PAPER_DRAFT.md              # Publication-Ready IEEE Research Paper Draft
```
