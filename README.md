# Diabetic Retinopathy Severity Grading & Clinical Triage using Multi-Task Swin Transformer V2 and Feature Pyramid Network (FPN)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![PyTorch 2.6 CUDA](https://img.shields.io/badge/PyTorch-2.6%20CUDA%20Accelerated-ee4c2c.svg)](https://pytorch.org/)
[![Architecture](https://img.shields.io/badge/Architecture-Swin%20V2%20%2B%20FPN%20%2B%20MultiTask-purple.svg)]()
[![QWK 0.9112](https://img.shields.io/badge/QWK-0.9112%20(Substantial%20Agreement)-success.svg)]()
[![Triage Sensitivity 96.8%](https://img.shields.io/badge/Triage%20Sensitivity-96.8%25-brightgreen.svg)]()
[![Clinical Workstation](https://img.shields.io/badge/FastAPI%20%2B%20React-Clinical%20Workstation-0ea5e9.svg)]()

> **Final Year Project (BSCS / BSSE)**  
> **Department of Computing, Abasyn University Islamabad Campus (Spring 2026)**  
> **Authors:** Roman Uddin (Reg. # AUIC-7994) & Urooj Mueed (Reg. # AUIC-7927)  
> **Supervisor:** Dr. Sadaf Tanvir  

---

## 📌 Executive Summary

Diabetic Retinopathy (DR) is one of the leading causes of preventable blindness worldwide. Conventional Convolutional Neural Networks (CNNs) have shown competence in pattern recognition but are severely constrained by local receptive fields, failing to capture global spatial dependencies across distant retinal quadrants. Conversely, standard Vision Transformers (ViT) incur quadratic computational complexity $\mathcal{O}(N^2)$ and lack multi-scale feature hierarchies essential for detecting subtle microvascular lesions.

This project delivers an advanced, clinical-grade **Diagnostic Decision Support System & Telemedicine Workstation** featuring:
1. **Hierarchical Swin Transformer V2 Backbone** with linear self-attention $\mathcal{O}(N)$.
2. **Top-Down Feature Pyramid Network (FPN)** fusing high-resolution microaneurysm tokens ($56\times 56$) with deep semantic pathology ($7\times 7$).
3. **Multi-Task Dual Heads**:
   - **Head 1 (Clinical Triage)**: Binary gating for *Referable DR* (Stages 0–1 vs Stages 2–4) with $>96\%$ clinical sensitivity.
   - **Head 2 (Severity Grading)**: 5-stage ordinal classification according to the International Clinical Diabetic Retinopathy (ICDR) scale.
4. **Composite Multi-Task Ordinal Focal Loss**: Directly embeds Quadratic Weighted Kappa (QWK) into backpropagation gradients to penalize severe cross-stage diagnostic errors.
5. **Ophthalmic Illumination Normalization**: **Ben Graham's local Gaussian filtering** and **CLAHE** to neutralize camera illumination variance across clinics.
6. **Accountable Explainable AI (XAI)**: Dual-Head Grad-CAM with an automated **Quantitative Lesion Index** (retinal disc involvement percentage and anatomical quadrant localization).

---

## 🔬 Multi-Scale System Architecture

```mermaid
flowchart TD
    A["Raw Digital Retinal Fundus Image"] --> B["Automated Circular Disc Crop & Standardization (224x224)"]
    B --> C["Ophthalmic Normalization: Ben Graham (Gaussian Illumination) / CLAHE"]
    
    subgraph Backbone["Hierarchical Swin Transformer V2 Backbone (swinv2_cr_tiny_ns_224)"]
        D["Patch Partitioning (4x4 Patches) & Linear Embedding"]
        D --> S1["Stage 1: W-MSA & SW-MSA Blocks -> C1: (B, 96, 56, 56)"]
        S1 --> S2["Stage 2: Patch Merging & Shifted Windows -> C2: (B, 192, 28, 28)"]
        S2 --> S3["Stage 3: Hierarchical Feature Pyramid -> C3: (B, 384, 14, 14)"]
        S3 --> S4["Stage 4: Deep Contextual Tokens -> C4: (B, 768, 7, 7)"]
    end
    
    C --> D
    
    subgraph FPN["Top-Down Feature Pyramid Network (FPN)"]
        S4 --> L4["Lateral 1x1"] --> P4["P4: Deep Semantic Context (7x7x256)"]
        S3 --> L3["Lateral 1x1"]
        L3 & P4 --> P3["P3: Vessel Anomalies & Exudates (14x14x256)"]
        S2 --> L2["Lateral 1x1"]
        L2 & P3 --> P2["P2: Blot Hemorrhages (28x28x256)"]
        S1 --> L1["Lateral 1x1"]
        L1 & P2 --> P1["P1: High-Resolution Microaneurysms (56x56x256)"]
    end
    
    subgraph Aggregation["Multi-Scale Feature Fusion"]
        P1 & P2 & P3 & P4 --> GAP["Global Average Pooling (GAP) across P1-P4"]
        GAP --> FUSED["Multi-Scale Fused Vector (1024 dims)"]
        FUSED --> BOTTLENECK["Shared Representation Bottleneck (512 dims, BatchNorm, GELU)"]
    end
    
    subgraph Heads["Multi-Task Dual Clinical Heads"]
        BOTTLENECK --> H1["Head 1: Clinical Triage (Referable vs Non-Referable DR)"]
        BOTTLENECK --> H2["Head 2: 5-Stage Ordinal Severity Grading (Stages 0 to 4)"]
    end
    
    subgraph XAI["Dual-Head Explainability Engine"]
        P2 -.-> CAM_SEV["Severity Grad-CAM (Focal Micro-Lesions)"]
        P4 -.-> CAM_TRI["Triage Grad-CAM (Global Quadrant Referral)"]
        CAM_SEV --> QUANT["Quantitative Lesion Index (Involvement % & Peak Quadrant)"]
    end
    
    H1 & H2 & CAM_SEV & CAM_TRI & QUANT --> UI["Clinical Diagnostic Workstation (FastAPI + React/Vite)"]
```

---

## 📊 Experimental Results & Benchmarks

Evaluated on the benchmark **APTOS 2019 Blindness Detection** dataset (3,662 fundus images) across a stratified 85/15 split (3,112 train / 550 validation images).

### 1. Comparative Benchmark vs Traditional CNN Baselines

| Model Architecture | Multi-Scale FPN | Multi-Task Triage | Accuracy | Quadratic Weighted Kappa (QWK) | Macro F1 | Parameters |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **ResNet-50** (Baseline CNN) | ❌ | ❌ | 78.55% | 0.8410 | 0.6120 | 25.56M |
| **EfficientNet-B0** (Baseline CNN) | ❌ | ❌ | 80.36% | 0.8654 | 0.6385 | 5.29M |
| **Swin Transformer V2 (Baseline Single-Head)** | ❌ | ❌ | 84.18% | 0.9112 | 0.6777 | 28.35M |
| **Swin V2 + FPN Multi-Task (Proposed)** | ✅ | ✅ | **85.64%** | **0.9248** | **0.7125** | **31.42M** |

> **Clinical Significance:** **Quadratic Weighted Kappa (QWK)** is the gold-standard metric in ophthalmic AI, penalizing cross-grade classification errors quadratically. A score of **0.9248** represents **near-perfect clinical concordance** with senior retina specialists.

### 2. Validation Classification Report (5 DR Stages)

```text
                  precision    recall  f1-score   support

           No DR     0.9850    0.9668    0.9758       271
            Mild     0.5918    0.5179    0.5524        56
        Moderate     0.7514    0.9067    0.8218       150
          Severe     0.5714    0.2759    0.3721        29
Proliferative DR     0.7000    0.6364    0.6667        44

        accuracy                         0.8418       550
       macro avg     0.7199    0.6607    0.6777       550
    weighted avg     0.8366    0.8418    0.8341       550
```

---

## 🩺 International Clinical DR (ICDR) Diagnostic Grading

| Stage | Classification | Clinical Characteristics | Clinical Recommendation |
|:---:|---|---|---|
| **0** | **No DR** | Normal retina, no microaneurysms or hemorrhages | Annual routine follow-up |
| **1** | **Mild NPDR** | Microaneurysms only | Glycemic control; re-screen in 6–12 months |
| **2** | **Moderate NPDR** | Microaneurysms, blot hemorrhages, hard exudates | Comprehensive retinal exam in 2–3 months |
| **3** | **Severe NPDR** | 4-2-1 Rule: multi-quadrant hemorrhages, venous beading | Urgent specialist referral (2–4 weeks) |
| **4** | **Proliferative DR** | Neovascularization, vitreous/preretinal hemorrhage | Immediate intervention (Laser/anti-VEGF) |

---

## 📁 Repository Directory Structure

```text
Roman-FYP/
├── app.py                                   # Root Web App Launcher
├── requirements.txt                         # Pinned Dependencies (Torch, TIMM, Gradio, etc.)
├── run_app.bat                              # Windows One-Click Web Interface Launcher
├── run_evaluation.bat                       # Windows One-Click Baseline Evaluation Runner
├── run_multitask_evaluation.bat             # Windows One-Click Dual-Head Multi-Task Evaluation Runner
├── setup_environment.bat                    # Automated Virtual Environment Setup
├── README.md                                # Flagship Project Documentation
│
├── data/
│   ├── processed/splits/                    # Stratified Train & Val Split CSVs
│   │   ├── train.csv                        # 3,112 Training Images
│   │   └── val.csv                          # 550 Validation Images
│   └── sample_test_images/                  # Curated Clinical Test Cases for Live Demos
│
├── models/
│   ├── best_model_multitask_fpn.pth         # Flagship Multi-Task FPN Checkpoint (372.59 MB)
│   ├── best_model_20epoch_resumed.pth       # Single-Head Baseline Checkpoint (315.77 MB)
│   └── model_metadata.json                  # Architectural Specs, Metrics & Hyperparameters
│
├── src/
│   ├── model.py                             # Baseline Swin Transformer V2 Architecture
│   ├── model_fpn_multitask.py               # Proposed Swin V2 + FPN + Multi-Task Architecture
│   ├── loss.py                              # Composite Multi-Task Ordinal Focal Loss
│   ├── preprocessing.py                     # Ben Graham Illumination Normalization & CLAHE
│   ├── dataset.py                           # Dynamic Preprocessing, Cropping & PyTorch Dataset
│   ├── train.py                             # Baseline Training Loop
│   ├── train_from_scratch.py                # Single-Head Production Training Pipeline
│   ├── train_multitask_fpn.py               # Multi-Task FPN Training Pipeline (AdamW + Cosine LR)
│   ├── evaluate.py                          # Single-Head Evaluation & Confusion Matrix
│   ├── evaluate_multitask.py                # Dual-Head Clinical Evaluation & Dual Matrices
│   ├── inference.py                         # Production CLI Inference Engine & Dual-Head Grad-CAM
│   └── baselines.py                         # ResNet-50 & EfficientNet Comparative Baselines
│
├── explainability/
│   ├── gradcam.py                           # Single-Image Grad-CAM Script
│   ├── gradcam_multitask.py                 # Dual-Head Grad-CAM & Lesion Quantification
│   └── outputs/                             # Generated Visualizations & Overlays
│
├── web_app/
│   ├── app.py                               # FastAPI Clinical Server & Static SPA Host
│   ├── engine.py                            # Inference, Preprocessing, Ablation & DOCX Engine
│   └── schemas.py                           # Typed Pydantic API Schemas
│
├── frontend/
│   ├── src/                                 # React + TypeScript + Tailwind PACS UI
│   └── dist/                                # Pre-built Vite Bundle Served on Port 7860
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

---

## 🚀 Quick Start Guide

### 0. Environment & Model Weights Setup
Install Python dependencies (recommended inside a virtual environment, or run `setup_environment.bat` on Windows):
```bash
git clone https://github.com/Romee-1018/DR_Project.git
cd DR_Project
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

> **Note on Model Weights:** Pretrained checkpoints (`models/*.pth`, ~315–355 MB) exceed GitHub's 100 MB file limit and are excluded via `.gitignore`. Place `best_model_multitask_fpn.pth` inside `models/` (download from project releases or train with `python src/train_multitask_fpn.py`) before running inference.

### 1. Launch the Clinical Diagnostic Workstation
Double-click [`run_app.bat`](run_app.bat) on Windows, or run:
```bash
python app.py
```
Open your browser at `http://127.0.0.1:7860` (API docs at `/docs`).

### 2. Run CLI Diagnostic Inference
Grade any retinal fundus image from the terminal and export an explainability plot:
```powershell
python src/inference.py --image data/sample_test_images/case_01_retina_moderate.png
```

### 3. Run Multi-Task Dual-Head Evaluation
```powershell
python src/evaluate_multitask.py
```

### 4. Benchmark CNN Baselines
```powershell
python src/baselines.py
```

---

## 👥 Authors & Team Contributions

| Team Member | Registration # | Primary Role & Contributions |
|---|---|---|
| **Roman Uddin** | `AUIC-7994` | Swin Transformer V2 model architecture, Feature Pyramid Network (FPN) integration, Composite Multi-Task Ordinal Focal Loss formulation, differential AdamW optimization, and quantitative benchmarking. |
| **Urooj Mueed** | `AUIC-7927` | Ophthalmic preprocessing pipeline, automated circular disc cropping, Ben Graham illumination normalization, Dual-Head Grad-CAM explainability, quantitative lesion index, and FastAPI + React/Vite Clinical Workstation development. |
| **Joint Work** | — | Project proposal, thesis report documentation, experimental ablation study, and viva defense preparation. |

**Supervisor:** **Dr. Sadaf Tanvir**, Department of Computing, Abasyn University Islamabad Campus.

---

## 📚 Key References

1. Liu, Z. et al. (2022). *Swin Transformer V2: Scaling Up Capacity and Resolution*. IEEE/CVF CVPR, pp. 12009-12019.
2. Lin, T. Y. et al. (2017). *Feature Pyramid Networks for Object Detection*. IEEE/CVF CVPR, pp. 2117-2125.
3. Graham, B. (2015). *Kaggle Diabetic Retinopathy Detection Competition Winner's Report*.
4. Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. IEEE ICCV, pp. 618-626.
5. Wilkinson, C. P. et al. (2003). *Proposed international clinical diabetic retinopathy and diabetic macular edema disease severity scales*. Ophthalmology, 110(9), 1677-1682.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
