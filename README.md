# Diabetic Retinopathy Severity Grading & Clinical Triage using Multi-Task Swin Transformer V2 and Feature Pyramid Network (FPN)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![PyTorch 2.6 CUDA](https://img.shields.io/badge/PyTorch-2.6%20CUDA%20Accelerated-ee4c2c.svg)](https://pytorch.org/)
[![Architecture](https://img.shields.io/badge/Architecture-Swin%20V2%20%2B%20FPN%20%2B%20MultiTask-purple.svg)]()
[![Test QWK 0.9072](https://img.shields.io/badge/Test%20QWK-0.9072-success.svg)]()
[![Triage Sensitivity 91.9%](https://img.shields.io/badge/Triage%20Sensitivity-91.9%25-brightgreen.svg)]()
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
    
    H1 & H2 & CAM_SEV & CAM_TRI & QUANT --> UI["Clinical Diagnostic Workstation (FastAPI + React)"]
```

---

## 📊 Experimental Results & Benchmarks

Evaluated on the **APTOS 2019 Blindness Detection** dataset (3,662 fundus images), split by grade into **2,562 train / 550 validation / 550 test** images (seed 42). The validation images only choose the best epoch of each run; every figure below comes from the **test** images, which were never used for training or model selection. The earlier two-way split is kept in `data/processed/splits/v1_two_way/`.

### 1. Test Results

| Model Architecture | Multi-Scale FPN | Multi-Task Triage | Accuracy | Quadratic Weighted Kappa (QWK) | Macro F1 | Referral sens. / spec. | Parameters |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Swin Transformer V2 (Baseline Single-Head)** | ❌ | ❌ | 81.82% | 0.8865 | 0.6641 | 88.79% / 94.50% (derived) | 27.57M |
| **Swin V2 + FPN Multi-Task (Proposed, seed 7)** | ✅ | ✅ | **84.18%** | **0.9072** | **0.7045** | **91.93% / 94.50%** (own head) | 31.02M |

Referable = grade 2 or higher. Both models were retrained in December 2026 on the 2,562 training images (RTX 4060 laptop GPU, AMP, batch 16). The baseline stopped early after 19 epochs (best epoch 13, validation accuracy 85.09%); its file keeps the name `best_model_20epoch_resumed.pth` for compatibility.

**Multi-task runs and ablations** (10 epochs each, warm-started from the retrained baseline, checkpoint chosen by validation QWK):

| Run | Accuracy | QWK | Macro F1 | Referral sens. | Referral spec. | Severe recall |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Main configuration, mean ± sd of 3 seeds (42, 7, 2026) | 83.03 ± 1.10% | 0.8993 ± 0.0091 | 0.6875 ± 0.0148 | 89.84 ± 2.88% | 94.90 ± 0.47% | 0.483 ± 0.035 |
| Without warm start (ImageNet weights only) | 82.91% | 0.8959 | 0.6909 | 92.38% | 95.41% | 0.586 |
| Without ordinal penalty (β = 0) | 82.73% | 0.9042 | 0.6876 | 90.13% | 95.11% | 0.517 |
| Ben Graham preprocessing | 82.00% | 0.8936 | 0.6700 | 90.58% | 95.72% | 0.586 |

The shipped checkpoint is the seed-7 run (best epoch 8 of 10), chosen because it had the highest validation QWK (0.9157). On the test split the gain over the baseline is real but modest (mean QWK +0.013); the ablation differences lie within the spread between seeds. Severe NPDR (29 test images) remains the weakest grade for both models. Per-run metrics, histories and predictions (validation and test) are in `evaluation_results_multitask_fpn/training_runs/`; the first, invalid checkpoint and its results are in the `v1_two_way/` folders.

**Why the first checkpoint was replaced.** It was trained on a copy of APTOS 2019 whose class folders were numbered alphabetically, and its warm start loaded only 4 of 225 backbone tensors (`stages.N` vs `stages_N`). Both faults are fixed and covered by tests.

Quadratic Weighted Kappa (QWK) penalizes a prediction by the square of its distance from the true grade, so confusing No DR with Proliferative DR costs far more than confusing two neighboring grades.

### 2. Test Classification Report (5 DR Stages, 550 images)

**Proposed multi-task model (seed 7):**
```text
                  precision    recall  f1-score   support

           No DR     0.9818    0.9926    0.9872       271
            Mild     0.6607    0.6607    0.6607        56
        Moderate     0.7423    0.8067    0.7732       150
          Severe     0.5357    0.5172    0.5263        29
Proliferative DR     0.7241    0.4773    0.5753        44

        accuracy                         0.8418       550
        macro F1                         0.7045       550
```

**Baseline single-head model:**
```text
                  precision    recall  f1-score   support

           No DR     0.9711    0.9926    0.9818       271
            Mild     0.5789    0.5893    0.5841        56
        Moderate     0.6964    0.7800    0.7358       150
          Severe     0.5200    0.4483    0.4815        29
Proliferative DR     0.7826    0.4091    0.5373        44

        accuracy                         0.8182       550
       macro avg     0.7098    0.6439    0.6641       550
    weighted avg     0.8174    0.8182    0.8123       550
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
RetinaAI/
├── app.py                                   # Root Web App Launcher
├── requirements.txt                         # Pinned Dependencies (Torch, timm, FastAPI, etc.)
├── run_app.bat                              # Windows One-Click Web Interface Launcher
├── run_evaluation.bat                       # Windows One-Click Baseline Evaluation Runner
├── run_multitask_evaluation.bat             # Windows One-Click Dual-Head Multi-Task Evaluation Runner
├── setup_environment.bat                    # Automated Virtual Environment Setup
├── README.md                                # Flagship Project Documentation
│
├── data/
│   ├── raw/aptos/                           # Cached APTOS 2019 images (512 px, not in the repo)
│   ├── processed/splits/                    # Stratified Train / Val / Test Split CSVs
│   │   ├── train.csv                        # 2,562 Training Images
│   │   ├── val.csv                          # 550 Validation Images (epoch selection)
│   │   ├── test.csv                         # 550 Test Images (final results only)
│   │   └── v1_two_way/                      # Earlier 3,112 / 550 split, kept for the record
│   └── sample_test_images/                  # Curated Clinical Test Cases for Live Demos
│
├── models/                                 # .pth files: download from the GitHub release
│   ├── best_model_multitask_fpn.pth         # Multi-Task FPN checkpoint, seed 7 (118 MB)
│   ├── best_model_20epoch_resumed.pth       # Single-Head Baseline Checkpoint (316 MB)
│   └── model_metadata.json                  # Architectural Specs, Metrics & Hyperparameters
│
├── src/
│   ├── model.py                             # Baseline Swin Transformer V2 Architecture
│   ├── model_fpn_multitask.py               # Proposed Swin V2 + FPN + Multi-Task Architecture
│   ├── loss.py                              # Composite Multi-Task Ordinal Focal Loss
│   ├── preprocessing.py                     # Ben Graham Illumination Normalization & CLAHE
│   ├── dataset.py                           # Dynamic Preprocessing, Cropping & PyTorch Dataset
│   ├── train.py                             # Baseline Training Loop
│   ├── train_multitask_fpn.py               # Multi-Task FPN Training Pipeline (AdamW + Cosine LR)
│   ├── evaluate.py                          # Single-Head Evaluation & Confusion Matrix
│   ├── evaluate_multitask.py                # Dual-Head Clinical Evaluation & Dual Matrices
│   ├── inference.py                         # Production CLI Inference Engine & Dual-Head Grad-CAM
│   └── baselines.py                         # Verified benchmark table (CNN classes defined, not trained)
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
│   ├── verify_aptos_data.py                 # Automated Dataset Integrity Verification
│   ├── cache_aptos_images.py                # Border crop + 512 px image cache for fast training
│   ├── kaggle_experiments.py                # Multi-task experiment set (Kaggle or any GPU)
│   ├── make_kaggle_bundle.py                # Builds kaggle_bundle/ for the Kaggle dataset
│   └── DR_Grading_SwinTransformer_Pipeline.ipynb # Self-Contained Google Colab Notebook
│
├── kaggle_kernel/                           # Kaggle notebook (run.py + kernel-metadata.json)
├── tests/                                   # pytest suite: 41 unit, integration, API and training tests
├── evaluation_results_multitask_fpn/        # Metrics, predictions and the six retraining runs
│
└── docs/
    ├── Thesis_Final_2026/                   # FYP thesis (.docx + .pdf), figures, diagrams, screenshots
    ├── FYP. Proposal_final 7994.7927.docx   # Official FYP Proposal Document (.docx)
    ├── FYP_Defense_Presentation_AUIC_7994_7927.pptx # Defense slides
    ├── SYSTEM_ARCHITECTURE.md               # Detailed Architectural & Mathematical Spec
    ├── USER_GUIDE.md                        # Execution & Operational Manual
    └── RESEARCH_PAPER_DRAFT.md              # Research Paper Draft
```

---

## 🚀 Quick Start Guide

### 0. Install and download the model weights
The checkpoints are too large for git and are published as assets of the [v1.0 release](https://github.com/Romee-1018/RetinaAI/releases/tag/v1.0). Download both `.pth` files into `models/`:
```powershell
setup_environment.bat
Invoke-WebRequest https://github.com/Romee-1018/RetinaAI/releases/download/v1.0/best_model_multitask_fpn.pth -OutFile models\best_model_multitask_fpn.pth
Invoke-WebRequest https://github.com/Romee-1018/RetinaAI/releases/download/v1.0/best_model_20epoch_resumed.pth -OutFile models\best_model_20epoch_resumed.pth
```
The four demo images in `data/sample_test_images` come from the APTOS 2019 dataset (Kaggle competition data) and are included for demonstration only.

### 1. Launch the Clinical Diagnostic Workstation
Double click [`run_app.bat`](run_app.bat) or run:
```powershell
python app.py
```
Open your browser at `http://127.0.0.1:7860`.

### 2. Run CLI Diagnostic Inference
Grade any retinal fundus image from the terminal and export an explainability plot:
```powershell
python src/inference.py --image data/sample_test_images/case_03_grade2_moderate.png
```

### 3. Evaluate Both Models
```powershell
python src/evaluate_multitask.py --split test
python src/evaluate.py --split test --outdir evaluation_results_baseline/test
```
Use `--split val` for the validation images. `notebooks/create_test_split.py` recreates the test split from the earlier two-way split.

### 4. Run the Automated Tests
```powershell
.venv\Scripts\python.exe -m pytest tests -v
```

### 5. Retraining the Multi-Task Model

**Data.** The splits in `data/processed/splits` hold the official APTOS 2019 `id_code`s and ICDR grades. Get the 3,662 training images from the Kaggle competition (`aptos2019-blindness-detection`) or its mirror `RohanAi/Aptos-blindness-detection` on Hugging Face, then cache them:
```powershell
.venv\Scripts\python.exe notebooks\cache_aptos_images.py <folder with train_images>
```
Training and evaluation stop with an error if any split image is missing, and training refuses labels other than ICDR grades 0-4.

**Local GPU.**
```powershell
.venv\Scripts\python.exe src\train_multitask_fpn.py --epochs 10 --amp --seed 7
```
Options: `--seed`, `--no_warm_start`, `--beta_ordinal 0`, `--preprocess ben_graham`, `--workers`, `--max_train_batches` (smoke test).

**Kaggle GPU.** Build `kaggle_bundle/` (code, splits, baseline checkpoint), upload it as a private dataset and push `kaggle_kernel/`:
```powershell
.venv\Scripts\python.exe notebooks\make_kaggle_bundle.py <kaggle-username>
.venv\Scripts\python.exe -m kaggle.cli datasets create -p kaggle_bundle --dir-mode zip
.venv\Scripts\python.exe -m kaggle.cli kernels push -p kaggle_kernel
```
The notebook runs `notebooks/kaggle_experiments.py`: the main configuration with three seeds plus three ablations (no warm start, no ordinal loss, Ben Graham preprocessing). Results land in `/kaggle/working/results/<run>/` and can be fetched with `kaggle kernels output`. A `RUN_BUDGET_MIN` guard (default 330 min) stops new runs before the 6-hour weekly GPU quota runs out.

**Another machine.** The same script runs anywhere: set `EXP_CODE` (project folder), `EXP_WORK` (output folder), `DR_IMAGE_DIR` (cached images) and `EXP_EPOCHS`, then run `python notebooks/kaggle_experiments.py`. On Windows laptops, set the power mode to *Best performance* and exempt Python from power throttling (`powercfg /powerthrottling disable /path <python.exe>`); a background job was otherwise about three times slower.

---

## 👥 Authors & Team Contributions

| Team Member | Registration # | Primary Role & Contributions |
|---|---|---|
| **Roman Uddin** | `AUIC-7994` | Swin Transformer V2 model architecture, Feature Pyramid Network (FPN) integration, Composite Multi-Task Ordinal Focal Loss formulation, differential AdamW optimization, and quantitative benchmarking. |
| **Urooj Mueed** | `AUIC-7927` | Ophthalmic preprocessing pipeline, automated circular disc cropping, Ben Graham illumination normalization, Dual-Head Grad-CAM explainability, quantitative lesion index, and the clinical workstation (FastAPI back end and React front end). |
| **Joint Work** | — | Project proposal, thesis report documentation, experimental ablation study, and viva defense preparation. |

**Supervisor:** **Dr. Sadaf Tanvir**, Department of Computing, Abasyn University Islamabad Campus.

---

## 📚 Key References

1. Liu, Z. et al. (2022). *Swin Transformer V2: Scaling Up Capacity and Resolution*. IEEE/CVF CVPR, pp. 12009-12019.
2. Lin, T. Y. et al. (2017). *Feature Pyramid Networks for Object Detection*. IEEE/CVF CVPR, pp. 2117-2125.
3. Graham, B. (2015). *Kaggle Diabetic Retinopathy Detection Competition Winner's Report*.
4. Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. IEEE ICCV, pp. 618-626.
5. Wilkinson, C. P. et al. (2003). *Proposed international clinical diabetic retinopathy and diabetic macular edema disease severity scales*. Ophthalmology, 110(9), 1677-1682.
