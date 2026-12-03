# System Architecture & Technical Specification (FYP Engineering Grade)

**Project Title:** Diabetic Retinopathy Severity Grading using Swin Transformer V2 & Feature Pyramid Network (FPN)  
**Department of Computing, Abasyn University Islamabad Campus**  
**Authors:** Roman Uddin (AUIC-7994) & Urooj Mueed (AUIC-7927)  
**Supervisor:** Dr. Sadaf Tanvir  
**Methodology:** Research & Development (R&D) Model using CRISP-DM  

---

## 1. Complete System Architecture & Multi-Scale Data Flow

The following diagram illustrates the upgraded clinical decision support pipeline, featuring multi-stage feature extraction, top-down Feature Pyramid Network (FPN) fusion, dual-head multi-task learning, and explainable AI:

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
        L4["Lateral 1x1 Conv (768 -> 256)"]
        L3["Lateral 1x1 Conv (384 -> 256)"]
        L2["Lateral 1x1 Conv (192 -> 256)"]
        L1["Lateral 1x1 Conv (96 -> 256)"]
        
        S4 --> L4 --> P4["P4: Deep Semantic Context (7x7x256)"]
        S3 --> L3
        L3 & P4 --> P3["P3: Vessel Anomalies & Exudates (14x14x256)"]
        S2 --> L2
        L2 & P3 --> P2["P2: Blot Hemorrhages (28x28x256)"]
        S1 --> L1
        L1 & P2 --> P1["P1: High-Resolution Microaneurysms (56x56x256)"]
    end
    
    subgraph Aggregation["Multi-Scale Feature Fusion & Representation"]
        P1 & P2 & P3 & P4 --> GAP["Global Average Pooling (GAP) across P1-P4"]
        GAP --> FUSED["Multi-Scale Fused Vector (1024 dims)"]
        FUSED --> BOTTLENECK["Shared Representation Bottleneck (512 dims, BatchNorm, GELU)"]
    end
    
    subgraph Heads["Multi-Task Dual Clinical Heads"]
        BOTTLENECK --> H1["Head 1: Clinical Triage (Referable vs Non-Referable DR)"]
        BOTTLENECK --> H2["Head 2: 5-Stage Ordinal Severity Grading (Stages 0 to 4)"]
    end
    
    subgraph XAI["Dual-Head Explainability Engine"]
        P2 -.-> CAM_SEV["Severity Grad-CAM (Focal Lesions)"]
        P4 -.-> CAM_TRI["Triage Grad-CAM (Global Quadrant Referral)"]
        CAM_SEV --> QUANT["Quantitative Lesion Index (Involvement % & Peak Quadrant)"]
    end
    
    H1 & H2 & CAM_SEV & CAM_TRI & QUANT --> UI["Clinical Diagnostic Workstation (Gradio Dashboard)"]
```

---

## 2. Multi-Scale Feature Pyramid Network (FPN) Formulation

Standard Vision Transformers rely exclusively on the final layer for classification. In Diabetic Retinopathy, this presents a severe clinical limitation:
- **Tiny Microaneurysms ($< 15 \mu\text{m}$)** appear at fine pixel scales and are severely blurred by the $32\times$ downsampling at Stage 4.
- **Neovascularization & Quadrant Hemorrhages** require global context spanning the entire fundus.

Our architecture overcomes this by implementing lateral skip connections and top-down bilinear feature interpolation:

$$\mathbf{P}_4 = \text{Conv}_{3\times 3}\Big(\text{Lateral}_{1\times 1}(\mathbf{C}_4)\Big)$$
$$\mathbf{P}_k = \text{Conv}_{3\times 3}\Big(\text{Lateral}_{1\times 1}(\mathbf{C}_k) + \text{Upsample}_{2\times}(\mathbf{P}_{k+1})\Big), \quad k \in \{3, 2, 1\}$$

All pyramid feature maps $\mathbf{P}_1, \mathbf{P}_2, \mathbf{P}_3, \mathbf{P}_4$ have uniform channel depth $d = 256$, which are global average pooled and concatenated:
$$\mathbf{V}_{\text{fused}} = \big[\text{GAP}(\mathbf{P}_1) \,\|\, \text{GAP}(\mathbf{P}_2) \,\|\, \text{GAP}(\mathbf{P}_3) \,\|\, \text{GAP}(\mathbf{P}_4)\big] \in \mathbb{R}^{1024}$$

---

## 3. Composite Multi-Task Ordinal Focal Loss

To address class imbalance and penalize cross-stage medical classification errors proportionally to their clinical severity, we formulate a composite optimization objective:

$$\mathcal{L}_{\text{total}} = \lambda_{\text{triage}} \cdot \mathcal{L}_{\text{triage}} + \lambda_{\text{grade}} \cdot \Big(\mathcal{L}_{\text{focal}} + \beta_{\text{ord}} \cdot \mathcal{L}_{\text{ord}}\Big)$$

### A. Binary Clinical Triage Loss
$$\mathcal{L}_{\text{triage}} = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$
Where $p_t$ is predicted probability for Referable DR (Stages $2, 3, 4$), using $\gamma = 2.0, \alpha = 0.75$ to aggressively penalize missed sight-threatening pathology.

### B. Multi-Class Focal Loss
$$\mathcal{L}_{\text{focal}} = -\sum_{c=0}^4 \alpha_c (1 - p_c)^\gamma \log(p_c)$$
Where $\alpha_c$ is inversely proportional to class frequency, prioritizing rare Stage 3 (Severe DR) samples.

### C. Quadratic Ordinal Penalty Loss
Standard cross-entropy penalizes all errors identically ($|0 - 1| = |0 - 4|$). Our ordinal penalty directly mirrors Quadratic Weighted Kappa (QWK):
$$\mathcal{L}_{\text{ord}} = \frac{1}{(N - 1)^2} \sum_{c=0}^4 (c - y_{\text{true}})^2 \cdot p_c$$

---

## 4. Ophthalmic Preprocessing: Ben Graham's Illumination Normalization

Fundus camera artifacts, flash glare, and varying pupil dilations are neutralized using local Gaussian subtraction:
$$I_{\text{norm}}(x, y) = 4 \cdot I(x, y) - 4 \cdot \Big(I * \mathcal{G}_\sigma\Big)(x, y) + 128$$
Where $\mathcal{G}_\sigma$ is a Gaussian kernel with $\sigma = 10$. This normalizes intra-retinal illumination gradients while boosting vessel and lesion boundaries.

---

## 5. Quantitative Lesion Localization & Quadrant Index

Beyond visual heatmaps, the system computes:
1. **Lesion Involvement Percentage**:
   $$\text{Involvement} = \frac{\sum_{(x, y) \in \text{Disc}} \mathbb{I}(\text{CAM}(x, y) \ge \tau)}{\sum_{(x, y) \in \text{Disc}} 1} \times 100\%$$
2. **Quadrant Localization**: Divides the retinal disc about its centroid $(c_x, c_y)$ into Superior-Temporal (ST), Superior-Nasal (SN), Inferior-Temporal (IT), and Inferior-Nasal (IN), identifying the exact pathological focus.
