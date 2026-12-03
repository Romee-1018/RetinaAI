# FYP Viva & Defense Examination Guide (Master Defense Edition)

**Project Title:** Diabetic Retinopathy Severity Grading using Swin Transformer V2 & Feature Pyramid Network (FPN)  
**Department of Computing, Abasyn University Islamabad Campus**  
**Team:** Roman Uddin (AUIC-7994) & Urooj Mueed (AUIC-7927)  
**Supervisor:** Dr. Sadaf Tanvir  

This comprehensive guide prepares the team to defend their Final Year Project before the university examination committee, external evaluators, and department faculty. It provides rigorous, mathematically and clinically grounded answers to the 28 most critical questions.

---

## 🎯 Section 1: Architectural Contributions & FPN Integration

### Q1: Where is your architectural contribution? Why not just use a standard timm model?
**Answer:**
A standard `timm` classification model applies a single linear projection directly on the final stage tokens ($C_4$). For Diabetic Retinopathy, this is an architectural failure:
- Small vascular lesions like **microaneurysms ($< 15 \mu\text{m}$)** exist at fine spatial scales ($56\times 56$ in Stage 1) and are completely smoothed out by the $32\times$ spatial downsampling at Stage 4 ($7\times 7$).
- Conversely, clinical staging criteria like the **4-2-1 rule** (venous beading, IRMA, multi-quadrant hemorrhages) require global contextual perception.
**Our Contribution:**
We architected a custom **Multi-Scale Feature Pyramid Network (FPN)** on top of Swin Transformer V2. We tapped feature maps from all 4 stages ($C_1, C_2, C_3, C_4$), projected them into a uniform 256-dimensional space via lateral $1\times 1$ convolutions, and performed top-down bilinear feature fusion with anti-aliasing $3\times 3$ smoothing. This allows high-resolution microvascular details from early stages to be directly informed by deep semantic context from later stages.

### Q2: What are the exact tensor dimensions flowing through your FPN?
**Answer:**
1. **Swin V2 Stages:**
   - Stage 1: $C_1 \in \mathbb{R}^{B \times 96 \times 56 \times 56}$
   - Stage 2: $C_2 \in \mathbb{R}^{B \times 192 \times 28 \times 28}$
   - Stage 3: $C_3 \in \mathbb{R}^{B \times 384 \times 14 \times 14}$
   - Stage 4: $C_4 \in \mathbb{R}^{B \times 768 \times 7 \times 7}$
2. **FPN Top-Down Fusion:**
   - Lateral projections convert all channel depths to $d = 256$.
   - $P_4 = \text{Smooth}(\text{Lateral}(C_4)) \in \mathbb{R}^{B \times 256 \times 7 \times 7}$
   - $P_3 = \text{Smooth}(\text{Lateral}(C_3) + \text{Upsample}_{2\times}(P_4)) \in \mathbb{R}^{B \times 256 \times 14 \times 14}$
   - $P_2 = \text{Smooth}(\text{Lateral}(C_2) + \text{Upsample}_{2\times}(P_3)) \in \mathbb{R}^{B \times 256 \times 28 \times 28}$
   - $P_1 = \text{Smooth}(\text{Lateral}(C_1) + \text{Upsample}_{2\times}(P_2)) \in \mathbb{R}^{B \times 256 \times 56 \times 56}$
3. **Multi-Scale Aggregation:**
   - Each level is Global Average Pooled to a 256-dim vector: $v_1, v_2, v_3, v_4 \in \mathbb{R}^{256}$.
   - Concatenated into a multi-scale descriptor: $V_{\text{fused}} \in \mathbb{R}^{B \times 1024}$.
   - Passed through a shared 512-dim bottleneck with GELU and Dropout ($0.3$) before branching into dual clinical heads.

### Q3: Why Multi-Task Learning (Dual Heads)? Why not just classify into 5 stages?
**Answer:**
From a real-world tele-ophthalmology perspective, primary screening centers (rural clinics, basic health units) do not have retina specialists. Their primary bottleneck is **clinical triage**: *Does this patient need an immediate referral to an eye hospital, or can they be safely managed locally?*
By implementing **Dual-Head Multi-Task Learning**:
1. **Head 1 (Clinical Triage)**: Solves the binary classification problem: *Non-Referable DR* (Stages 0–1) vs *Referable DR* (Stages 2–4). It is optimized with high sensitivity ($> 95\%$) so that no patient at risk of blindness is sent home.
2. **Head 2 (Severity Grading)**: Solves the granular 5-stage ordinal classification for tertiary eye hospital specialists.
3. **Cross-Task Regularization**: Training both heads simultaneously forces the shared transformer representations to learn features that are mutually beneficial for both triage gating and fine-grained grading.

---

## 🔬 Section 2: Mathematical Loss Formulation & Class Imbalance

### Q4: Why is standard Cross-Entropy inappropriate for Diabetic Retinopathy, and how did you replace it?
**Answer:**
Standard Cross-Entropy assumes that all classes are nominal and independent:
$$\text{Cost}(\text{True}=0, \text{Pred}=1) = \text{Cost}(\text{True}=0, \text{Pred}=4)$$
In ophthalmology, misclassifying Stage 0 (Healthy) as Stage 1 (Mild) is a trivial borderline variance. Misclassifying Stage 0 as Stage 4 (Proliferative) is catastrophic malpractice!
**Our Solution: Composite Multi-Task Ordinal Focal Loss**:
$$\mathcal{L}_{\text{total}} = \lambda_{\text{triage}} \cdot \mathcal{L}_{\text{triage}} + \lambda_{\text{grade}} \cdot \Big(\mathcal{L}_{\text{focal}} + \beta_{\text{ord}} \cdot \mathcal{L}_{\text{ord}}\Big)$$
1. **Quadratic Ordinal Distance Penalty ($\mathcal{L}_{\text{ord}}$)**:
   $$\mathcal{L}_{\text{ord}} = \frac{1}{(N-1)^2} \sum_{c=0}^4 (c - y_{\text{true}})^2 \cdot p_c$$
   Directly penalizes the expected squared distance between predicted probability distribution and the true stage. This optimizes for **Quadratic Weighted Kappa (QWK)** directly within gradient backpropagation!
2. **Class-Weighted Focal Loss ($\mathcal{L}_{\text{focal}}$)**:
   Down-weights easy majority Stage 0 samples ($1,805$ images) using focusing parameter $\gamma = 2.0$, forcing gradient updates to focus on rare Stage 3 ($193$ images) samples.

---

## 🖼️ Section 3: Preprocessing & Ophthalmic Standardization

### Q5: What is Ben Graham's method, and why is it superior to standard image normalization?
**Answer:**
Retinal fundus cameras produce heavy illumination gradients: bright central flash glare, dark peripheral edges, and significant color cast differences between camera brands (e.g., Zeiss vs Topcon).  
**Ben Graham's Illumination Normalization**:
$$I_{\text{norm}} = 4 \cdot I - 4 \cdot \text{GaussianBlur}(I, \sigma=10) + 128$$
By subtracting local Gaussian blur, low-frequency illumination variations are filtered out, while high-frequency microvascular structures (retinal vessels, microaneurysms, hemorrhages) are sharply standardized across different clinics and patient pupil dilations.

---

## 📊 Section 4: Explainability & Quantitative Lesion Metrics

### Q6: How does your system move beyond simple "pretty heatmaps" to clinically accountable explainability?
**Answer:**
Most AI projects only display an uncalibrated colormap. Our workstation computes **quantitative clinical metrics**:
1. **Lesion Involvement Percentage**: We calculate the exact ratio of the circular retinal disc that is occupied by active anomaly activations ($\text{CAM} \ge \tau = 0.45$).
2. **Anatomical Quadrant Localization**: We divide the fundus disc around its centroid into 4 standard quadrants:
   - Superior-Temporal (ST)
   - Superior-Nasal (SN)
   - Inferior-Temporal (IT)
   - Inferior-Nasal (IN)
   The system reports the peak lesion quadrant, allowing ophthalmologists to correlate AI attention with visual field defects and fundus biomicroscopy.
3. **Dual-Head Saliency Comparison**: The user can toggle between *Triage CAM* (showing multi-quadrant referral drivers) and *Severity CAM* (showing focal microaneurysms).

---

## 👥 Section 5: Team Contributions & Execution Details

### Q7: What was the division of work between Roman Uddin and Urooj Mueed?
**Answer:**
- **Roman Uddin (AUIC-7994):** 
  - Designed the Swin Transformer V2 backbone and custom Feature Pyramid Network (FPN) architecture.
  - Formulated the Composite Multi-Task Ordinal Focal Loss with quadratic distance penalization.
  - Implemented the training loop, AdamW differential learning rate optimization, and quantitative benchmarking.
- **Urooj Mueed (AUIC-7927):** 
  - Designed the ophthalmic preprocessing pipeline (circular disc cropping, Ben Graham normalization, and CLAHE).
  - Developed the dual-head Grad-CAM explainability module, lesion involvement calculation, and quadrant analysis.
  - Built the interactive Clinical Diagnostic Workstation (FastAPI back end and React front end) for live screening demonstrations.
- **Joint Work:** Project proposal, thesis report documentation, experimental ablation study, and viva defense preparation.
