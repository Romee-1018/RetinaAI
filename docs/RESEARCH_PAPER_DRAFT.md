# Deep Hierarchical Swin Transformer V2 and Explainable Grad-CAM for Diabetic Retinopathy Severity Grading

**Roman Uddin**$^1$, **Urooj Mueed**$^1$, and **Dr. Sadaf Tanvir**$^2$  
$^1$Department of Computing, Abasyn University Islamabad Campus, Islamabad, Pakistan  
$^2$Department of Computing, Abasyn University Islamabad Campus, Islamabad, Pakistan  
*Emails: romee.emp@gmail.com, uroojmueed3@gmail.com*  

---

### Abstract
Diabetic Retinopathy (DR) is a premier vascular complication of diabetes mellitus and a prominent cause of preventable blindness in the global adult population. Early diagnosis and timely intervention are crucial to arrest visual deterioration; however, manual evaluation of digital fundus photography requires specialized ophthalmologists and is subject to inter-observer variability. Convolutional Neural Networks (CNNs) have established strong baseline capabilities in retinal image classification but are constrained by localized receptive fields that struggle with long-range retinal quadrant dependencies. In this study, we propose an automated clinical decision support framework utilizing the **Swin Transformer V2** architecture (`swinv2_cr_tiny_ns_224.sw_in1k`) integrated with **Gradient-weighted Class Activation Mapping (Grad-CAM)**. The architecture leverages hierarchical shifted-window multi-head self-attention, scaled cosine attention, and log-spaced continuous position bias. Evaluated on the benchmark APTOS 2019 Blindness Detection dataset across a 5-stage severity scale (No DR, Mild, Moderate, Severe, and Proliferative DR), our model attains an overall multi-class accuracy of **84.18%**, a weighted F1-score of **0.8341**, and a **Quadratic Weighted Kappa (QWK)** of **0.9112**. A multi-task extension with a Feature Pyramid Network and a separate referral head raises this to **84.91%** accuracy and a QWK of **0.9265**, with **96.41%** referral sensitivity and **92.35%** specificity (mean of three seeds: 84.67 ± 0.58% accuracy, QWK 0.9226 ± 0.0041). Furthermore, a custom spatial token reshape mechanism enables Grad-CAM to visualize subtle pathological biomarkers (microaneurysms, hemorrhages, and neovascularization), enhancing clinical interpretability and trust for tele-ophthalmology screening.

**Keywords**—Diabetic Retinopathy, Swin Transformer V2, Shifted Window Attention, Explainable AI, Grad-CAM, Tele-Ophthalmology, Computer-Aided Diagnosis.

---

### I. Introduction
Diabetic Retinopathy (DR) manifests as chronic progressive damage to the retinal microvasculature induced by sustained hyperglycemia. Pathological progression typically originates as Non-Proliferative Diabetic Retinopathy (NPDR)—marked by microaneurysms, intraretinal dot-and-blot hemorrhages, and lipid hard exudates—before escalating into high-risk Proliferative Diabetic Retinopathy (PDR), characterized by fragile pathological neovascularization prone to vitreous hemorrhage and tractional retinal detachment [1]. 

While routine dilated retinal screening significantly mitigates blindness, the disproportionate ratio of ophthalmologists to diabetic patients in low- and middle-income countries presents a critical healthcare bottleneck. Automated artificial intelligence (AI) screening systems offer a scalable solution. Early deep learning approaches predominantly relied on CNN backbones (e.g., VGG, ResNet, DenseNet). However, standard convolutional operators apply spatial inductive biases that prioritize local pixel neighborhoods, frequently missing global spatial context across distant retinal quadrants. Standard Vision Transformers (ViT) model global relationships but incur quadratic computational complexity $\mathcal{O}(N^2)$ with respect to image token count and lack multi-scale feature hierarchies essential for dense medical anomaly detection.

To address these limitations, this paper presents a complete clinical pipeline based on **Swin Transformer V2**, featuring:
1. Linear computational complexity $\mathcal{O}(N)$ via shifted-window self-attention.
2. A specialized spatial token reshape Grad-CAM explainability module.
3. An end-to-end clinical screening web interface deployed for tele-ophthalmology triage.

---

### II. Related Work
Automated DR assessment has progressed across three paradigms:
- **Handcrafted Feature Engineering (Pre-2015)**: Relied on thresholding, vessel segmentation, and morphological filtering to quantify lesion counts.
- **Convolutional Neural Networks (2015–2023)**: ResNet, EfficientNet, and DenseNet achieved high AUCs on Kaggle DR and APTOS competitions. However, CNNs often suffer performance drops when encountering varying illuminations and diverse camera resolutions.
- **Vision Transformers & Hybrids (2023–Present)**: ViT and hybrid CNN-transformer architectures demonstrated enhanced global context extraction. Nonetheless, standard ViTs lack multi-scale pyramid representations, whereas Swin Transformer builds multi-resolution feature maps by merging patches in successive stages [2].

---

### III. Methodology

#### A. Dataset & Preprocessing Pipeline
We employ the clinical **APTOS 2019 Blindness Detection** dataset (3,662 fundus images), annotated according to the International Clinical Diabetic Retinopathy (ICDR) scale (Stages 0–4). The data is partitioned into a stratified 85% training set (3,112 images) and a 15% validation set (550 images).
1. **Black-Border Cropping**: Uninformative black margins are dynamically detected using grayscale luminance thresholding ($\tau = 7$) and cropped.
2. **Spatial Standardization**: Retinal discs are standardized to $224 \times 224 \times 3$ via area-based interpolation (`cv2.INTER_AREA`).
3. **Data Augmentation**: Horizontal and vertical flips ($p=0.5$), affine rotations ($\pm 15^\circ$), and ImageNet mean/standard deviation normalization.

#### B. Swin Transformer V2 Architecture
We deploy the `swinv2_cr_tiny_ns_224.sw_in1k` backbone containing 4 hierarchical stages:
- **Patch Partitioning**: The $224 \times 224 \times 3$ image is split into non-overlapping $4 \times 4$ patches ($56 \times 56 = 3,136$ tokens).
- **Shifted Window Attention**: Window Multi-Head Self-Attention (W-MSA) is computed within local $7 \times 7$ windows. In successive blocks, Shifted Window Multi-Head Self-Attention (SW-MSA) shifts partitions diagonally by $(\lfloor M/2 \rfloor, \lfloor M/2 \rfloor) = (3, 3)$, establishing cross-window communication.
- **Scaled Cosine Attention**:
  $$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{\cos(Q, K)}{\tau} + B\right)V$$
  where $\tau$ is a learnable temperature parameter.

#### C. Spatial Token Reshape for Grad-CAM
Unlike CNNs with 4D feature maps $(B, C, H, W)$, stage 4 of Swin V2 outputs 1D token sequences $(B, 49, 768)$. We implement an explicit spatial permutation:
$$\mathbf{X} \in \mathbb{R}^{B \times 49 \times 768} \xrightarrow{\text{Reshape}} \mathbb{R}^{B \times 7 \times 7 \times 768} \xrightarrow{\text{Permute}} \mathbf{A} \in \mathbb{R}^{B \times 768 \times 7 \times 7}$$
Gradients of the target class score $y^c$ with respect to spatial activations $A_{i,j}^k$ yield channel weights $\alpha_k^c$, producing the localized saliency map:
$$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$

---

### IV. Experimental Results & Analysis

#### A. Quantitative Comparison
Our model was optimized using AdamW ($\text{lr} = 3 \times 10^{-5}$, weight decay $0.01$) and a Cosine Annealing learning rate scheduler for 20 epochs on GPU.

| Architecture | Accuracy (%) | Quadratic Weighted Kappa (QWK) | Macro F1 | Weighted F1 | Parameters |
|---|:---:|:---:|:---:|:---:|:---:|
| Swin Transformer V2 (single head) | 84.18 | 0.9112 | 0.6777 | 0.8341 | 27.57M |
| **Swin V2 + FPN, multi-task (seed 7)** | **84.91** | **0.9265** | **0.6938** | **0.8431** | **31.02M** |
| Swin V2 + FPN, mean ± sd of 3 seeds | 84.67 ± 0.58 | 0.9226 ± 0.0041 | 0.6855 ± 0.0099 | – | 31.02M |

The multi-task model was trained for 10 epochs (batch 16, mixed precision, backbone LR $10^{-5}$, head LR $10^{-4}$), warm-started from the single-head backbone. Ablations: without the warm start QWK drops to 0.8954; without the ordinal penalty it is 0.9181; Ben Graham preprocessing gives 0.9092. CNN baselines were not trained in this project, so no CNN figures are reported.

**Quadratic Weighted Kappa (QWK)** is the critical metric in ophthalmic grading, penalizing large inter-grade misclassifications quadratically. Our model achieves **0.9112**, indicating substantial concordance with retina specialists.

#### B. Per-Class Performance & Imbalance Discussion
- **No DR (Stage 0)**: Precision $0.9850$, Recall $0.9668$, F1 $0.9758$ ($n=271$).
- **Mild DR (Stage 1)**: Precision $0.5918$, Recall $0.5179$, F1 $0.5524$ ($n=56$).
- **Moderate DR (Stage 2)**: Precision $0.7514$, Recall $0.9067$, F1 $0.8218$ ($n=150$).
- **Severe DR (Stage 3)**: Precision $0.5714$, Recall $0.2759$, F1 $0.3721$ ($n=29$).
- **Proliferative DR (Stage 4)**: Precision $0.7000$, Recall $0.6364$, F1 $0.6667$ ($n=44$).

The lower recall on Severe DR ($27.59\%$) is attributed to significant dataset imbalance ($<5\%$ representation). Crucially, confusion matrix analysis shows that all misclassified Severe cases were predicted as adjacent Moderate ($15$) or Proliferative ($6$) stages; zero cases were classified as healthy No DR, preserving patient clinical triage safety.

---

### V. Clinical Interpretability & Telemedicine Deployment
The Grad-CAM heatmaps generated by our model accurately isolate pathological retinal landmarks:
- Localized attention on microaneurysms in early NPDR.
- Broad regional activation across lipid exudates and blot hemorrhages in Moderate and Severe stages.
- Focused clustering at neovascular tufts near the optic disc in Proliferative DR.

The system is deployed as a local web workstation (FastAPI back end, React front end) that shows the grade, the referral decision, class probabilities and Grad-CAM maps, and exports a screening report.

---

### VI. Conclusion
This project demonstrated that hierarchical Swin Transformer V2 models reach strong agreement with reference grades for diabetic retinopathy severity classification, and that adding a Feature Pyramid Network with a separate referral head improves agreement further (QWK 0.9112 to 0.9265). By integrating spatial token-reshaped Grad-CAM, the system bridges the gap between black-box AI algorithms and trustworthy clinical decision support for telemedicine.

---

### References
1. C. P. Wilkinson et al., "Proposed international clinical diabetic retinopathy and diabetic macular edema disease severity scales," *Ophthalmology*, vol. 110, no. 9, pp. 1677–1682, 2003.
2. Z. Liu et al., "Swin Transformer V2: Scaling Up Capacity and Resolution," *IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, pp. 12009–12019, 2022.
3. R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization," *IEEE Int. Conf. Comput. Vis. (ICCV)*, pp. 618–626, 2017.
