# 🩺 Diabetic Retinopathy AI Diagnostic Workstation
## Complete Project Guide & Explanation for Group Members

> **Project Title:** Diabetic Retinopathy Severity Grading & Clinical Triage using Multi-Task Swin Transformer V2 and Feature Pyramid Network (FPN)  
> **Institution:** Department of Computing, Abasyn University Islamabad Campus (AUIC)  
> **Team Members:** Roman Uddin (AUIC-7994) & Urooj Mueed (AUIC-7927)  
> **Supervisor:** Dr. Sadaf Tanvir  

---

## 📌 1. Project Ka Maqsad Aur Problem (Simple Terms Mein)

### Problem:
* **Diabetic Retinopathy (DR)** sugar (diabetes) ke mareezon ki ankhon ki bimari hai jo waqt par na pakri jaye to mareez hamesha ke liye andha ho sakta hai.
* Pakistan aur poori dunya mein eye specialists (ophthalmologists) boht kam hain aur mareez boht zyada.
* Gaon aur remote areas mein koi specialist doctor nahi hota jo ankh ka parda (retina) check kar sake.

### Hamara Solution (Yeh FYP Kya Karta Hai?):
* Humne ek **AI-powered clinical web software** banaya hai.
* Doctor ya technician mareez ki ankh ki fundus photo (color camera photo) upload karta hai.
* Model **chand seconds mein 2 baray kaam** karta hai:
  1. **Clinical Triage (Emergency Check):** Batata hai ke mareez ko specialist ke paas bhejna zaroori hai ya nahi (*Referable vs Non-Referable*, >96% sensitivity).
  2. **Severity Grading (5 Stages):** Batata hai bimari kis stage par hai:
     - Stage 0: No DR (Bikul theek)
     - Stage 1: Mild NPDR (Shuruati nuksan / chotay microaneurysms)
     - Stage 2: Moderate NPDR (Darmiana nuksan / khoon ke dhabbe)
     - Stage 3: Severe NPDR (Khatarnaak nuksan)
     - Stage 4: Proliferative DR (Nihayat shadeed / blindness ka khatra)
  3. **Explainable AI (Heatmap):** Ankh ke photo par laal rang ke heatmaps bana kar dikhata hai ke AI ne kis jagah khoon ya kharabi dekh kar faisla kiya (Grad-CAM).
  4. **Medical Report Generator:** 1-click se Word/Docx medical report download ho jati hai.

---

## 🧠 2. AI Architecture (Model Kaise Kaam Karta Hai?)

Hamara model sirf aam CNN nahi hai, balke cutting-edge **Multi-Scale Vision Transformer** hai:

```
[Retinal Fundus Image]
        │
        ▼
[Preprocessing: Ben Graham's Gaussian Filter & Circular Crop] (Camera lighting theek karna)
        │
        ▼
[Swin Transformer V2 Backbone] (Hierarchical Vision Transformer jo baray patterns seekhta hai)
        │
        ▼
[Feature Pyramid Network (FPN)] (Barik tareen microaneurysms aur bleeding spots ko pakarta hai)
        │
   ┌────┴────────────────────────┐
   ▼                             ▼
[Head 1: Triage]           [Head 2: Severity]
(Referable: Yes / No)       (Stage 0, 1, 2, 3, ya 4)
```

### Key Technical Points:
1. **Swin Transformer V2:** Traditional CNNs door ki cheezon ka rabta nahi samajh pate. Swin Transformer shifted windows use karta hai, jis se poori retina ka context milta hai.
2. **Feature Pyramid Network (FPN):** Retinopathy mein sab se pehli nishani microaneurysm hoti hai jo boht choti hoti hai. FPN har level (choti se barri detail) ko aapas mein jodta hai.
3. **Multi-Task Learning:** Ek hi network do kaam sath karta hai (Triage + Grading), jis se dono tasks ki accuracy behtar hoti hai.
4. **Composite Loss & QWK:** Training ke dauran Quadratic Weighted Kappa (QWK) optimize kiya gaya hai taake model agar ghalti kare to bari ghalti (e.g. Stage 0 ko Stage 4 kehna) na kare.

---

## 📊 3. Performance & Results (Numbers Jo Yaad Rakhne Hain)

* **Dataset:** APTOS 2019 Blindness Detection (3,662 retinal images).
* **Validation set:** 550 images (training ke liye 3,112).
* **Overall Accuracy:** **84.91%** (proposed multi-task model, seed 7). Baseline single-head Swin V2: 84.18%.
* **Quadratic Weighted Kappa (QWK):** **0.9265** (baseline 0.9112). 0.80 se upar ko "almost perfect agreement" mana jata hai.
* **Macro F1:** **0.6938** (baseline 0.6777). Severe class (sirf 29 images) sab se kamzor hai.
* **3 seeds ka average:** accuracy 84.67 ± 0.58%, QWK 0.9226 ± 0.0041.
* **Ablations:** warm start hatane se QWK 0.8954 tak gir jata hai; ordinal penalty hatane se QWK 0.9181; Ben Graham preprocessing se QWK 0.9092.
* **ResNet / EfficientNet:** code mein defined hain lekin train nahi kiye gaye, is liye in ke numbers report nahi kiye.
* **Triage Sensitivity:** **96.41%**, specificity **92.35%** (referral wale 223 mareezon mein se sirf 8 miss hue).

---

## 📁 4. Project Folder Structure (Kahan Kya Cheez Hai?)

* **`app.py` & `web_app/`:** FastAPI server jo backend logic aur AI model run karta hai.
* **`frontend/`:** Modern React + Vite clinical workstation user interface (dist folder mein pre-built UI majood hai).
* **`models/`:**
  - `best_model_multitask_fpn.pth`: Hamara trained multi-task AI model checkpoint (weights).
  - `model_metadata.json`: Model ki architecture aur hyperparameters.
* **`src/`:**
  - `models/`: Swin Transformer aur FPN ka PyTorch code.
  - `preprocessing/`: Ben Graham lighting normalization aur circular crop.
  - `explainability/`: Grad-CAM heatmaps aur quadrant lesion analysis.
* **`data/sample_test_images/`:** Test cases (har stage ki sample images) jo app mein direct load kar ke dikhai ja sakti hain.
* **`run_app.bat`:** Windows ka 1-click launcher jo application start karta hai.
* **`setup_environment.bat`:** Automated installer jo Python libraries install karta hai.

---

## 💻 5. Laptop Par Run Kaise Karein (Step-by-Step)

Apne laptop par chalane ke liye sirf yeh 3 simple steps karein:

### Step 1: Python Check Karein
* Laptop par **Python 3.10 ya 3.11 ya 3.12** install hona chahiye ([python.org](https://www.python.org)).
* Install karte waqt **"Add Python to PATH"** checkbox zaroor tick karein.

### Step 2: Environment Setup Karein (Sirf Pehli Bar)
* Folder mein **`setup_environment.bat`** file par double click karein.
* Yeh script khud hi virtual environment banaye gi aur PyTorch aur required libraries install kare gi.
* (Is mein internet speed ke hisaab se 5 se 10 minute lag sakte hain).

### Step 3: Web App Chalayein
* **`run_app.bat`** file par double click karein.
* Black window (terminal) open hogi aur message aayega:
  `Serving locally at http://127.0.0.1:7860`
* Apne browser (Chrome / Edge) mein yeh link kholein:
  👉 **http://127.0.0.1:7860**
* Application samne aa jayegi! Wahan sample image select karein ya nayi image upload karein aur **"Run Diagnostic Analysis"** dabayein.

---

## 🎯 6. Viva / Defense Expected Questions & Answers

**Q1: Aapne normal CNN (ResNet / VGG) ke bajaye Swin Transformer kyun use kiya?**  
*Jawab:* CNNs ka receptive field local hota hai, wo ankh ke mukhtalif hisson ke darmiyan lamba relation nahi dekh pate. Swin Transformer self-attention use karta hai jo linear complexity $\mathcal{O}(N)$ ke sath poori retina ka global context capture karta hai.

**Q2: FPN (Feature Pyramid Network) ka kya faida hua?**  
*Jawab:* Diabetic retinopathy mein boht barik nishaniyan hoti hain (jaise microaneurysms, jo chand pixels ke hote hain) aur barri bimariyan bhi (jaise blot hemorrhages). FPN high-resolution shallow features aur deep semantic features ko fuse karta hai taake barik lesions miss na hon.

**Q3: Multi-Task Architecture ka kya maqsad hai?**  
*Jawab:* Real clinic mein doctor pehle yeh dekhta hai ke mareez ko foran refer karna hai ya nahi (Triage). Phir severity stage dekhi jati hai. Hamare model mein do heads hain: Head 1 triage karta hai (>96% sensitivity) aur Head 2 five-stage grading karta hai.

**Q4: Grad-CAM heatmap kya explain karta hai?**  
*Jawab:* Deep learning "black box" hoti hai jis par doctor bharosa nahi karta. Grad-CAM ankh ki photo par highlight karta hai ke AI ne ankh ke kis quadrant (Superior-Temporal, Inferior-Nasal, etc.) aur kis lesion par focus karke faisla diya.

**Q5: Ben Graham preprocessing kya hai?**  
*Jawab:* Mukhtalif clinics mein mukhtalif retinal cameras hote hain; kisi mein light zyada hoti hai kisi mein kam. Ben Graham Gaussian blur subtraction ke zariye illumination normalize karta hai taake camera lighting se AI confuse na ho.

---
*Created for Final Year Project (FYP) — Abasyn University Islamabad Campus*
