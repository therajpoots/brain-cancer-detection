# LGG Glioma Brain MRI Diagnostic Hub & Clinical Audit Sandbox

This repository hosts a premium medical AI diagnostics support pipeline and statistical validation sandbox designed for brain Lower-Grade Glioma (LGG) detection. The pipeline utilizes an **Attention U-Net** for tumor segmentation and a **Self-Attention CNN** for cancer classification, demonstrating that classifying isolated tumor cutouts (**System B**) significantly outperforms classifying raw MRI scans (**System A**) by mitigating skull/margin shortcut learning.

---

## 🔬 Core System Features

1. **MRI Scanner & Diagnostics**:
   - **Interactive Case Browser**: Comes preloaded with 8 sample MRI cases (4 tumor-free, 4 tumor-positive).
   - **Dual Model Analysis**: Automatically runs segmentations, computes tumor area, and outputs classification confidence.
   - **Calibrated Tumor Area**: Calculates physical lesion size in pixels, $\text{mm}^2$, and $\text{cm}^2$ (based on calibrated pixel spacing of $2.34\text{ mm} \times 2.34\text{ mm}$).
   - **Google Drive-Style Dark Preview Modal**: Zoom in on input scans, overlays, tumor cutouts, or XAI heatmaps for high-resolution inspection.

2. **Explainable AI (XAI) Saliency Maps**:
   - Implements standard **Grad-CAM** feature attribution mapping. It demonstrates that System B focuses strictly on malignant internal margins, whereas System A undergoes shortcut learning by activating on healthy margins and background bone artifacts.

3. **DeepSeek Oncology Narrative Reports**:
   - Integrates the DeepSeek LLM API to write publication-grade clinical summaries.
   - Compiles structured audits containing executive summaries, shortcut analyses, statistical explanations, and accountability statements.
   - Downloads a formal medical audit report as a clean PDF generated using **ReportLab**.

4. **Statistical Accountability Audit**:
   - Compares classifier performances on a 535-slice test set.
   - Computes **paired t-tests** and **McNemar's test** (both show $p = 0.000000$, validating System B's superiority).
   - Audits confounding interaction effects using **Two-Way ANOVA** to establish that demographic parameters (gender, grade) do not bias predictions.

---

## 📂 Project Structure

```
├── app.py                      # Flask web application & REST API
├── train.py                    # Dataset definitions, architectures, and model training
├── xai.py                      # Standard Grad-CAM and heatmap overlay implementation
├── generate_report.py          # DeepSeek narrative generation and PDF compiler
├── run_statistics.py           # Paired t-test, McNemar's, ANOVA, & bootstrap CI audit script
├── requirements.txt            # Python dependencies
├── .gitignore                  # Git ignore files configuration
├── unet_best.pth               # Pretrained Attention U-Net weights
├── classifier_a_best.pth       # Pretrained Classifier A (Raw images) weights
├── classifier_b_best.pth       # Pretrained Classifier B (Tumor cutouts) weights
├── templates/
│   └── index.html              # Multi-view HTML5 dashboard interface
└── static/
    ├── style.css               # Clinical glassmorphic light-theme styling
    └── script.js               # Event handling, dynamic case loading, zoom modal logic
```

---

## 🛠️ Setup & Installation Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/therajpoots/brain-cancer-detection.git
cd brain-cancer-detection
```

### 2. Configure Python Virtual Environment
Python 3.10 or 3.12 is recommended. Create and activate a clean environment:
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Place Dataset Slices
Download the [LGG Segmentation Dataset (Kaggle 3m)](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) and extract the `kaggle_3m` folder into the root of this project:
```
brain-cancer-detection/
├── kaggle_3m/
│   ├── TCGA_CS_4941_19960513/
│   ├── data.csv
│   └── ...
```

---

## 🚀 Running the Pipeline

### Option A: Run the Pretrained Web Application (Recommended)
Launch the clinical support web application. The code will automatically load pretrained weights for U-Net and CNN classifiers onto the CPU or CUDA:
```bash
python app.py
```
Open your web browser and navigate to: **`http://127.0.0.1:5000/`**

### Option B: Execute the Statistical Validation Audit
Run the test-set significance validation checks (paired $t$-test, McNemar's, bootstrap intervals, and ANOVA):
```bash
python run_statistics.py
```

### Option C: Retrain the Models
To train the segmentation U-Net and classifiers from scratch:
```bash
python train.py
```
*Note: Training will automatically cache images, execute validation epochs, save the best weights, and output training curve figures under `plots/`.*
