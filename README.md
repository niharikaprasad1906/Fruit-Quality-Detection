# Fruit Quality Grading System Using Image Processing and Machine Learning

An end-to-end computer vision and machine learning web application that automates fruit quality inspection and freshness grading. The app combines deep salient object segmentation (**U²-Net** via `rembg`), a feature-based **Random Forest** classifier, and optional **ResNet-18** transfer learning for image-based grading across 16 fruit-and-quality classes.

Developed for academic demonstration with a modern, responsive agricultural-technology dashboard built using **Streamlit**.

---

## 📋 Table of Contents

- [Overview & Architecture](#-overview--architecture)
- [Key Features](#-key-features)
- [Dataset Details](#-dataset-details)
- [Machine Learning Pipeline](#-machine-learning-pipeline)
- [Feature Engineering](#-feature-engineering)
- [Experimental Evaluation](#-experimental-evaluation)
- [Project Directory Structure](#-project-directory-structure)
- [Installation Guide (Windows)](#-installation-guide-windows)
- [Running the Application](#-running-the-application)
- [System Limitations](#-system-limitations)

---

## 🌟 Overview & Architecture

Inspecting fruit freshness manually in wholesale and retail agriculture is labor-intensive, subjective, and prone to error. This project delivers an automated, non-destructive optical grading system that processes digital photographs of fruits through an automated multi-stage pipeline:

```
┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
│  Fruit Image    │ ───►  │  U²-Net Deep    │ ───►  │  Alpha-Masked   │
│  (JPG / PNG)    │       │  Segmentation   │       │  Fruit Object   │
└─────────────────┘       └─────────────────┘       └─────────────────┘
                                                             │
                                                             ▼
┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
│ Final Prediction│ ◄───  │ Random Forest or│ ◄───  │ Fruit Image or │
│ (16 Classes)    │       │ ResNet-18       │       │ 7 Features     │
└─────────────────┘       └─────────────────┘       └─────────────────┘
```

1. **Input Acquisition:** Receives high-resolution fruit photos from standard cameras or smartphones.
2. **U²-Net Segmentation:** Strips background clutter, tables, plates, and ambient cast shadows using a deep salient object detection neural network.
3. **Feature Extraction:** Measures 3 HSV colour metrics and 4 horizontal adjacent GLCM texture metrics for the Random Forest path.
4. **Classification:** Uses either a trained 300-tree Random Forest on extracted features or an optional ResNet-18 model that learns directly from uploaded images.
5. **Interactive Dashboard:** Visualizes results, model probabilities, segmentation masks, feature statistics, and historical audit logs.

---

## ✨ Key Features

- **Multi-Class Multi-Fruit Support:** Identifies 8 different fruit species and predicts binary quality (Fresh vs. Rotten) across 16 total output classes.
- **Optional ResNet-18:** Uses an ImageNet-pretrained ResNet-18 image feature extractor with a trained 16-class prediction head.
- **Robust Background Removal:** Employs U²-Net neural network with automated fallback alpha thresholds (128 → 32 → 0) to ensure foreground fruit surface isolation.
- **Scientifically Formulated Features:** Extracts exact colour distribution metrics (Hue, Saturation, Value) and GLCM spatial texture metrics (Contrast, Homogeneity, Energy, Correlation).
- **Interactive Multi-Page Streamlit Dashboard:**
  - **🏠 Home / Dashboard:** Overview, workflow explanation, and benchmark summaries.
  - **🔍 Fruit Quality Analysis:** Real-time upload, segmentation, and classification with model probability scores and candidate class distribution.
  - **🖼️ Image Segmentation:** Side-by-side comparison of original image, U²-Net alpha mask, and isolated fruit.
  - **📊 Feature Analysis:** Interactive tables and charts explaining the numerical contribution of colour and texture.
  - **ℹ️ Model Information:** Full architectural hyperparameters, classification report, and confusion matrix.
  - **📜 Prediction History:** Persistent local SQLite database (`prediction_history.db`) with filtering, statistics, and CSV export.

---

## 🍓 Dataset Details

The system is trained and evaluated on 8 common commercial fruit varieties:

| Fruit Category | Quality Classes | Number of Target Classes |
| :--- | :--- | :--- |
| **Apple** | Fresh, Rotten | 2 |
| **Banana** | Fresh, Rotten | 2 |
| **Grape** | Fresh, Rotten | 2 |
| **Guava** | Fresh, Rotten | 2 |
| **Jujube** | Fresh, Rotten | 2 |
| **Orange** | Fresh, Rotten | 2 |
| **Pomegranate** | Fresh, Rotten | 2 |
| **Strawberry** | Fresh, Rotten | 2 |
| **Total** | **2 Quality States** | **16 Prediction Classes** |

The dataset contains 3,200 original images (200 per target class). The existing Random Forest benchmark uses segmented-image features and a stratified 80/20 split; the optional ResNet-18 trains directly on the original images.

---

## 🔬 Feature Engineering

The Random Forest model takes **exactly seven input features** in the following designated order:

1. **`mean_hue`** *(HSV)*: Dominant skin pigmentation. Differentiates fruit species (e.g., green guava vs. red strawberry) and ripening/oxidation browning.
2. **`mean_saturation`** *(HSV)*: Color vividness. Fresh produce exhibits vibrant, saturated skin, whereas aging fruit appears pale or greyish.
3. **`mean_brightness`** *(HSV)*: Surface luminance. Fungal growth, rot spots, and necrosis cause localized and global darkening.
4. **`contrast`** *(GLCM)*: Gray-level intensity variations between adjacent pixels. Bruised, moldy, and pitted surfaces yield higher contrast.
5. **`homogeneity`** *(GLCM)*: Surface uniformity. Smooth, undamaged fruit skins display high homogeneity.
6. **`energy`** *(GLCM)*: Angular Second Moment measuring textural regularity.
7. **`correlation`** *(GLCM)*: Spatial linear dependence of gray levels across the fruit surface.

All texture calculations use 8-bin grayscale quantization (`gray // 32`) on horizontally adjacent pixel pairs (`mask[:, :-1] & mask[:, 1:]`).

---

## 📊 Experimental Evaluation

The serialized Random Forest model (`models/best_fruit_quality_model.pkl`) was trained with the following hyperparameter settings:
- **Number of Estimators:** `300`
- **Class Weight:** `balanced_subsample`
- **Random State:** `42`
- **Execution Mode:** `n_jobs=-1` (multithreaded CPU)

### Recorded Offline Benchmark Results (640-sample stratified test split):
- **Overall Accuracy:** `80.47%`
- **Macro Average F1-Score:** `80.24%`
- **Weighted Average F1-Score:** `80.24%`

> **Note on Evaluation:** These figures reflect controlled offline test set benchmarks. Real-world performance will naturally vary depending on camera resolution, lighting uniformity, and foreign occlusions.

### Optional ResNet-18

ResNet-18 is trained directly from the 16 folders in `Original Image/` and does not use the seven handcrafted features for its prediction. It freezes the pretrained image feature extractor and trains a small classification head, which is much faster on CPU than full-network fine-tuning. Install the optional dependencies and train it from the project root:

```powershell
py -m pip install -r requirements-resnet.txt
py models/train_resnet.py
```

The script uses ImageNet pretrained weights, a reproducible stratified train/validation/test split, selects the best epoch using validation loss, and reports final metrics on the held-out 640-image test split. In the current run, ResNet-18 scored **92.03% test accuracy** and **91.95% macro F1**. The first run downloads pretrained weights. Training runs on CUDA when available and otherwise on CPU. It writes `models/best_resnet18_model.pth` and `models/resnet18_classification_report.csv`. When its optional dependencies and checkpoint are available, the analysis page offers both models and defaults to the lower-memory Random Forest. Keep the report separate from the existing Random Forest benchmark: their input pipelines differ, so compare metrics as experimental results rather than assuming equivalent preprocessing.

When ResNet-18 predicts **Rotten**, the analysis page also shows a dotted Grad-CAM attention outline. This is an approximate visual explanation of image regions that influenced the prediction, not a pixel-accurate rot detector; the training data contains image-level labels, not marked rot regions. Random Forest does not provide image-region localization.

---

## 📁 Project Directory Structure

```
Fruit-Quality-Grading/
│
├── app.py                             # Main Streamlit web application entry point
├── requirements.txt                   # Application dependencies
├── README.md                          # Complete project documentation
├── fruit_features_segmented.csv       # Extracted features dataset (3,200 records)
├── .streamlit/
│   └── config.toml                    # Streamlit theme and upload configuration
│
├── app_modules/                       # Reusable application modules
│   ├── __init__.py
│   ├── model_loader.py                # Cached model loader and class label mapping
│   ├── image_processing.py            # U²-Net background removal and mask extraction
│   ├── feature_extraction.py          # Exact HSV & GLCM feature calculations
│   ├── prediction.py                  # Random Forest inference & probability scoring
│   ├── resnet_model.py                # Optional ResNet-18 loading and image inference
│   └── database.py                    # SQLite operations & query functions
│
├── models/
│   ├── best_fruit_quality_model.pkl   # Preserved trained Random Forest model
│   ├── train_resnet.py                # Optional ResNet-18 training and evaluation
│   └── evaluate_best_model.py         # Evaluation and validation script
├── requirements-resnet.txt            # Optional PyTorch and torchvision dependencies
│
├── preprocessing/
│   ├── extract_features.py            # Original dataset feature extraction pipeline
│   └── automatic_segmentation.py      # GrabCut segmentation experiment
│
├── Original Image/                    # Original fruit dataset folders (16 categories)
├── segmented_classification_report.csv# Test classification metrics table
├── segmented_feature_importance.csv   # Feature importance rankings
└── segmented_confusion_matrix.png     # Saved evaluation confusion matrix plot
```

The original image dataset, generated evaluation outputs, and local SQLite
history database are not required for deployment. Dataset samples will not be
available in the app unless provided separately; image uploads work without
them.

---

## 💻 Installation Guide (Windows)

### Prerequisites
- Python 3.12 installed on Windows.
- Standard Command Prompt or PowerShell.

### Step 1: Open Terminal in Project Folder
Navigate to the project root:
```powershell
cd C:\Users\nihar\Downloads\Fruit-Quality-Grading
```

### Step 2: Install Required Dependencies
Install all required packages from `requirements.txt`:
```powershell
py -m pip install -r requirements.txt
```
*(Alternatively, if `py` is not in PATH: `python -m pip install -r requirements.txt`)*

> **Internet Connection Note:** On the first execution, `rembg` may download the U²-Net pre-trained ONNX model weights (`u2net.onnx`, ~176 MB) into your user profile directory (`~/.u2net/`). Subsequent runs operate completely offline.

---

## 🚀 Running the Application

Launch the Streamlit web server:

```powershell
py -m streamlit run app.py
```
*(Or `python -m streamlit run app.py`)*

The application will launch automatically in your default browser at:
`http://localhost:8501`

## ☁️ Deploying from GitHub with Render

1. Push the application files to GitHub, including `app.py`, `app_modules/`,
   `models/best_fruit_quality_model.pkl`, `requirements.txt`,
   `.streamlit/config.toml`, and `render.yaml`. The ResNet checkpoint and hero
   image under `assets/` are optional.
2. In [Render](https://render.com), create a new **Web Service** and connect
   the GitHub repository.
3. Render detects `render.yaml` and deploys the app using Python 3.12.3.
   Alternatively, configure the service manually with:
   - Build command: `pip install --upgrade pip && pip install -r requirements.txt`
   - Start command: `streamlit run app.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true`

The pinned dependencies were checked with the included model on Python 3.12.
The model file is about 66 MiB and must be present in the repository at the
path above. The first analysis may download U²-Net model weights (~176 MB), so
the app needs outbound network access and enough memory for CPU inference.
Prediction history is stored in a local SQLite file and is ephemeral on Render;
it may be lost when the app restarts or redeploys. Add a persistent disk if
prediction history must survive restarts.

The `Original Image/` dataset is excluded by `.gitignore` to avoid uploading
thousands of sample photos. The app supports uploaded images without it.
The root `requirements.txt` intentionally excludes PyTorch to reduce deployment
size and memory use. ResNet-18 is optional: install `requirements-resnet.txt`
and keep the trained `models/best_resnet18_model.pth` checkpoint to enable it.
ResNet inference uses substantially more memory and is not recommended on
Render's free instance. The app downsizes input images and keeps the U²-Net
session and optional ResNet model cached between analyses to avoid reinitializing
them for every image. This reduces repeat-analysis latency but uses more memory
while the app is idle; the first analysis still needs to initialize the session.

---

## ⚠️ System Limitations & Academic Considerations

1. **Surface Inspection Only:** The optical system inspects surface skin. Internal rot, seed degradation, or heart rot that does not express surface symptoms cannot be detected via standard RGB imaging.
2. **Lighting Sensitivity:** Extreme specular highlights, reflections, or very dim environments can shift calculated Hue and Brightness values.
3. **Occlusions & Angles:** If a rotten patch is positioned on the underside hidden from the camera lens, the model will classify based solely on the visible surface.
4. **Known Species Scope:** The model is specialized for the 8 trained fruit species. Unseen exotic fruit types will be matched to the closest statistical distribution among the 16 target classes.
