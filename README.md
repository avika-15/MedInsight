# MedInsight 🩺

> **Educational research prototype.** This project is NOT a clinically validated diagnostic tool. It must NOT be used for medical diagnosis or any clinical purpose.

An end-to-end deep learning application that classifies chest X-rays into **COVID-19**, **Normal**, and **Viral Pneumonia** using transfer learning. Built to demonstrate large-scale dataset handling, multi-model experimentation, full-stack web development, and cloud deployment.

[![Tests](https://img.shields.io/badge/tests-26%20passed-brightgreen)](#testing)
[![Python](https://img.shields.io/badge/python-3.11-blue)](#installation)
[![License](https://img.shields.io/badge/license-MIT-blue)](#)

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Architecture](#2-architecture)
3. [Dataset](#3-dataset)
4. [Preprocessing Pipeline](#4-preprocessing-pipeline)
5. [Model Architectures](#5-model-architectures)
6. [Training Strategy](#6-training-strategy)
7. [Evaluation Results](#7-evaluation-results)
8. [Project Structure](#8-project-structure)
9. [Installation & Local Development](#9-installation--local-development)
10. [Training Instructions](#10-training-instructions-google-colab)
11. [API Documentation](#11-api-documentation)
12. [Render Deployment](#12-render-deployment)
13. [Limitations & Future Work](#13-limitations--future-work)

---

## 1. Problem Statement

The original project was a single Colab notebook that trained VGG16 on **45 images** (15 per class) — far too small to produce meaningful results. This upgrade transforms it into a production-grade application:

| Original | Upgraded |
|---|---|
| 45 images, 1 Colab notebook | 15,153 images, 3 structured notebooks |
| VGG16 only | VGG16 (baseline) + ResNet50 + DenseNet121 + EfficientNetB0 |
| No model saving | Best model exported to Hugging Face Hub |
| No web interface | FastAPI backend + React frontend |
| Local only | Deployed on Render (backend + static site) |
| No tests | 26 unit tests (preprocessing + backend) |

The classification problem: given a chest X-ray image, determine whether the patient shows findings consistent with COVID-19, normal chest anatomy, or viral pneumonia. This is a **3-class image classification** task using transfer learning on ImageNet-pretrained CNNs.

---

## 2. Architecture

```
┌────────────────────────────────────────────────────────────┐
│                         User                               │
└───────────────────────────┬────────────────────────────────┘
                            │  HTTPS
┌───────────────────────────▼────────────────────────────────┐
│        React + Vite Frontend  (Render Static Site)         │
│  Navbar · Hero · Drag-and-drop Upload · Result Charts      │
│  Model Dashboard · About · Disclaimer                      │
└───────────────────────────┬────────────────────────────────┘
                            │  POST /predict  (multipart/form-data)
                            │  GET  /health
                            │  GET  /model-info
┌───────────────────────────▼────────────────────────────────┐
│          FastAPI Backend  (Render Web Service)              │
│  tensorflow-cpu · Pillow · huggingface_hub · pydantic      │
└───────────────────────────┬────────────────────────────────┘
                            │  hf_hub_download  (once at startup)
┌───────────────────────────▼────────────────────────────────┐
│          Hugging Face Hub  (model storage)                  │
│  model.keras · model_config.json · evaluation_results.json │
└────────────────────────────────────────────────────────────┘

Training (offline — Google Colab T4 GPU):
  Kaggle Dataset ──► preprocess.py ──► 02_model_training.ipynb
  ──► 03_model_evaluation.ipynb ──► Hugging Face Hub upload
```

**Why this architecture?**
- Model weights are too large for Git. Hugging Face Hub provides free, versioned storage with a Python download API (`hf_hub_download`), making cold-start model loading simple.
- `tensorflow-cpu` on Render avoids pulling GPU CUDA libraries (~700 MB saved), keeping total memory within the 512 MB free-tier limit.
- Vite + React as a static site costs nothing on Render and deploys in under 3 minutes.

---

## 3. Dataset

| Property | Value |
|---|---|
| **Name** | COVID-19 Radiography Database |
| **Source** | [Kaggle — tawsifurrahman](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) |
| **License** | CC BY 4.0 |
| **DOI** | [10.1016/j.compbiomed.2021.104319](https://doi.org/10.1016/j.compbiomed.2021.104319) |
| **Citation** | Rahman, T. et al. *Computers in Biology and Medicine*, 132, 2021 |
| **Format** | PNG, 299×299 pixels |
| **Model input size** | 224×224 pixels |

### Classes used

| Class | Images | Notes |
|---|---|---|
| Normal | 10,192 | Healthy chest X-rays |
| COVID | 3,616 | COVID-19 positive |
| Viral_Pneumonia | 1,345 | Non-COVID viral pneumonia |
| **Total** | **15,153** | Lung_Opacity (6,012) excluded — see below |

> **Why exclude Lung_Opacity?** The original project uses three classes: Normal, Covid, Pneumonia. Lung_Opacity represents non-COVID lung infections and would require renaming/restructuring labels. Excluding it preserves full compatibility with the original notebook.

### Splits

| Split | Fraction | COVID | Normal | Viral_Pneumonia | Total |
|---|---|---|---|---|---|
| Train | 70% | ~2,531 | ~7,134 | ~942 | ~10,607 |
| Val | 15% | ~542 | ~1,529 | ~201 | ~2,272 |
| Test | 15% | ~543 | ~1,529 | ~202 | ~2,274 |

Splits are stratified by class. Image-level (not patient-level — this dataset does not include patient metadata in its public release).

---

## 4. Preprocessing Pipeline

**Script:** `dataset/preprocess.py`

```
Raw dataset
    │
    ▼
1. Scan images per class
   (supports CLASS/images/ and CLASS/ directory structures)
    │
    ▼
2. Corruption check
   PIL.Image.verify() + load() — skips unreadable files
    │
    ▼
3. Per-class SHA-256 deduplication
   Removes exact duplicate files within each class
    │
    ▼
4. Stratified 70/15/15 split
   sklearn.model_selection.train_test_split with shuffle
    │
    ▼
5. Copy to output_dir/{train,val,test}/{class}/
    │
    ▼
6. Write split_stats.json
```

**Class imbalance handling:** Per-class weights computed with `sklearn.utils.class_weight.compute_class_weight('balanced')` and passed to `model.fit(class_weight=...)`. No synthetic oversampling — avoids data leakage.

**Approximate class weights:**

| Class | Weight |
|---|---|
| COVID | ~1.00 (most represented) |
| Normal | ~0.35 |
| Viral_Pneumonia | ~2.69 (least represented — upweighted) |

---

## 5. Model Architectures

All models share the same two-phase transfer learning pattern and the same classification head:

```
Pretrained CNN base (ImageNet weights)
    │
    ▼
GlobalAveragePooling2D          ← replaces Flatten, more parameter-efficient
BatchNormalization
Dense(N, relu)                  ← N=256 for VGG16/ResNet50/DenseNet121, 128 for EfficientNetB0
Dropout(rate)
Dense(N//2, relu)
Dropout(rate/2)
Dense(3, softmax)               ← 3-class output
```

| Model | Total params | Trainable (Phase A) | Fine-tune layers (Phase B) | Memory (inference) |
|---|---|---|---|---|
| **VGG16** *(baseline)* | ~21M | ~6.4M | Last 4 layers | ~550 MB ⚠ |
| **ResNet50** | ~25M | ~2.1M | Last 10 layers | ~310 MB |
| **DenseNet121** | ~8M | ~1.0M | Last 20 layers | ~220 MB ✅ |
| **EfficientNetB0** | ~5.3M | ~0.3M | Last 20 layers | ~180 MB ✅ |

> VGG16 is included for comparison with the original project but exceeds Render's free-tier 512 MB RAM limit for inference. Use DenseNet121 or EfficientNetB0 for deployment.

---

## 6. Training Strategy

Training runs entirely in Google Colab (T4 GPU free tier). Two phases per model:

### Phase A — Feature Extraction (up to 15 epochs)
Freeze the entire pretrained base. Train only the classification head.
- Optimizer: Adam, lr = 1e-3
- Loss: SparseCategoricalCrossentropy
- Purpose: establish a good initialisation for the head before touching base weights

### Phase B — Fine-Tuning (up to 20 epochs)
Unfreeze the top N layers of the base. Resume from Phase A best checkpoint.
- Optimizer: Adam, lr = 1e-5 (10× lower — avoids destroying pretrained features)
- Same loss and metrics

### Callbacks (both phases)
| Callback | Config |
|---|---|
| `EarlyStopping` | `monitor='val_loss'`, `patience=7`, `restore_best_weights=True` |
| `ReduceLROnPlateau` | `factor=0.3`, `patience=4`, `min_lr=1e-7` |
| `ModelCheckpoint` | `save_best_only=True`, monitors `val_loss` |
| `CSVLogger` | Appends epoch-by-epoch metrics to CSV |

### Data augmentation (training split only)
- Random horizontal flip
- Random brightness jitter (±10%)
- Random contrast jitter (90–110%)

---

## 7. Evaluation Results

> **These values are placeholders.** Fill them in after running `training/03_model_evaluation.ipynb`.
> Do not fabricate results — report what your Colab run actually produces.

| Model | Test Accuracy | Macro F1 | Macro Precision | Macro Recall | ROC-AUC |
|---|---|---|---|---|---|
| VGG16 (baseline) | — | — | — | — | — |
| ResNet50 | — | — | — | — | — |
| DenseNet121 | — | — | — | — | — |
| EfficientNetB0 | — | — | — | — | — |

Metrics are computed on the held-out test set (never seen during training or model selection). Evaluation includes per-class confusion matrices and per-class ROC curves (one-vs-rest, macro-averaged AUC).

---

## 8. Project Structure

```
MedInsight/
│
├── notebooks/                          # Original notebook — preserved, unchanged
│   └── Medinsight1_F.ipynb
│
├── training/                           # Run these in Google Colab (in order)
│   ├── 01_dataset_preprocessing.ipynb  # Download + clean + split dataset
│   ├── 02_model_training.ipynb         # Train VGG16/ResNet50/DenseNet121/EfficientNetB0
│   └── 03_model_evaluation.ipynb       # Metrics, plots, export to Hugging Face Hub
│
├── dataset/
│   ├── preprocess.py                   # CLI preprocessing pipeline
│   ├── download_dataset.py             # Kaggle API download helper
│   └── dataset_info.json               # Dataset documentation (source, license, splits)
│
├── models/
│   └── model_config_template.json      # Template — real config uploaded to HF Hub
│
├── backend/                            # FastAPI web service
│   ├── main.py                         # App entry point, routes, CORS, lifespan
│   ├── model_loader.py                 # HF Hub download + Keras model load
│   ├── predictor.py                    # Image validation, preprocessing, inference
│   ├── schemas.py                      # Pydantic request/response models
│   ├── requirements.txt                # Pinned dependencies
│   ├── __init__.py
│   └── .env.example                    # Environment variable template
│
├── frontend/                           # React + Vite static site
│   ├── src/
│   │   ├── App.jsx                     # Root component, backend status polling
│   │   ├── api.js                      # Axios client with 503 retry
│   │   ├── index.css                   # Tailwind base + custom utilities
│   │   ├── main.jsx
│   │   └── components/
│   │       ├── Hero.jsx                # Landing section with animated background
│   │       ├── Navbar.jsx              # Scroll-aware fixed navbar
│   │       ├── UploadSection.jsx       # Drag-and-drop upload + preview
│   │       ├── ResultSection.jsx       # Prediction card + bar + radar charts
│   │       ├── ModelDashboard.jsx      # Live metrics + architecture table
│   │       ├── AboutSection.jsx        # Pipeline cards + dataset attribution
│   │       └── Disclaimer.jsx          # Medical disclaimer banner
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js                  # Dev proxy + build chunk splitting
│   ├── tailwind.config.js
│   ├── postcss.config.js
│   └── .env.example
│
├── tests/
│   ├── conftest.py                     # sys.path setup
│   ├── test_preprocessing.py           # 14 tests — dataset pipeline
│   ├── test_backend.py                 # 12 tests — validation, preprocessing, schemas
│   └── test_integration.py             # Live backend smoke tests (--backend-url flag)
│
├── scripts/
│   └── create_stub_model.py            # Generates local stub model for dev without HF
│
├── render.yaml                         # Render Blueprint — both services declared
├── DEPLOYMENT.md                       # Step-by-step deployment + troubleshooting
├── pytest.ini
├── .gitignore
└── README.md
```

---

## 9. Installation & Local Development

### Prerequisites
- Python 3.11
- Node.js 18+

### Backend

```bash
# 1. Clone
git clone https://github.com/avika-15/MedInsight.git
cd MedInsight

# 2. Create and activate virtualenv
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate      # Mac / Linux

# 3. Install backend dependencies
pip install -r backend/requirements.txt

# 4. Configure environment
copy backend\.env.example backend\.env
```

Edit `backend/.env`:
```
# Option A — use a stub model (random weights, predictions are meaningless)
HF_MODEL_REPO=__stub__

# Option B — use the real trained model (after Colab training)
# HF_MODEL_REPO=your-username/medinsight-chest-xray
```

For Option A, generate the stub first:
```bash
python scripts/create_stub_model.py
```

```bash
# 5. Start the backend
uvicorn backend.main:app --reload --port 8000
# Interactive API docs: http://localhost:8000/docs
```

### Frontend

```bash
cd frontend
npm install
npm run dev
# App: http://localhost:5173
```

The Vite dev server proxies `/health`, `/predict`, `/model-info` to `localhost:8000` automatically — no extra config needed.

### Run all unit tests

```bash
pip install pytest   # if not already installed
pytest tests/ -k "not integration" -v
# Expected: 26 passed
```

### Run integration tests against a live backend

```bash
# Requires a running backend with model loaded
pytest tests/test_integration.py -v --backend-url http://localhost:8000

# Or against the deployed Render backend
pytest tests/test_integration.py -v --backend-url https://medinsight-backend.onrender.com
```

---

## 10. Training Instructions (Google Colab)

**Estimated total time: ~1.5–2.5 hours on a Colab T4 GPU**

### Step 1 — Preprocess the dataset

1. Open `training/01_dataset_preprocessing.ipynb` in [Google Colab](https://colab.research.google.com)
2. Set runtime to GPU: *Runtime → Change runtime type → T4 GPU*
3. Run all cells — downloads dataset via Kaggle API, cleans, splits, saves to Google Drive

You need a Kaggle API token (`kaggle.json`). Get it from [kaggle.com/settings → API → Create New Token](https://www.kaggle.com/settings).

### Step 2 — Train models

1. Open `training/02_model_training.ipynb`
2. Verify Google Drive is mounted and the processed dataset is present
3. Run all cells — trains VGG16, ResNet50, DenseNet121, EfficientNetB0 sequentially

> **Tip:** If the Colab session times out between models, set `MODELS_TO_TRAIN` to a single model name and re-run.

### Step 3 — Evaluate and export

1. Open `training/03_model_evaluation.ipynb`
2. Run evaluation cells — generates confusion matrices, ROC curves, comparison table
3. Set `HF_USERNAME` to your Hugging Face username in the upload cell
4. Run the upload cells — pushes `model.keras` and `model_config.json` to Hugging Face Hub
5. Note your `HF_MODEL_REPO` value (e.g. `your-username/medinsight-chest-xray`)
6. Update the results table in this README with your actual metrics

---

## 11. API Documentation

Interactive docs are available at `/docs` (Swagger UI) and `/redoc` on any running backend instance.

### `GET /health`

Returns service and model status. Used by Render as the health-check endpoint.

**Response `200`:**
```json
{
  "status": "ok",
  "model_loaded": true,
  "model_architecture": "densenet121",
  "version": "1.0.0"
}
```

---

### `GET /model-info`

Returns model metadata and test-set performance metrics stored in `model_config.json`.

**Response `200`:**
```json
{
  "model_architecture": "densenet121",
  "num_classes": 3,
  "classes": ["COVID", "Normal", "Viral_Pneumonia"],
  "input_size": [224, 224],
  "hf_repo": "your-username/medinsight-chest-xray",
  "test_metrics": {
    "accuracy": 0.94,
    "macro_f1": 0.91,
    "macro_precision": 0.92,
    "macro_recall": 0.90,
    "roc_auc": 0.97
  },
  "status": "ready"
}
```

**Response `503`:** Model still loading (normal during cold start — retry after a few seconds).

---

### `POST /predict`

Classify a chest X-ray image.

**Request:** `multipart/form-data`, field `file` — PNG or JPEG, max 10 MB, minimum 32×32 px.

**Response `200`:**
```json
{
  "predicted_class": "COVID",
  "confidence": 0.9312,
  "probabilities": [
    {"class_name": "COVID",           "probability": 0.9312},
    {"class_name": "Normal",          "probability": 0.0523},
    {"class_name": "Viral_Pneumonia", "probability": 0.0165}
  ],
  "model_architecture": "densenet121",
  "disclaimer": "This is an educational research prototype. Results must NOT be used for clinical diagnosis or medical decision-making."
}
```

`probabilities` is sorted descending by probability. All three values sum to 1.0.

**Error responses:**

| Code | Condition |
|---|---|
| `400` | Invalid file type, corrupted image, file too large/small, empty file |
| `422` | Missing `file` field in request |
| `503` | Model not yet loaded (startup in progress) |

---

## 12. Render Deployment

Full step-by-step instructions are in [DEPLOYMENT.md](./DEPLOYMENT.md).

### Quick reference

**Backend (Web Service)**

| Setting | Value |
|---|---|
| Runtime | Python 3 |
| Build command | `pip install -r backend/requirements.txt` |
| Start command | `uvicorn backend.main:app --host 0.0.0.0 --port $PORT` |
| Health check path | `/health` |
| Required env vars | `HF_MODEL_REPO`, `FRONTEND_URL` |

**Frontend (Static Site)**

| Setting | Value |
|---|---|
| Root directory | `frontend` |
| Build command | `npm install && npm run build` |
| Publish directory | `dist` |
| Required env vars | `VITE_API_URL` |

### Memory budget (Render free tier: 512 MB RAM)

| Component | Memory |
|---|---|
| Python process + TF imports | ~200 MB |
| DenseNet121 inference | ~220 MB |
| EfficientNetB0 inference | ~180 MB |
| **Total (DenseNet121)** | **~420 MB** ✅ fits |
| VGG16 inference | ~550 MB — exceeds free tier |

### Cold start behaviour

Render free tier sleeps after 15 minutes of inactivity. The first request after waking takes 30–90 seconds (Python startup + TF load + model download from HF Hub). The frontend displays a "Backend warming up" banner during this time and retries 503 responses automatically.

---

## 13. Limitations & Future Work

### Known limitations

| Limitation | Detail |
|---|---|
| Image-level splits | Dataset has no patient IDs — true patient-level splits are not possible |
| Single dataset | Only tested on Kaggle COVID-19 Radiography Database — generalisation unknown |
| 3-class scope | Does not distinguish bacterial pneumonia, tuberculosis, or other conditions |
| No saliency maps | Predictions are not visually explainable (no Grad-CAM) |
| Render cold start | Free tier sleeps after 15 min inactivity — first request takes ~30–90s |
| No calibration | Model confidence scores are not calibrated |

### Potential future improvements

- **Grad-CAM visualisation** — highlight the regions the model focused on
- **Vision Transformer (ViT)** — experiment with attention-based architecture
- **Multi-label classification** — a patient can have multiple overlapping conditions
- **External validation** — test on CheXpert or NIH ChestX-ray14 for generalisation
- **Confidence calibration** — temperature scaling post-training
- **Render paid tier** — $7/month eliminates cold starts, doubles RAM to 1 GB
- **CI/CD** — GitHub Actions to run tests on every push

---

## Dataset Attribution

This project uses the [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) by Tawsifur Rahman et al., licensed under CC BY 4.0.

> Rahman, T., Khandakar, A., Qiblawey, Y., Tahir, A., Kiranyaz, S., Kashem, S. B. A., Islam, M. T., Maadeed, S. A., Zughaier, S. M., Khan, M. S., & Chowdhury, M. E. H. (2021). Exploring the Effect of Image Enhancement Techniques on COVID-19 Detection using Chest X-ray Images. *Computers in Biology and Medicine*, 132, 104319. https://doi.org/10.1016/j.compbiomed.2021.104319

---

*MedInsight is a student research project. All results are for educational demonstration only and have no clinical validity.*
