# Changelog

All notable changes to MedInsight are documented here.

---

## [2.0.0] — 2025 — Full-stack upgrade

This release transforms the original single-notebook prototype into a complete,
deployed deep learning application.

### Added

**Dataset & Preprocessing**
- `dataset/preprocess.py` — CLI preprocessing pipeline: corruption detection, SHA-256 per-class deduplication, stratified 70/15/15 split, structured output directory
- `dataset/download_dataset.py` — Kaggle API download helper with class-count verification
- `dataset/dataset_info.json` — machine-readable dataset documentation (source, license, DOI, split counts)
- Expanded dataset from 45 images → 15,153 images (COVID-19 Radiography Database, Kaggle)

**Training (Google Colab)**
- `training/01_dataset_preprocessing.ipynb` — dataset download, cleaning, splitting, Drive persistence
- `training/02_model_training.ipynb` — two-phase transfer learning for VGG16, ResNet50, DenseNet121, EfficientNetB0; EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger callbacks; class-weighted loss
- `training/03_model_evaluation.ipynb` — test-set metrics (accuracy, macro F1, precision, recall, ROC-AUC), confusion matrices, ROC curves, Hugging Face Hub export

**FastAPI Backend**
- `backend/main.py` — three endpoints: `GET /health`, `GET /model-info`, `POST /predict`; CORS middleware; FastAPI lifespan for model loading
- `backend/model_loader.py` — Hugging Face Hub download at startup; `__stub__` mode for local development
- `backend/predictor.py` — architecture-specific ImageNet preprocessing; full image validation (type, size, decodability, dimensions)
- `backend/schemas.py` — Pydantic v2 request/response models
- `backend/requirements.txt` — `tensorflow-cpu==2.16.1` for Render free-tier compatibility

**React Frontend**
- `frontend/src/App.jsx` — backend status polling with warm-up banner
- `frontend/src/api.js` — Axios client with 503 cold-start retry and 90s timeout
- 7 components: Hero, Navbar, UploadSection (drag-and-drop), ResultSection (bar + radar charts via Recharts), ModelDashboard, AboutSection, Disclaimer
- Tailwind CSS v3 dark healthcare theme
- Vite dev-server proxy for local development

**Deployment**
- `render.yaml` — Render Blueprint: Python web service (backend) + static site (frontend)
- `DEPLOYMENT.md` — step-by-step Render deployment guide, troubleshooting table

**Testing**
- `tests/test_preprocessing.py` — 14 tests: SHA-256, corruption detection, deduplication, split fractions, no-overlap guarantee, reproducibility
- `tests/test_backend.py` — 12 tests: image validation, preprocessing correctness, Pydantic schemas
- `tests/test_integration.py` — live smoke tests against a running backend (`--backend-url` flag)
- `pytest.ini` — test configuration
- All 26 unit tests pass on Python 3.11, 3.12, 3.13

**Developer experience**
- `scripts/create_stub_model.py` — generates a local DenseNet121 stub (random weights) for integration testing without HF credentials
- `Makefile` — shortcuts for install, run, test, lint, clean
- `.gitignore` — dataset files, model weights, node_modules, `__pycache__`, `.pytest_cache` excluded
- `models/model_config_template.json` — documents expected config structure

### Changed
- Original `Medinsight1_F.ipynb` moved to `notebooks/` — preserved unmodified
- `README.md` — rewritten with full project documentation

### Original project (v1.0.0, preserved in `notebooks/`)
- Single Colab notebook
- VGG16 transfer learning
- 45 images (15 per class): Normal, Covid, Pneumonia
- No model saving, no backend, no frontend, no tests
