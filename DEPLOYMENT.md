# MedInsight — Deployment Guide

This document covers:
1. [Local development with stub model](#1-local-development-stub-model)
2. [Local development with real model](#2-local-development-real-model)
3. [Render deployment](#3-render-deployment)
4. [Post-deployment verification](#4-post-deployment-verification)
5. [Troubleshooting](#5-troubleshooting)

---

## 1. Local development — stub model

Use this to develop and test the frontend ↔ backend integration **without** a trained model.

### Prerequisites
- Python 3.11
- Node.js 18+

### Steps

```bash
# Terminal 1 — Backend setup
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate      # Mac/Linux

pip install -r backend/requirements.txt

# Generate stub model (random weights — predictions are meaningless)
python scripts/create_stub_model.py

# Configure backend
copy backend\.env.example backend\.env
# Edit backend/.env, set:
#   HF_MODEL_REPO=__stub__

# Start backend
uvicorn backend.main:app --reload --port 8000
# → http://localhost:8000/docs
```

```bash
# Terminal 2 — Frontend setup
cd frontend
npm install

# Start frontend
npm run dev
# → http://localhost:5173
```

The frontend will proxy `/health`, `/predict`, `/model-info` to `localhost:8000` automatically.

Verify: open http://localhost:5173, upload any PNG image, click Analyze X-Ray.
Expected: a prediction response with random probabilities (stub model).

---

## 2. Local development — real trained model

After completing the Colab training notebooks:

```bash
# In backend/.env, set:
#   HF_MODEL_REPO=your-username/medinsight-chest-xray

# Start backend as before
uvicorn backend.main:app --reload --port 8000
```

The backend downloads the model from Hugging Face Hub on first startup (~200–300 MB).
The download is cached in `/tmp/medinsight_model_cache` for the session.

---

## 3. Render deployment

### 3a. Prepare the repository

```bash
# Make sure all changes are committed and pushed
git add .
git commit -m "Ready for deployment"
git push origin main
```

Verify these are NOT in Git (check `.gitignore`):
- `backend/.env`
- `models/stub/`
- `dataset/raw/`
- `dataset/processed/`
- `frontend/node_modules/`
- `frontend/dist/`

### 3b. Deploy the backend

1. Go to [dashboard.render.com](https://dashboard.render.com)
2. Click **New** → **Web Service**
3. Connect your GitHub repository
4. Configure:

   | Field | Value |
   |---|---|
   | Name | `medinsight-backend` |
   | Region | Oregon (US West) |
   | Branch | `main` |
   | Runtime | Python 3 |
   | Root Directory | *(leave empty — repo root)* |
   | Build Command | `pip install -r backend/requirements.txt` |
   | Start Command | `uvicorn backend.main:app --host 0.0.0.0 --port $PORT` |
   | Instance Type | Free |

5. Under **Environment**, add these variables:

   | Key | Value | Notes |
   |---|---|---|
   | `HF_MODEL_REPO` | `your-username/medinsight-chest-xray` | From Colab Notebook 3 |
   | `MODEL_ARCHITECTURE` | `densenet121` | Your best model |
   | `FRONTEND_URL` | *(set after Step 3c)* | |
   | `LOG_LEVEL` | `info` | |
   | `PYTHON_VERSION` | `3.11.0` | |

6. Click **Create Web Service**
7. Wait for build (~3–5 min) and deploy (~2–5 min for model download)
8. Test: `curl https://medinsight-backend.onrender.com/health`

   Expected response:
   ```json
   {"status":"ok","model_loaded":true,"model_architecture":"densenet121","version":"1.0.0"}
   ```

### 3c. Deploy the frontend

1. Click **New** → **Static Site**
2. Connect the same repository
3. Configure:

   | Field | Value |
   |---|---|
   | Name | `medinsight-frontend` |
   | Root Directory | `frontend` |
   | Build Command | `npm install && npm run build` |
   | Publish Directory | `dist` |

4. Under **Environment**, add:

   | Key | Value |
   |---|---|
   | `VITE_API_URL` | `https://medinsight-backend.onrender.com` |

5. Click **Create Static Site**
6. Wait for build (~2–3 min)
7. Note your frontend URL: `https://medinsight-frontend.onrender.com`

### 3d. Update backend CORS

Go back to the backend service → **Environment**:
- Set `FRONTEND_URL` = `https://medinsight-frontend.onrender.com`
- Click **Save Changes** → Render will trigger a redeploy automatically

### 3e. Alternative — Blueprint deploy (render.yaml)

If you prefer infrastructure-as-code:
1. Push `render.yaml` to your repo (already committed)
2. In Render dashboard: **New** → **Blueprint**
3. Connect repository → Render reads `render.yaml` and creates both services
4. Manually set the secret env vars (`HF_MODEL_REPO`, `FRONTEND_URL`, `VITE_API_URL`)
   in each service's Environment tab

> **Note:** `render.yaml` cannot store secrets — env vars with `sync: false`
> must always be set manually in the dashboard.

---

## 4. Post-deployment verification

Run against the live backend:

```bash
pip install pytest requests Pillow

pytest tests/test_integration.py -v \
  --backend-url https://medinsight-backend.onrender.com
```

Manual checks:
- [ ] `GET /health` returns `{"status":"ok","model_loaded":true,...}`
- [ ] `GET /model-info` returns class list and test metrics
- [ ] `POST /predict` with a chest X-ray PNG returns a prediction JSON
- [ ] Frontend loads at the static site URL
- [ ] Frontend can upload an image and display results
- [ ] Frontend shows the model dashboard with real metrics

---

## 5. Troubleshooting

### Backend fails to start on Render

**Check build logs** (Render dashboard → Service → Logs → Build):
- `ModuleNotFoundError: No module named 'backend'` → Start command must be
  `uvicorn backend.main:app ...` run from repo root (not from `backend/` directory)
- `tensorflow` install fails → May be a memory issue during pip install;
  retry or use a Starter plan ($7/month) which has more RAM

**Check deploy logs** (Render dashboard → Service → Logs → Deploy):
- `EnvironmentError: HF_MODEL_REPO not set` → Add the env var in Render dashboard
- `Model failed to load: 404` → HF repo name is wrong or model.keras wasn't uploaded
- Out of memory (OOM) → Your model is too large for the free tier (512 MB).
  Switch to DenseNet121 or EfficientNetB0 (both fit in ~200–250 MB inference)

### Frontend can't reach backend (CORS error)

- In browser console: `Access-Control-Allow-Origin` error
- Fix: Set `FRONTEND_URL` in backend env to your exact frontend URL (including `https://`)
- Trigger a backend redeploy after changing env vars

### Cold start is very slow (60–90 seconds)

Expected on Render free tier — the service sleeps after 15 min of inactivity.
On first request after sleep:
1. Python process restarts (~10s)
2. TensorFlow imports (~10s)
3. Model downloads from HF Hub (~30–60s for first download; cached after)

The frontend shows a "Backend warming up" banner while `model_loaded` is false.

**To reduce cold start time:** Use Hugging Face Hub's caching — the model is cached
after the first download. Subsequent cold starts skip the download step (~20s total).

### Render free tier memory limit

If you see `Killed` in logs, the process ran out of memory.

| Model | Approximate inference memory | Free tier (512 MB)? |
|---|---|---|
| EfficientNetB0 | ~180 MB | ✅ Fits |
| DenseNet121 | ~220 MB | ✅ Fits |
| ResNet50 | ~310 MB | ⚠ Borderline |
| VGG16 | ~550 MB | ❌ OOM |

TensorFlow imports alone use ~200 MB. Total = TF overhead + model weights.
Use DenseNet121 or EfficientNetB0 for the free tier.

### Verifying the model uploaded correctly to Hugging Face

```bash
python -c "
from huggingface_hub import hf_hub_download
import json
path = hf_hub_download('your-username/medinsight-chest-xray', 'model_config.json')
with open(path) as f:
    print(json.dumps(json.load(f), indent=2))
"
```

---

*Last updated: Phase 7 — Render Deployment*
