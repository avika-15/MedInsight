"""
MedInsight FastAPI Backend

Endpoints:
  GET  /          → redirect to docs
  GET  /health    → health check (model loaded status)
  GET  /model-info → model metadata and test metrics
  POST /predict   → image upload and prediction
"""

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from dotenv import load_dotenv

from .model_loader import load_model_from_hub, is_model_loaded, get_model_config
from .predictor import predict, validate_image_bytes
from .schemas import (
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    ClassProbability,
    ErrorResponse,
)

# ── Logging ──────────────────────────────────────────────────────────────────
load_dotenv()
log_level = os.getenv("LOG_LEVEL", "info").upper()
logging.basicConfig(
    level=getattr(logging, log_level, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Application factory ───────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the ML model once at startup, release resources on shutdown."""
    logger.info("Starting MedInsight backend...")
    try:
        load_model_from_hub()
        logger.info("Model loaded. API ready.")
    except Exception as e:
        # Log but don't crash — health endpoint will report model_loaded=False
        logger.error(f"Model failed to load at startup: {e}")
    yield
    logger.info("Shutting down MedInsight backend.")


app = FastAPI(
    title="MedInsight API",
    description=(
        "Chest X-ray classification API — classifies images as "
        "COVID, Normal, or Viral Pneumonia.\n\n"
        "**Disclaimer**: Educational research prototype. "
        "NOT for clinical or diagnostic use."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ─────────────────────────────────────────────────────────────────────
frontend_url = os.getenv("FRONTEND_URL", "http://localhost:5173")

# Allow both explicit frontend URL and local dev
allowed_origins = [frontend_url]
if "localhost" not in frontend_url:
    allowed_origins.append("http://localhost:5173")
    allowed_origins.append("http://localhost:3000")

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root():
    """Redirect root to API docs."""
    return RedirectResponse(url="/docs")


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["Utility"],
)
async def health_check():
    """
    Returns service health status and whether the ML model is loaded.
    Used by Render for health checks.
    """
    model_loaded = is_model_loaded()
    architecture = "unknown"
    if model_loaded:
        try:
            architecture = get_model_config().get("model_architecture", "unknown")
        except Exception:
            pass

    return HealthResponse(
        status="ok",
        model_loaded=model_loaded,
        model_architecture=architecture,
    )


@app.get(
    "/model-info",
    response_model=ModelInfoResponse,
    summary="Model metadata and test metrics",
    tags=["Utility"],
)
async def model_info():
    """
    Returns model architecture details, class list, and performance metrics
    measured on the held-out test set during training.
    """
    if not is_model_loaded():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded yet. Try again in a few seconds.",
        )

    config = get_model_config()
    return ModelInfoResponse(
        model_architecture=config.get("model_architecture", "unknown"),
        num_classes=config.get("num_classes", 3),
        classes=config.get("classes", []),
        input_size=config.get("input_size", [224, 224]),
        hf_repo=os.getenv("HF_MODEL_REPO", ""),
        test_metrics=config.get("test_metrics", {}),
        status="ready",
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Classify a chest X-ray image",
    tags=["Prediction"],
    responses={
        400: {"model": ErrorResponse, "description": "Invalid image file"},
        503: {"model": ErrorResponse, "description": "Model not ready"},
    },
)
async def predict_image(
    file: UploadFile = File(
        ...,
        description="Chest X-ray image (PNG or JPEG, max 10 MB)"
    )
):
    """
    Upload a chest X-ray image and receive a classification prediction.

    - **file**: PNG or JPEG image file (max 10 MB)

    Returns:
    - `predicted_class`: top predicted label
    - `confidence`: probability for the top class [0–1]
    - `probabilities`: sorted list of all class probabilities
    """
    if not is_model_loaded():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded yet. Please try again in a few seconds.",
        )

    # Read file bytes
    try:
        file_bytes = await file.read()
    except Exception as e:
        logger.error(f"Failed to read uploaded file: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded file: {e}",
        )

    # Validate
    try:
        validate_image_bytes(
            file_bytes=file_bytes,
            filename=file.filename or "upload",
            content_type=file.content_type or "application/octet-stream",
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )

    # Predict
    try:
        predicted_class, confidence, prob_list = predict(file_bytes)
    except Exception as e:
        logger.error(f"Prediction failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction error: {e}",
        )

    config = get_model_config()
    return PredictionResponse(
        predicted_class=predicted_class,
        confidence=confidence,
        probabilities=[ClassProbability(**p) for p in prob_list],
        model_architecture=config.get("model_architecture", "unknown"),
    )
