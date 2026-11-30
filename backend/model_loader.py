"""
Model loader — downloads model from Hugging Face Hub and loads it into memory.

The model is loaded once at application startup and reused for all requests.
This avoids the ~3-5 second reload penalty per request.
"""

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

# ── Global model state ──────────────────────────────────────────────────────
_model = None
_model_config = None
_model_loaded = False


def get_model():
    """Return the loaded Keras model. Raises RuntimeError if not loaded."""
    if _model is None:
        raise RuntimeError("Model not loaded. Call load_model_from_hub() first.")
    return _model


def get_model_config() -> dict:
    """Return model configuration dict."""
    if _model_config is None:
        raise RuntimeError("Model config not loaded.")
    return _model_config


def is_model_loaded() -> bool:
    return _model_loaded


def load_model_from_hub() -> None:
    """
    Download model weights and config from Hugging Face Hub,
    then load the Keras model into memory.

    Called once at FastAPI startup.
    Requires HF_MODEL_REPO env variable (e.g. 'username/medinsight-chest-xray').
    """
    global _model, _model_config, _model_loaded

    hf_repo = os.getenv("HF_MODEL_REPO", "").strip()
    if not hf_repo:
        raise EnvironmentError(
            "HF_MODEL_REPO environment variable is not set. "
            "Set it to your Hugging Face model repo (e.g. 'username/medinsight-chest-xray')."
        )

    logger.info(f"Loading model from Hugging Face Hub: {hf_repo}")

    # ── Download model files ──
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise ImportError("huggingface_hub not installed. Add it to requirements.txt.")

    # Download model weights (.keras file)
    logger.info("Downloading model weights...")
    model_path = hf_hub_download(
        repo_id=hf_repo,
        filename="model.keras",
        cache_dir="/tmp/medinsight_model_cache",
    )
    logger.info(f"Model weights downloaded to: {model_path}")

    # Download config
    logger.info("Downloading model config...")
    config_path = hf_hub_download(
        repo_id=hf_repo,
        filename="model_config.json",
        cache_dir="/tmp/medinsight_model_cache",
    )
    with open(config_path) as f:
        _model_config = json.load(f)
    logger.info(f"Model config loaded: {_model_config.get('model_architecture', 'unknown')}")

    # ── Load Keras model ──
    try:
        import tensorflow as tf
        logger.info("Loading Keras model...")
        _model = tf.keras.models.load_model(model_path)
        logger.info("Model loaded successfully.")
        logger.info(f"Input shape: {_model.input_shape}")
        logger.info(f"Output shape: {_model.output_shape}")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise

    _model_loaded = True
    logger.info(
        f"Model ready — architecture: {_model_config.get('model_architecture')}, "
        f"classes: {_model_config.get('classes')}"
    )
