"""
Model loader — downloads model from Hugging Face Hub and loads it into memory.

The model is loaded once at application startup (via FastAPI lifespan) and
reused for all subsequent requests. This avoids the per-request reload penalty.

STUB DEVELOPMENT MODE
─────────────────────
Set HF_MODEL_REPO=__stub__ in backend/.env to load the local stub model
(models/stub/model.keras) instead of downloading from Hugging Face.
Useful for local frontend/backend integration testing without a trained model.
Generate the stub with:  python scripts/create_stub_model.py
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
    """Return model configuration dict. Raises RuntimeError if not loaded."""
    if _model_config is None:
        raise RuntimeError("Model config not loaded.")
    return _model_config


def is_model_loaded() -> bool:
    return _model_loaded


def _load_stub() -> None:
    """Load local stub model for development. Requires running create_stub_model.py first."""
    global _model, _model_config, _model_loaded

    repo_root = Path(__file__).parent.parent
    stub_dir = repo_root / "models" / "stub"
    model_path = stub_dir / "model.keras"
    config_path = stub_dir / "model_config.json"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Stub model not found at {model_path}.\n"
            "Run: python scripts/create_stub_model.py"
        )

    logger.warning("=" * 60)
    logger.warning("STUB MODE — loading random-weight model for development.")
    logger.warning("Predictions are meaningless. Run real training in Colab.")
    logger.warning("=" * 60)

    import tensorflow as tf
    _model = tf.keras.models.load_model(str(model_path))

    with open(config_path) as f:
        _model_config = json.load(f)

    _model_loaded = True
    logger.info("Stub model loaded.")


def load_model_from_hub() -> None:
    """
    Download model weights and config from Hugging Face Hub,
    then load the Keras model into memory.

    Called once at FastAPI startup.
    Set HF_MODEL_REPO env variable to your HF repo (e.g. 'username/medinsight-chest-xray').
    Set HF_MODEL_REPO=__stub__ to use the local development stub instead.
    """
    global _model, _model_config, _model_loaded

    hf_repo = os.getenv("HF_MODEL_REPO", "").strip()

    # ── Stub mode ──
    if hf_repo == "__stub__":
        _load_stub()
        return

    if not hf_repo:
        raise EnvironmentError(
            "HF_MODEL_REPO environment variable is not set.\n"
            "Options:\n"
            "  1. Set HF_MODEL_REPO=your-username/medinsight-chest-xray (after Colab training)\n"
            "  2. Set HF_MODEL_REPO=__stub__ for local dev (run scripts/create_stub_model.py first)"
        )

    logger.info(f"Loading model from Hugging Face Hub: {hf_repo}")

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise ImportError("huggingface_hub not installed. It's in backend/requirements.txt.")

    # Cache in /tmp (Render's ephemeral filesystem — redownloads on cold start)
    cache_dir = "/tmp/medinsight_model_cache"

    # ── Download model weights ──
    logger.info("Downloading model.keras from Hugging Face Hub...")
    model_path = hf_hub_download(
        repo_id=hf_repo,
        filename="model.keras",
        cache_dir=cache_dir,
    )
    logger.info(f"Model weights at: {model_path}")

    # ── Download config ──
    logger.info("Downloading model_config.json...")
    config_path = hf_hub_download(
        repo_id=hf_repo,
        filename="model_config.json",
        cache_dir=cache_dir,
    )
    with open(config_path) as f:
        _model_config = json.load(f)
    logger.info(f"Architecture: {_model_config.get('model_architecture', 'unknown')}")

    # ── Load Keras model ──
    try:
        import tensorflow as tf
        logger.info("Loading Keras model into memory...")
        _model = tf.keras.models.load_model(model_path)
        logger.info(f"Model loaded. Input shape: {_model.input_shape}")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise

    _model_loaded = True
    logger.info(
        f"Model ready — architecture={_model_config.get('model_architecture')}, "
        f"classes={_model_config.get('classes')}"
    )
