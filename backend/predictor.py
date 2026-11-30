"""
Image preprocessing and prediction logic.

Preprocessing must exactly match the training pipeline:
  1. Decode image bytes to RGB
  2. Resize to model input size
  3. Apply architecture-specific preprocessing (ImageNet normalization)
  4. Add batch dimension
  5. Run inference
  6. Return probabilities
"""

import io
import logging
from typing import List, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

from .model_loader import get_model, get_model_config

logger = logging.getLogger(__name__)


# ── Preprocessing functions keyed by architecture name ──────────────────────
# These replicate tf.keras.applications.*.preprocess_input
# but operate on a NumPy array without TF dependency at the module level.

def _vgg16_preprocess(img: np.ndarray) -> np.ndarray:
    """VGG16/VGG19 preprocessing: subtract ImageNet mean, BGR channel order."""
    img = img.astype(np.float32)
    # RGB → BGR
    img = img[..., ::-1]
    # Subtract ImageNet mean (BGR)
    img[..., 0] -= 103.939
    img[..., 1] -= 116.779
    img[..., 2] -= 123.68
    return img


def _resnet50_preprocess(img: np.ndarray) -> np.ndarray:
    """ResNet50: subtract ImageNet mean, BGR channel order."""
    return _vgg16_preprocess(img)  # Same as VGG


def _densenet121_preprocess(img: np.ndarray) -> np.ndarray:
    """DenseNet: scale to [0,1], subtract ImageNet mean, divide by std."""
    img = img.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    return img


def _efficientnetb0_preprocess(img: np.ndarray) -> np.ndarray:
    """EfficientNet: scale to [-1, 1]."""
    img = img.astype(np.float32)
    img /= 127.5
    img -= 1.0
    return img


PREPROCESS_FNS = {
    "vgg16":          _vgg16_preprocess,
    "resnet50":       _resnet50_preprocess,
    "densenet121":    _densenet121_preprocess,
    "efficientnetb0": _efficientnetb0_preprocess,
}


# ── Image validation constants ───────────────────────────────────────────────
ALLOWED_CONTENT_TYPES = {"image/png", "image/jpeg", "image/jpg"}
ALLOWED_EXTENSIONS    = {".png", ".jpg", ".jpeg"}
MAX_FILE_SIZE_BYTES   = 10 * 1024 * 1024  # 10 MB
MIN_IMAGE_DIM         = 32   # pixels


# ── Public API ───────────────────────────────────────────────────────────────

def validate_image_bytes(file_bytes: bytes, filename: str, content_type: str) -> None:
    """
    Validate uploaded image file.
    Raises ValueError with a user-facing message on any validation failure.
    """
    # File size
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise ValueError(
            f"File too large: {len(file_bytes) / 1024 / 1024:.1f} MB. "
            f"Maximum allowed: {MAX_FILE_SIZE_BYTES / 1024 / 1024:.0f} MB."
        )

    if len(file_bytes) == 0:
        raise ValueError("Uploaded file is empty.")

    # Extension
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension: '{ext}'. "
            f"Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    # Content type
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise ValueError(
            f"Unsupported content type: '{content_type}'. "
            f"Allowed: {', '.join(ALLOWED_CONTENT_TYPES)}"
        )

    # Actual image decodability
    try:
        img = Image.open(io.BytesIO(file_bytes))
        img.verify()
    except (UnidentifiedImageError, Exception) as e:
        raise ValueError(f"Cannot decode image file: {e}")

    # Minimum dimensions
    try:
        img = Image.open(io.BytesIO(file_bytes))
        w, h = img.size
        if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
            raise ValueError(
                f"Image too small: {w}×{h}px. "
                f"Minimum dimension: {MIN_IMAGE_DIM}px."
            )
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Cannot read image dimensions: {e}")


def preprocess_image(file_bytes: bytes) -> np.ndarray:
    """
    Decode, resize, and preprocess image bytes for model inference.

    Returns:
        np.ndarray of shape (1, H, W, 3) ready for model.predict()
    """
    config = get_model_config()
    architecture = config.get("model_architecture", "densenet121")
    input_size = tuple(config.get("input_size", [224, 224]))

    preprocess_fn = PREPROCESS_FNS.get(architecture)
    if preprocess_fn is None:
        raise ValueError(f"No preprocessing function for architecture: {architecture}")

    # Decode
    try:
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    except Exception as e:
        raise ValueError(f"Failed to open image: {e}")

    # Resize
    img = img.resize(input_size, Image.LANCZOS)

    # To numpy
    img_array = np.array(img, dtype=np.float32)  # (H, W, 3)

    # Architecture-specific preprocessing
    img_array = preprocess_fn(img_array)

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)  # (1, H, W, 3)

    return img_array


def predict(file_bytes: bytes) -> Tuple[str, float, List[dict]]:
    """
    Run inference on preprocessed image bytes.

    Returns:
        (predicted_class, confidence, probabilities_list)
        where probabilities_list is sorted descending by probability.
    """
    config = get_model_config()
    model  = get_model()
    classes = config.get("classes", ["COVID", "Normal", "Viral_Pneumonia"])

    # Preprocess
    img_array = preprocess_image(file_bytes)

    # Inference
    logger.debug(f"Running inference on input shape: {img_array.shape}")
    raw_probs = model.predict(img_array, verbose=0)[0]  # shape: (num_classes,)

    # Build probability list
    prob_list = [
        {"class_name": cls, "probability": float(prob)}
        for cls, prob in zip(classes, raw_probs)
    ]
    prob_list.sort(key=lambda x: x["probability"], reverse=True)

    predicted_class = prob_list[0]["class_name"]
    confidence      = prob_list[0]["probability"]

    prob_summary = [(p["class_name"], f"{p['probability']:.3f}") for p in prob_list]
    logger.info(
        f"Prediction: {predicted_class} ({confidence:.4f}) | All: {prob_summary}"
    )

    return predicted_class, confidence, prob_list
