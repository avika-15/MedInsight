"""
Backend unit and integration tests.

Run with:
    pytest tests/test_backend.py -v

Requirements:
    pip install pytest httpx Pillow
    Backend env vars must be set (or .env present in backend/).
"""

import io
import json
import os

import pytest

# ── Synthetic test image ─────────────────────────────────────────────────────

def make_test_image_bytes(width=224, height=224, mode="RGB", fmt="PNG") -> bytes:
    """Create a minimal synthetic PNG/JPEG in memory."""
    from PIL import Image
    img = Image.new(mode, (width, height), color=(128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


# ── Predictor unit tests (no model needed) ───────────────────────────────────

class TestImageValidation:
    def test_valid_png(self):
        from backend.predictor import validate_image_bytes
        validate_image_bytes(
            file_bytes=make_test_image_bytes(),
            filename="test.png",
            content_type="image/png",
        )

    def test_valid_jpeg(self):
        from backend.predictor import validate_image_bytes
        validate_image_bytes(
            file_bytes=make_test_image_bytes(fmt="JPEG"),
            filename="test.jpg",
            content_type="image/jpeg",
        )

    def test_empty_file_raises(self):
        from backend.predictor import validate_image_bytes
        with pytest.raises(ValueError, match="empty"):
            validate_image_bytes(
                file_bytes=b"",
                filename="empty.png",
                content_type="image/png",
            )

    def test_wrong_extension_raises(self):
        from backend.predictor import validate_image_bytes
        with pytest.raises(ValueError, match="extension"):
            validate_image_bytes(
                file_bytes=make_test_image_bytes(),
                filename="test.bmp",
                content_type="image/bmp",
            )

    def test_too_large_raises(self):
        from backend.predictor import validate_image_bytes, MAX_FILE_SIZE_BYTES
        large_bytes = b"x" * (MAX_FILE_SIZE_BYTES + 1)
        with pytest.raises(ValueError, match="too large"):
            validate_image_bytes(
                file_bytes=large_bytes,
                filename="big.png",
                content_type="image/png",
            )

    def test_too_small_image_raises(self):
        from backend.predictor import validate_image_bytes
        tiny = make_test_image_bytes(width=10, height=10)
        with pytest.raises(ValueError, match="too small"):
            validate_image_bytes(
                file_bytes=tiny,
                filename="tiny.png",
                content_type="image/png",
            )

    def test_not_a_valid_image_raises(self):
        from backend.predictor import validate_image_bytes
        with pytest.raises(ValueError):
            validate_image_bytes(
                file_bytes=b"this is not an image",
                filename="fake.png",
                content_type="image/png",
            )


class TestPreprocessing:
    """Test the preprocessing functions without loading a model."""

    def test_densenet121_preprocess_shape(self):
        from backend.predictor import _densenet121_preprocess
        import numpy as np
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8).astype(np.float32)
        result = _densenet121_preprocess(img)
        assert result.shape == (224, 224, 3)

    def test_vgg16_preprocess_channel_order(self):
        """VGG preprocessing should convert RGB→BGR and subtract mean."""
        from backend.predictor import _vgg16_preprocess
        import numpy as np
        img = np.array([[[100, 150, 200]]], dtype=np.float32)
        result = _vgg16_preprocess(img)
        # Channel 0 in result should be from original channel 2 (200) - 103.939
        expected_ch0 = 200.0 - 103.939
        assert abs(result[0, 0, 0] - expected_ch0) < 0.01

    def test_efficientnet_preprocess_range(self):
        """EfficientNet preprocessing should output values in [-1, 1]."""
        from backend.predictor import _efficientnetb0_preprocess
        import numpy as np
        img = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8).astype(np.float32)
        result = _efficientnetb0_preprocess(img)
        assert result.min() >= -1.0 - 1e-5
        assert result.max() <= 1.0 + 1e-5


# ── FastAPI endpoint tests (using TestClient) ─────────────────────────────────
# These require the model to NOT be loaded (or a mock).
# Skip if no backend can be initialized (e.g., missing env var).

@pytest.mark.integration
class TestEndpoints:
    """
    Integration tests that spin up the FastAPI app.
    Set HF_MODEL_REPO=skip to skip model loading and test endpoints only.
    """

    @pytest.fixture
    def client(self, monkeypatch):
        # Prevent real model loading during tests
        monkeypatch.setenv("HF_MODEL_REPO", "")
        import importlib
        import backend.model_loader as ml
        # Simulate model NOT loaded
        ml._model_loaded = False
        ml._model = None
        ml._model_config = None

        from fastapi.testclient import TestClient
        # Import app after monkeypatching
        from backend.main import app
        return TestClient(app, raise_server_exceptions=False)

    def test_health_returns_ok(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "model_loaded" in data

    def test_health_model_not_loaded(self, client):
        response = client.get("/health")
        data = response.json()
        # Model loading was skipped
        assert data["model_loaded"] is False

    def test_predict_returns_503_when_model_not_loaded(self, client):
        img_bytes = make_test_image_bytes()
        response = client.post(
            "/predict",
            files={"file": ("test.png", img_bytes, "image/png")},
        )
        assert response.status_code == 503

    def test_predict_invalid_file_type_returns_400(self, client):
        response = client.post(
            "/predict",
            files={"file": ("test.txt", b"not an image", "text/plain")},
        )
        # Either 400 (validation) or 503 (model not loaded)
        assert response.status_code in (400, 503)

    def test_root_redirects_to_docs(self, client):
        response = client.get("/", follow_redirects=False)
        assert response.status_code in (200, 307)

    def test_model_info_returns_503_when_not_loaded(self, client):
        response = client.get("/model-info")
        assert response.status_code == 503


# ── Schema tests ─────────────────────────────────────────────────────────────

class TestSchemas:
    def test_prediction_response_serialization(self):
        from backend.schemas import PredictionResponse, ClassProbability
        resp = PredictionResponse(
            predicted_class="COVID",
            confidence=0.95,
            probabilities=[
                ClassProbability(class_name="COVID",          probability=0.95),
                ClassProbability(class_name="Normal",         probability=0.03),
                ClassProbability(class_name="Viral_Pneumonia", probability=0.02),
            ],
            model_architecture="densenet121",
        )
        d = resp.model_dump()
        assert d["predicted_class"] == "COVID"
        assert len(d["probabilities"]) == 3
        assert "disclaimer" in d

    def test_health_response(self):
        from backend.schemas import HealthResponse
        h = HealthResponse(
            status="ok",
            model_loaded=True,
            model_architecture="densenet121",
        )
        assert h.status == "ok"
        assert h.version == "1.0.0"
