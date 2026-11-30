"""
Integration smoke test — runs against a live backend.

Usage:
    # Against local backend:
    pytest tests/test_integration.py -v --backend-url http://localhost:8000

    # Against deployed Render backend:
    pytest tests/test_integration.py -v --backend-url https://medinsight-backend.onrender.com

Requires a running backend with a loaded model.
Skipped automatically if --backend-url is not provided.
"""

import io
import pytest
import requests

# ── Pytest option ─────────────────────────────────────────────────────────────

def pytest_addoption(parser):
    parser.addoption(
        "--backend-url",
        default=None,
        help="Base URL of the running MedInsight backend (e.g. http://localhost:8000)",
    )


@pytest.fixture(scope="session")
def backend_url(request):
    url = request.config.getoption("--backend-url")
    if url is None:
        pytest.skip("--backend-url not provided; skipping integration tests")
    return url.rstrip("/")


def make_test_image_bytes(width=224, height=224):
    from PIL import Image
    img = Image.new("RGB", (width, height), color=(128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestHealthEndpoint:
    def test_health_returns_200(self, backend_url):
        r = requests.get(f"{backend_url}/health", timeout=10)
        assert r.status_code == 200

    def test_health_response_shape(self, backend_url):
        r = requests.get(f"{backend_url}/health", timeout=10)
        data = r.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "model_architecture" in data
        assert "version" in data
        assert data["status"] == "ok"

    def test_health_model_loaded(self, backend_url):
        r = requests.get(f"{backend_url}/health", timeout=10)
        data = r.json()
        if not data["model_loaded"]:
            pytest.skip("Model not yet loaded — wait for startup to complete")


class TestModelInfoEndpoint:
    def test_model_info_returns_200(self, backend_url):
        r = requests.get(f"{backend_url}/model-info", timeout=10)
        # 503 is acceptable if model is still loading
        assert r.status_code in (200, 503)

    def test_model_info_shape_when_loaded(self, backend_url):
        r = requests.get(f"{backend_url}/model-info", timeout=10)
        if r.status_code == 503:
            pytest.skip("Model not loaded")
        data = r.json()
        assert "model_architecture" in data
        assert "classes" in data
        assert "num_classes" in data
        assert data["num_classes"] == 3
        assert set(data["classes"]) == {"COVID", "Normal", "Viral_Pneumonia"}


class TestPredictEndpoint:
    def test_predict_valid_image(self, backend_url):
        # Check model is loaded first
        health = requests.get(f"{backend_url}/health", timeout=10).json()
        if not health.get("model_loaded"):
            pytest.skip("Model not loaded")

        img_bytes = make_test_image_bytes()
        r = requests.post(
            f"{backend_url}/predict",
            files={"file": ("test.png", img_bytes, "image/png")},
            timeout=30,
        )
        assert r.status_code == 200

    def test_predict_response_shape(self, backend_url):
        health = requests.get(f"{backend_url}/health", timeout=10).json()
        if not health.get("model_loaded"):
            pytest.skip("Model not loaded")

        img_bytes = make_test_image_bytes()
        r = requests.post(
            f"{backend_url}/predict",
            files={"file": ("test.png", img_bytes, "image/png")},
            timeout=30,
        )
        data = r.json()
        assert "predicted_class" in data
        assert "confidence" in data
        assert "probabilities" in data
        assert "disclaimer" in data
        assert data["predicted_class"] in {"COVID", "Normal", "Viral_Pneumonia"}
        assert 0.0 <= data["confidence"] <= 1.0
        assert len(data["probabilities"]) == 3

        # Probabilities must be sorted descending
        probs = [p["probability"] for p in data["probabilities"]]
        assert probs == sorted(probs, reverse=True)

        # Probabilities must sum to ~1.0
        total = sum(probs)
        assert abs(total - 1.0) < 0.01, f"Probabilities sum to {total}"

    def test_predict_invalid_file_type(self, backend_url):
        r = requests.post(
            f"{backend_url}/predict",
            files={"file": ("test.txt", b"not an image", "text/plain")},
            timeout=10,
        )
        assert r.status_code in (400, 422, 503)

    def test_predict_empty_file(self, backend_url):
        r = requests.post(
            f"{backend_url}/predict",
            files={"file": ("empty.png", b"", "image/png")},
            timeout=10,
        )
        assert r.status_code in (400, 422, 503)

    def test_predict_no_file_returns_422(self, backend_url):
        r = requests.post(f"{backend_url}/predict", timeout=10)
        assert r.status_code == 422
