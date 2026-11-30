# MedInsight — development shortcuts
# Usage: make <target>
# On Windows, install make via: winget install GnuWin32.Make
# Or use: python -m invoke (pip install invoke) as an alternative.

.PHONY: help install install-backend install-frontend test test-all \
        backend frontend stub lint clean

PYTHON  = python
VENV    = venv
PIP     = $(VENV)/Scripts/pip    # Windows
# PIP   = $(VENV)/bin/pip        # Mac/Linux

# ── Default ────────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "MedInsight — available targets:"
	@echo ""
	@echo "  make install          Install backend + frontend dependencies"
	@echo "  make install-backend  Install Python dependencies only"
	@echo "  make install-frontend Install Node dependencies only"
	@echo "  make stub             Generate local stub model for dev"
	@echo "  make backend          Start FastAPI backend (reload mode)"
	@echo "  make frontend         Start React dev server"
	@echo "  make test             Run unit tests (no live backend needed)"
	@echo "  make test-all         Run all tests including integration"
	@echo "  make lint             Check Python syntax"
	@echo "  make clean            Remove __pycache__, .pytest_cache, dist"
	@echo ""

# ── Install ────────────────────────────────────────────────────────────────
install: install-backend install-frontend

install-backend:
	$(PYTHON) -m pip install -r backend/requirements.txt

install-frontend:
	cd frontend && npm install

# ── Development ────────────────────────────────────────────────────────────
stub:
	$(PYTHON) scripts/create_stub_model.py

backend:
	uvicorn backend.main:app --reload --port 8000

frontend:
	cd frontend && npm run dev

# ── Tests ──────────────────────────────────────────────────────────────────
test:
	$(PYTHON) -m pytest tests/ -k "not integration" -v

test-all:
	@echo "Provide --backend-url if running integration tests"
	$(PYTHON) -m pytest tests/ -v

# ── Code quality ───────────────────────────────────────────────────────────
lint:
	$(PYTHON) -m py_compile backend/main.py backend/model_loader.py \
	    backend/predictor.py backend/schemas.py \
	    dataset/preprocess.py dataset/download_dataset.py \
	    scripts/create_stub_model.py
	@echo "All files compiled without syntax errors."

# ── Cleanup ────────────────────────────────────────────────────────────────
clean:
	find . -type d -name "__pycache__" -not -path "./.git/*" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	cd frontend && rm -rf dist 2>/dev/null || true
	@echo "Cleaned."
