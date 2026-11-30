"""
Creates a minimal stub Keras model for local development and testing.

The stub has the same input/output shape as the real model but random weights.
It lets you run the full backend stack without a trained model from Hugging Face.

Usage:
    python scripts/create_stub_model.py

Output:
    models/stub/model.keras
    models/stub/model_config.json
"""

import json
import os
import sys
from pathlib import Path

# Add repo root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

STUB_DIR = Path(__file__).parent.parent / "models" / "stub"
STUB_DIR.mkdir(parents=True, exist_ok=True)

try:
    import tensorflow as tf
    import numpy as np
except ImportError:
    print("ERROR: TensorFlow not installed. Run: pip install tensorflow-cpu")
    sys.exit(1)

CLASSES = ["COVID", "Normal", "Viral_Pneumonia"]
IMG_SIZE = (224, 224)
IMG_SHAPE = (224, 224, 3)

print("Building stub DenseNet121 model...")

base = tf.keras.applications.DenseNet121(
    weights=None,          # No pretrained weights — this is just a stub
    include_top=False,
    input_shape=IMG_SHAPE,
)
x = base.output
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.Dense(256, activation="relu")(x)
x = tf.keras.layers.Dropout(0.4)(x)
x = tf.keras.layers.Dense(128, activation="relu")(x)
x = tf.keras.layers.Dropout(0.2)(x)
output = tf.keras.layers.Dense(len(CLASSES), activation="softmax", name="predictions")(x)

model = tf.keras.Model(inputs=base.input, outputs=output)

# Save
model_path = STUB_DIR / "model.keras"
model.save(str(model_path))
print(f"Stub model saved to: {model_path}")
print(f"File size: {model_path.stat().st_size / 1024 / 1024:.1f} MB")

# Write config
config = {
    "model_architecture": "densenet121",
    "num_classes": len(CLASSES),
    "classes": CLASSES,
    "class_to_idx": {cls: i for i, cls in enumerate(CLASSES)},
    "idx_to_class": {str(i): cls for i, cls in enumerate(CLASSES)},
    "input_size": list(IMG_SIZE),
    "input_shape": list(IMG_SHAPE),
    "preprocessing": "densenet121",
    "test_metrics": {
        "accuracy": 0.0,
        "macro_f1": 0.0,
        "macro_precision": 0.0,
        "macro_recall": 0.0,
        "roc_auc": 0.0,
        "_note": "STUB MODEL — random weights, not trained. Predictions are meaningless."
    },
    "dataset": "STUB — no real training data",
    "training_note": "STUB MODEL for local development only. NOT for any real use.",
}

config_path = STUB_DIR / "model_config.json"
with open(config_path, "w") as f:
    json.dump(config, f, indent=2)
print(f"Config saved to: {config_path}")

# Quick sanity check
print("\nRunning inference sanity check...")
dummy_input = np.random.rand(1, *IMG_SHAPE).astype(np.float32)
probs = model.predict(dummy_input, verbose=0)[0]
print(f"Output probabilities (should sum to ~1.0): {probs}")
print(f"Sum: {probs.sum():.6f}")

print("\n✓ Stub model ready.")
print("\nTo use it locally, set in backend/.env:")
print("  HF_MODEL_REPO=__stub__")
print("\nAnd uncomment the stub loading path in backend/model_loader.py")
print("(see STUB DEVELOPMENT MODE comment in that file)")
