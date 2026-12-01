"""
Creates a minimal stub Keras model for local development and testing.

The stub is a tiny custom CNN (not DenseNet121) with the same input/output
shape as the real model. It has random weights and predictions are meaningless.
It is very small (~2 MB) so it works even with limited disk space.

Usage:
    python scripts/create_stub_model.py

Output:
    models/stub/model.keras
    models/stub/model_config.json
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

STUB_DIR = Path(__file__).parent.parent / "models" / "stub"
STUB_DIR.mkdir(parents=True, exist_ok=True)

try:
    import tensorflow as tf
    import numpy as np
except ImportError:
    print("ERROR: TensorFlow not installed. Run: pip install tensorflow-cpu")
    sys.exit(1)

CLASSES    = ["COVID", "Normal", "Viral_Pneumonia"]
IMG_SHAPE  = (224, 224, 3)

print("Building tiny stub model (no pretrained weights, ~2 MB)...")

# Tiny CNN — fast to build, tiny on disk
inputs = tf.keras.Input(shape=IMG_SHAPE)
x = tf.keras.layers.Rescaling(1.0 / 255)(inputs)
x = tf.keras.layers.Conv2D(8, 3, activation="relu", padding="same")(x)
x = tf.keras.layers.MaxPooling2D(8)(x)          # 224→28
x = tf.keras.layers.Conv2D(16, 3, activation="relu", padding="same")(x)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dense(32, activation="relu")(x)
outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax", name="predictions")(x)
model = tf.keras.Model(inputs, outputs, name="medinsight_stub")

model_path = STUB_DIR / "model.keras"
model.save(str(model_path))
size_mb = model_path.stat().st_size / 1024 / 1024
print(f"Stub model saved: {model_path}  ({size_mb:.1f} MB)")

config = {
    "model_architecture": "densenet121",   # tells predictor which preprocessing to use
    "num_classes": len(CLASSES),
    "classes": CLASSES,
    "class_to_idx": {cls: i for i, cls in enumerate(CLASSES)},
    "idx_to_class": {str(i): cls for i, cls in enumerate(CLASSES)},
    "input_size": [224, 224],
    "input_shape": list(IMG_SHAPE),
    "preprocessing": "densenet121",
    "test_metrics": {
        "accuracy": 0.0, "macro_f1": 0.0,
        "macro_precision": 0.0, "macro_recall": 0.0, "roc_auc": 0.0,
        "_note": "STUB MODEL — random weights. Predictions are meaningless."
    },
    "dataset": "STUB — no training data",
    "training_note": "STUB MODEL for local dev only. NOT for real use.",
}
config_path = STUB_DIR / "model_config.json"
with open(config_path, "w") as f:
    json.dump(config, f, indent=2)
print(f"Config saved:      {config_path}")

# Sanity check
dummy = np.random.rand(1, *IMG_SHAPE).astype(np.float32)
probs = model.predict(dummy, verbose=0)[0]
print(f"Sanity check — probabilities sum: {probs.sum():.6f}  (should be ~1.0)")
print("\n✓ Stub model ready.")
print("\nMake sure backend/.env contains:  HF_MODEL_REPO=__stub__")
