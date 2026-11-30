"""
Download and verify the COVID-19 Radiography Database from Kaggle.

Usage (run in Google Colab or locally with kaggle credentials):
    python download_dataset.py --output-dir ./raw

Requirements:
    pip install kaggle
    Place kaggle.json in ~/.kaggle/ (chmod 600 on Linux/Mac)
    OR set KAGGLE_USERNAME and KAGGLE_KEY environment variables.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path


DATASET_SLUG = "tawsifurrahman/covid19-radiography-database"

# Classes we use (Lung_Opacity excluded to match original 3-class problem)
CLASSES_USED = ["COVID", "Normal", "Viral_Pneumonia"]

# Expected minimum image counts per class (from dataset version 5)
EXPECTED_MIN_COUNTS = {
    "COVID": 3600,
    "Normal": 10180,
    "Viral_Pneumonia": 1340,
}


def download_dataset(output_dir: Path) -> Path:
    """Download the dataset using the Kaggle API."""
    try:
        import kaggle  # noqa: F401
    except ImportError:
        print("ERROR: kaggle package not installed. Run: pip install kaggle")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / "covid19-radiography-database.zip"

    if zip_path.exists():
        print(f"Archive already exists at {zip_path}, skipping download.")
    else:
        print(f"Downloading {DATASET_SLUG} ...")
        os.system(
            f"kaggle datasets download -d {DATASET_SLUG} -p {output_dir} --unzip"
        )
        print("Download complete.")

    return output_dir


def find_class_dirs(root: Path) -> dict:
    """
    Locate subdirectories matching our class names.
    The dataset may be nested one level deep.
    """
    class_dirs = {}
    for cls in CLASSES_USED:
        # Try direct subdirectory
        candidate = root / cls / "images"
        if not candidate.exists():
            candidate = root / cls
        if not candidate.exists():
            # Search one level deeper
            for sub in root.iterdir():
                if sub.is_dir():
                    deep = sub / cls / "images"
                    if deep.exists():
                        candidate = deep
                        break
                    deep = sub / cls
                    if deep.exists():
                        candidate = deep
                        break
        if candidate.exists():
            class_dirs[cls] = candidate
        else:
            print(f"WARNING: Could not find directory for class '{cls}' under {root}")
    return class_dirs


def verify_dataset(class_dirs: dict) -> bool:
    """Count images per class and warn if counts are unexpectedly low."""
    print("\n--- Dataset Verification ---")
    all_ok = True
    for cls, path in class_dirs.items():
        images = list(path.glob("*.png")) + list(path.glob("*.jpg")) + list(path.glob("*.jpeg"))
        count = len(images)
        expected = EXPECTED_MIN_COUNTS.get(cls, 0)
        status = "OK" if count >= expected else "LOW"
        if status == "LOW":
            all_ok = False
        print(f"  {cls:20s}: {count:6d} images  [{status}]  (expected >= {expected})")
    return all_ok


def print_next_steps(raw_dir: Path):
    print("\n--- Next Steps ---")
    print(f"Dataset located at: {raw_dir}")
    print("Run the preprocessing script next:")
    print(f"  python dataset/preprocess.py --data-dir {raw_dir} --output-dir dataset/processed")


def main():
    parser = argparse.ArgumentParser(description="Download COVID-19 Radiography Database")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./raw"),
        help="Directory to download and extract the dataset into",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip download and only verify an existing dataset",
    )
    args = parser.parse_args()

    raw_dir = args.output_dir.resolve()

    if not args.verify_only:
        download_dataset(raw_dir)

    class_dirs = find_class_dirs(raw_dir)

    if not class_dirs:
        print(f"ERROR: No class directories found under {raw_dir}")
        print("Make sure the dataset was downloaded and extracted correctly.")
        sys.exit(1)

    ok = verify_dataset(class_dirs)
    if not ok:
        print("\nWARNING: Some classes have fewer images than expected.")
        print("This may be normal if you downloaded a different dataset version.")

    # Save discovered paths to a config file for the preprocessing script
    paths_config = {cls: str(path) for cls, path in class_dirs.items()}
    config_path = raw_dir.parent / "class_paths.json"
    with open(config_path, "w") as f:
        json.dump(paths_config, f, indent=2)
    print(f"\nClass paths saved to {config_path}")

    print_next_steps(raw_dir)


if __name__ == "__main__":
    main()
