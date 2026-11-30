"""
Preprocessing pipeline for the COVID-19 Radiography Database.

Steps performed:
  1. Scan all images per class.
  2. Detect and skip corrupted images (cannot be opened/decoded).
  3. Detect and skip duplicate images (SHA-256 hash deduplication).
  4. Stratified train / val / test split (70 / 15 / 15).
  5. Copy split files into output directory structure:
       output_dir/
         train/COVID/   train/Normal/   train/Viral_Pneumonia/
         val/COVID/     val/Normal/     val/Viral_Pneumonia/
         test/COVID/    test/Normal/    test/Viral_Pneumonia/
  6. Write split_stats.json with per-class, per-split counts.

Usage:
    python dataset/preprocess.py \
        --data-dir dataset/raw \
        --output-dir dataset/processed \
        --val-frac 0.15 \
        --test-frac 0.15 \
        --seed 42

Colab usage:
    !python dataset/preprocess.py --data-dir /content/raw --output-dir /content/processed
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from collections import defaultdict

# Graceful import — PIL is required
try:
    from PIL import Image, UnidentifiedImageError
except ImportError:
    print("ERROR: Pillow not installed. Run: pip install Pillow")
    sys.exit(1)

try:
    from sklearn.model_selection import train_test_split
except ImportError:
    print("ERROR: scikit-learn not installed. Run: pip install scikit-learn")
    sys.exit(1)

CLASSES = ["COVID", "Normal", "Viral_Pneumonia"]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid_image(path: Path) -> bool:
    """Return True if the file can be opened and decoded as an image."""
    try:
        with Image.open(path) as img:
            img.verify()          # checks file integrity
        # verify() closes the file; reopen to actually decode
        with Image.open(path) as img:
            img.load()
        return True
    except (UnidentifiedImageError, OSError, Exception):
        return False


def find_images(class_dir: Path) -> list:
    """Return all unique image file paths under class_dir (recursive)."""
    seen = set()
    images = []
    for ext in IMAGE_EXTENSIONS:
        for p in class_dir.rglob(f"*{ext}"):
            # Resolve to canonical path to avoid case-insensitive duplicates on Windows
            resolved = p.resolve()
            if resolved not in seen:
                seen.add(resolved)
                images.append(p)
    return sorted(images, key=lambda p: str(p))


def find_class_dir(data_dir: Path, cls: str) -> Path:
    """
    Locate the images directory for a class.
    Dataset structure can be:
      data_dir/COVID/images/  OR  data_dir/COVID/
    """
    candidate = data_dir / cls / "images"
    if candidate.exists():
        return candidate
    candidate = data_dir / cls
    if candidate.exists():
        return candidate
    # Try one level deeper (dataset may be inside a named subfolder)
    for sub in data_dir.iterdir():
        if sub.is_dir():
            deep = sub / cls / "images"
            if deep.exists():
                return deep
            deep = sub / cls
            if deep.exists():
                return deep
    raise FileNotFoundError(
        f"Cannot find image directory for class '{cls}' under {data_dir}.\n"
        f"Expected: {data_dir}/{cls}/images  or  {data_dir}/{cls}"
    )


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def collect_clean_paths(data_dir: Path, verbose: bool = True) -> dict:
    """
    For each class, collect valid, deduplicated image paths.
    Deduplication is performed within each class only — not cross-class.
    Returns {class_name: [Path, ...]}
    """
    class_paths = {}
    total_corrupted = 0
    total_duplicates = 0

    for cls in CLASSES:
        try:
            cls_dir = find_class_dir(data_dir, cls)
        except FileNotFoundError as e:
            print(f"ERROR: {e}")
            sys.exit(1)

        all_images = find_images(cls_dir)
        if verbose:
            print(f"\n[{cls}] Found {len(all_images)} image files in {cls_dir}")

        valid = []
        corrupted = []
        duplicates = []
        seen_hashes: set = set()   # Per-class hash set — no cross-class dedup

        for path in all_images:
            if not is_valid_image(path):
                corrupted.append(path)
                continue
            h = sha256(path)
            if h in seen_hashes:
                duplicates.append(path)
                continue
            seen_hashes.add(h)
            valid.append(path)

        if verbose:
            print(f"  Valid:      {len(valid)}")
            print(f"  Corrupted:  {len(corrupted)}")
            print(f"  Duplicates: {len(duplicates)}")

        total_corrupted += len(corrupted)
        total_duplicates += len(duplicates)
        class_paths[cls] = valid

    if verbose:
        print(f"\nTotal corrupted skipped:  {total_corrupted}")
        print(f"Total duplicates skipped: {total_duplicates}")

    return class_paths


def split_class_paths(
    class_paths: dict,
    val_frac: float,
    test_frac: float,
    seed: int,
) -> dict:
    """
    Stratified split per class.
    Returns {split: {class: [Path, ...]}}
    """
    splits = {"train": {}, "val": {}, "test": {}}
    temp_frac = val_frac + test_frac  # fraction withheld from train

    for cls, paths in class_paths.items():
        str_paths = [str(p) for p in paths]

        train_paths, temp_paths = train_test_split(
            str_paths,
            test_size=temp_frac,
            random_state=seed,
            shuffle=True,
        )
        # Split temp into val and test
        # val_frac relative to temp
        relative_val = val_frac / temp_frac
        val_paths, test_paths = train_test_split(
            temp_paths,
            test_size=1.0 - relative_val,
            random_state=seed,
            shuffle=True,
        )
        splits["train"][cls] = train_paths
        splits["val"][cls] = val_paths
        splits["test"][cls] = test_paths

    return splits


def copy_splits(splits: dict, output_dir: Path, verbose: bool = True):
    """Copy image files into output_dir/<split>/<class>/ structure."""
    output_dir.mkdir(parents=True, exist_ok=True)

    for split_name, class_dict in splits.items():
        for cls, paths in class_dict.items():
            dest_dir = output_dir / split_name / cls
            dest_dir.mkdir(parents=True, exist_ok=True)
            for src_str in paths:
                src = Path(src_str)
                dest = dest_dir / src.name
                # Avoid overwriting if names collide across source directories
                if dest.exists():
                    stem = src.stem
                    suffix = src.suffix
                    counter = 1
                    while dest.exists():
                        dest = dest_dir / f"{stem}_{counter}{suffix}"
                        counter += 1
                shutil.copy2(src, dest)
            if verbose:
                print(f"  Copied {len(paths):6d} images → {dest_dir.relative_to(output_dir.parent)}")


def write_stats(splits: dict, output_dir: Path):
    stats = {}
    total = 0
    for split_name, class_dict in splits.items():
        stats[split_name] = {}
        for cls, paths in class_dict.items():
            stats[split_name][cls] = len(paths)
            total += len(paths)

    # Class totals
    class_totals = defaultdict(int)
    for split_name, class_dict in splits.items():
        for cls, paths in class_dict.items():
            class_totals[cls] += len(paths)

    stats["_totals"] = {
        "per_class": dict(class_totals),
        "overall": total,
    }

    out_path = output_dir / "split_stats.json"
    with open(out_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\nSplit statistics saved to {out_path}")
    return stats


def print_summary(stats: dict):
    print("\n--- Split Summary ---")
    header = f"{'Class':<20} {'Train':>8} {'Val':>8} {'Test':>8} {'Total':>8}"
    print(header)
    print("-" * len(header))

    totals = stats.get("_totals", {}).get("per_class", {})
    for cls in CLASSES:
        tr = stats.get("train", {}).get(cls, 0)
        va = stats.get("val", {}).get(cls, 0)
        te = stats.get("test", {}).get(cls, 0)
        tot = totals.get(cls, tr + va + te)
        print(f"{cls:<20} {tr:>8} {va:>8} {te:>8} {tot:>8}")

    overall = stats.get("_totals", {}).get("overall", 0)
    print("-" * len(header))
    print(f"{'TOTAL':<20} {sum(stats['train'].values()):>8} "
          f"{sum(stats['val'].values()):>8} "
          f"{sum(stats['test'].values()):>8} "
          f"{overall:>8}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Preprocess COVID-19 Radiography Database: clean, deduplicate, split."
    )
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Root directory of the raw dataset (contains COVID/, Normal/, etc.)")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Output directory for processed train/val/test splits")
    parser.add_argument("--val-frac", type=float, default=0.15,
                        help="Fraction of data for validation set (default: 0.15)")
    parser.add_argument("--test-frac", type=float, default=0.15,
                        help="Fraction of data for test set (default: 0.15)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--verify-only", action="store_true",
                        help="Only scan and verify images, do not copy files")
    args = parser.parse_args()

    print("=" * 60)
    print("MedInsight — Dataset Preprocessing Pipeline")
    print("=" * 60)
    print(f"Data directory : {args.data_dir.resolve()}")
    print(f"Output directory: {args.output_dir.resolve()}")
    print(f"Val fraction   : {args.val_frac}")
    print(f"Test fraction  : {args.test_frac}")
    print(f"Seed           : {args.seed}")
    print()

    # Step 1: Collect valid, deduplicated paths
    print("Step 1: Scanning images (corruption + deduplication check)...")
    class_paths = collect_clean_paths(args.data_dir, verbose=True)

    if args.verify_only:
        print("\nVerify-only mode — stopping before split.")
        return

    # Step 2: Split
    print("\nStep 2: Splitting into train / val / test ...")
    splits = split_class_paths(class_paths, args.val_frac, args.test_frac, args.seed)

    # Step 3: Copy files
    print(f"\nStep 3: Copying files to {args.output_dir} ...")
    copy_splits(splits, args.output_dir, verbose=True)

    # Step 4: Write stats
    stats = write_stats(splits, args.output_dir)
    print_summary(stats)

    print("\n✓ Preprocessing complete.")
    print(f"  Processed dataset at: {args.output_dir.resolve()}")
    print("\nNext step: open training/01_dataset_preprocessing.ipynb in Google Colab.")


if __name__ == "__main__":
    main()
