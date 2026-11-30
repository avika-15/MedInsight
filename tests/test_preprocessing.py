"""
Tests for the dataset preprocessing pipeline.
Run with: pytest tests/test_preprocessing.py -v
"""

import hashlib
import io
import tempfile
from pathlib import Path

import pytest


def make_test_png(width=100, height=100, color=(128, 128, 128)) -> bytes:
    from PIL import Image
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_test_dataset(root: Path, n_per_class: int = 10):
    """Create a minimal fake dataset with the expected structure and unique images."""
    classes = ["COVID", "Normal", "Viral_Pneumonia"]
    for class_idx, cls in enumerate(classes):
        cls_dir = root / cls / "images"
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            # Ensure each image has unique content by embedding class_idx and i
            # Use different sizes so SHA-256 hashes are always unique
            unique_color = ((class_idx * 85 + i * 3) % 255,
                            (class_idx * 60 + i * 7) % 255,
                            (class_idx * 40 + i * 11) % 255)
            img_bytes = make_test_png(
                width=50 + i,   # varying width guarantees unique file content
                height=50 + class_idx,
                color=unique_color
            )
            (cls_dir / f"{cls.upper()}_{i:04d}.png").write_bytes(img_bytes)


class TestDatasetHelpers:
    def test_sha256_deterministic(self, tmp_path):
        from dataset.preprocess import sha256
        f = tmp_path / "file.bin"
        f.write_bytes(b"hello world")
        h1 = sha256(f)
        h2 = sha256(f)
        assert h1 == h2

    def test_sha256_different_files(self, tmp_path):
        from dataset.preprocess import sha256
        f1 = tmp_path / "a.bin"
        f2 = tmp_path / "b.bin"
        f1.write_bytes(b"content_a")
        f2.write_bytes(b"content_b")
        assert sha256(f1) != sha256(f2)

    def test_is_valid_image_png(self, tmp_path):
        from dataset.preprocess import is_valid_image
        f = tmp_path / "valid.png"
        f.write_bytes(make_test_png())
        assert is_valid_image(f) is True

    def test_is_valid_image_corrupt(self, tmp_path):
        from dataset.preprocess import is_valid_image
        f = tmp_path / "corrupt.png"
        f.write_bytes(b"this is not an image")
        assert is_valid_image(f) is False

    def test_find_images_finds_all_png(self, tmp_path):
        from dataset.preprocess import find_images
        for i in range(3):
            (tmp_path / f"img_{i}.png").write_bytes(make_test_png())
        (tmp_path / "not_an_image.txt").write_text("hello")
        images = find_images(tmp_path)
        assert len(images) == 3

    def test_find_class_dir_images_subdir(self, tmp_path):
        from dataset.preprocess import find_class_dir
        cls_dir = tmp_path / "COVID" / "images"
        cls_dir.mkdir(parents=True)
        result = find_class_dir(tmp_path, "COVID")
        assert result == cls_dir

    def test_find_class_dir_direct(self, tmp_path):
        from dataset.preprocess import find_class_dir
        cls_dir = tmp_path / "Normal"
        cls_dir.mkdir()
        result = find_class_dir(tmp_path, "Normal")
        assert result == cls_dir

    def test_find_class_dir_not_found_raises(self, tmp_path):
        from dataset.preprocess import find_class_dir
        with pytest.raises(FileNotFoundError):
            find_class_dir(tmp_path, "NonExistentClass")


class TestCollectCleanPaths:
    def test_collects_all_valid_images(self, tmp_path):
        from dataset.preprocess import collect_clean_paths
        make_test_dataset(tmp_path, n_per_class=5)
        result = collect_clean_paths(tmp_path, verbose=False)
        assert set(result.keys()) == {"COVID", "Normal", "Viral_Pneumonia"}
        for cls, paths in result.items():
            assert len(paths) == 5

    def test_skips_duplicates(self, tmp_path):
        from dataset.preprocess import collect_clean_paths
        make_test_dataset(tmp_path, n_per_class=5)
        # Add a duplicate file
        covid_dir = tmp_path / "COVID" / "images"
        original = list(covid_dir.glob("*.png"))[0]
        dup = covid_dir / "DUPLICATE_OF_FIRST.png"
        dup.write_bytes(original.read_bytes())

        result = collect_clean_paths(tmp_path, verbose=False)
        # Duplicate should be excluded
        assert len(result["COVID"]) == 5  # Still 5, not 6

    def test_skips_corrupted_images(self, tmp_path):
        from dataset.preprocess import collect_clean_paths
        make_test_dataset(tmp_path, n_per_class=5)
        # Add a corrupted file
        covid_dir = tmp_path / "COVID" / "images"
        (covid_dir / "CORRUPT.png").write_bytes(b"not an image")

        result = collect_clean_paths(tmp_path, verbose=False)
        assert len(result["COVID"]) == 5  # Corrupted file excluded


class TestSplitClassPaths:
    def test_split_fractions(self, tmp_path):
        from dataset.preprocess import collect_clean_paths, split_class_paths
        make_test_dataset(tmp_path, n_per_class=100)
        class_paths = collect_clean_paths(tmp_path, verbose=False)
        splits = split_class_paths(class_paths, val_frac=0.15, test_frac=0.15, seed=42)

        for cls in ["COVID", "Normal", "Viral_Pneumonia"]:
            tr = len(splits["train"][cls])
            va = len(splits["val"][cls])
            te = len(splits["test"][cls])
            total = tr + va + te
            assert total == 100
            # Train should be ~70, val ~15, test ~15
            assert 65 <= tr <= 75
            assert 10 <= va <= 20
            assert 10 <= te <= 20

    def test_no_overlap_between_splits(self, tmp_path):
        from dataset.preprocess import collect_clean_paths, split_class_paths
        make_test_dataset(tmp_path, n_per_class=50)
        class_paths = collect_clean_paths(tmp_path, verbose=False)
        splits = split_class_paths(class_paths, val_frac=0.15, test_frac=0.15, seed=42)

        for cls in ["COVID", "Normal", "Viral_Pneumonia"]:
            train_set = set(splits["train"][cls])
            val_set   = set(splits["val"][cls])
            test_set  = set(splits["test"][cls])
            assert train_set.isdisjoint(val_set), f"{cls}: train/val overlap"
            assert train_set.isdisjoint(test_set), f"{cls}: train/test overlap"
            assert val_set.isdisjoint(test_set), f"{cls}: val/test overlap"

    def test_reproducibility(self, tmp_path):
        from dataset.preprocess import collect_clean_paths, split_class_paths
        make_test_dataset(tmp_path, n_per_class=30)
        class_paths = collect_clean_paths(tmp_path, verbose=False)
        s1 = split_class_paths(class_paths, val_frac=0.15, test_frac=0.15, seed=42)
        s2 = split_class_paths(class_paths, val_frac=0.15, test_frac=0.15, seed=42)
        for split_name in ["train", "val", "test"]:
            for cls in ["COVID", "Normal", "Viral_Pneumonia"]:
                assert s1[split_name][cls] == s2[split_name][cls]
