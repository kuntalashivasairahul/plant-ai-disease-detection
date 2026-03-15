"""
Load dataset from dataset/ directory.

Supports folder-per-class layout (e.g. PlantVillage: dataset/Class_Name/*.jpg).
Returns list of (path, label); supports train/validation/test split.
"""

import os
import random
from typing import Tuple

# Common image extensions for PlantVillage
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def load_dataset(dataset_dir: str) -> list:
    """
    Load all (path, label) pairs from dataset_dir.

    Expects PlantVillage-style layout: dataset/Class_Name/image.jpg
    (e.g. Tomato___Leaf_Mold, Apple___Scab). Each subdirectory name is the class label.

    Args:
        dataset_dir: Path to dataset root (e.g. project/dataset).

    Returns:
        List of (file_path, label_string) tuples.
    """
    pairs = []
    dataset_dir = os.path.abspath(dataset_dir)
    if not os.path.isdir(dataset_dir):
        return pairs
    for class_name in sorted(os.listdir(dataset_dir)):
        class_path = os.path.join(dataset_dir, class_name)
        if not os.path.isdir(class_path):
            continue
        for fname in os.listdir(class_path):
            ext = os.path.splitext(fname)[1]
            if ext in IMAGE_EXTENSIONS:
                path = os.path.join(class_path, fname)
                pairs.append((path, class_name))
    return pairs


def get_class_names(dataset_dir: str = None, pairs: list = None) -> list:
    """
    Get ordered list of class names (label strings).

    Args:
        dataset_dir: If provided, read class names from subdirectory names.
        pairs: If provided (and dataset_dir is None), derive unique labels from (path, label) pairs.

    Returns:
        Sorted list of unique class name strings (order is stable for encoding).
    """
    if dataset_dir:
        names = []
        for name in sorted(os.listdir(dataset_dir)):
            path = os.path.join(dataset_dir, name)
            if os.path.isdir(path):
                names.append(name)
        return names
    if pairs:
        return sorted(set(label for _, label in pairs))
    return []


def build_class_to_idx(class_names: list) -> dict:
    """
    Build mapping from class name to integer index.

    Args:
        class_names: Ordered list of class names (e.g. from get_class_names).

    Returns:
        Dict mapping class_name -> int (0 to num_classes - 1).
    """
    return {name: i for i, name in enumerate(class_names)}


def encode_labels(labels: list, class_to_idx: dict) -> list:
    """
    Map string labels to integer indices for training.

    Args:
        labels: List of label strings.
        class_to_idx: Dict mapping class_name -> int.

    Returns:
        List of integers.
    """
    return [class_to_idx[l] for l in labels]


def get_train_val_split(
    pairs: list, val_ratio: float = 0.2, shuffle: bool = True, seed: int = 42
) -> Tuple[list, list]:
    """
    Split (path, label) pairs into train and validation sets.

    Args:
        pairs: List of (path, label).
        val_ratio: Fraction for validation (0.0 to 1.0).
        shuffle: Whether to shuffle before splitting.
        seed: Random seed for reproducibility.

    Returns:
        (train_pairs, val_pairs) each a list of (path, label).
    """
    return get_train_val_test_split(
        pairs, train_ratio=1.0 - val_ratio, val_ratio=val_ratio, test_ratio=0.0, shuffle=shuffle, seed=seed
    )[:2]


def get_train_val_test_split(
    pairs: list,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    shuffle: bool = True,
    seed: int = 42,
) -> Tuple[list, list, list]:
    """
    Split (path, label) pairs into train, validation, and test sets.
    Stratified by label so each set has similar class distribution.

    Args:
        pairs: List of (path, label).
        train_ratio: Fraction for training (e.g. 0.7).
        val_ratio: Fraction for validation (e.g. 0.15).
        test_ratio: Fraction for test (e.g. 0.15). Should satisfy train_ratio + val_ratio + test_ratio == 1.0.
        shuffle: Whether to shuffle before splitting.
        seed: Random seed for reproducibility.

    Returns:
        (train_pairs, val_pairs, test_pairs) each a list of (path, label).
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")
    rng = random.Random(seed)
    by_class = {}
    for path, label in pairs:
        by_class.setdefault(label, []).append((path, label))
    train_pairs, val_pairs, test_pairs = [], [], []
    for label, class_pairs in by_class.items():
        if shuffle:
            rng.shuffle(class_pairs)
        n = len(class_pairs)
        t1 = int(n * train_ratio)
        t2 = int(n * (train_ratio + val_ratio))
        train_pairs.extend(class_pairs[:t1])
        val_pairs.extend(class_pairs[t1:t2])
        test_pairs.extend(class_pairs[t2:])
    if shuffle:
        rng.shuffle(train_pairs)
        rng.shuffle(val_pairs)
        rng.shuffle(test_pairs)
    return train_pairs, val_pairs, test_pairs
