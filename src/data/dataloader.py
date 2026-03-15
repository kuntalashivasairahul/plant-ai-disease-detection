"""
Batch iterator and TensorFlow dataset creation for plant/disease images.

Provides load_plant_village_dataset() which returns tf.data.Dataset pipelines
(train/val/test) with resize to 224x224 and pixel normalization, ready for
training with Keras (e.g. MobileNetV2).
"""

import tensorflow as tf
from typing import Tuple, Optional

from src.data.dataset import (
    load_dataset,
    get_train_val_test_split,
    get_class_names,
    build_class_to_idx,
    encode_labels,
)


# Default image size for MobileNetV2
DEFAULT_IMAGE_SIZE = (224, 224)


def _decode_image(path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """Read image from path and return (image_tensor, label)."""
    img = tf.io.read_file(path)
    img = tf.io.decode_image(img, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    return img, label


def _resize_and_normalize(
    image: tf.Tensor, label: tf.Tensor, size: Tuple[int, int]
) -> Tuple[tf.Tensor, tf.Tensor]:
    """Resize image to size and normalize pixel values to [0, 1]."""
    image = tf.image.resize(image, size)
    image = image / 255.0
    return image, label


def _build_dataset(
    paths: list,
    labels: list,
    image_size: Tuple[int, int],
    batch_size: int,
    shuffle: bool = True,
    shuffle_buffer_size: int = 10000,
    seed: Optional[int] = None,
    is_training: bool = True,
) -> tf.data.Dataset:
    """
    Build a tf.data.Dataset from file paths and integer labels.

    Args:
        paths: List of image file paths.
        labels: List of integer class indices (same length as paths).
        image_size: (height, width) for resize.
        batch_size: Batch size.
        shuffle: Whether to shuffle (typically True for train, False for val/test).
        shuffle_buffer_size: Buffer size for shuffle (train only).
        seed: Random seed for shuffle and augmentation.
        is_training: If True, shuffle and prefetch for training.

    Returns:
        Batched tf.data.Dataset yielding (images, labels).
    """
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle and is_training:
        dataset = dataset.shuffle(buffer_size=shuffle_buffer_size, seed=seed)
    dataset = dataset.map(
        lambda path, label: _decode_image(path, label),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    dataset = dataset.map(
        lambda img, label: _resize_and_normalize(img, label, image_size),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


def load_plant_village_dataset(
    dataset_dir: str,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    batch_size: int = 32,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    shuffle_buffer_size: int = 10000,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, list, dict]:
    """
    Load PlantVillage-style data and return TensorFlow datasets ready for training.

    - Loads images from directory structure: dataset/Class_Name/*.jpg
    - Resizes images to image_size (default 224x224)
    - Normalizes pixel values to [0, 1]
    - Splits into train, validation, and test sets (stratified by class)
    - Uses tf.data pipeline with decode, resize, normalize, batch, prefetch

    Args:
        dataset_dir: Path to dataset root containing class subdirectories
            (e.g. Tomato___Leaf_Mold, Apple___Scab).
        image_size: (height, width) for resize; default (224, 224) for MobileNetV2.
        batch_size: Batch size for all three datasets.
        train_ratio: Fraction of data for training (e.g. 0.7).
        val_ratio: Fraction for validation (e.g. 0.15).
        test_ratio: Fraction for test (e.g. 0.15). Must sum to 1.0 with train and val.
        seed: Random seed for reproducible splits and shuffling.
        shuffle_buffer_size: Shuffle buffer size for training set.

    Returns:
        train_ds: tf.data.Dataset (batched, shuffled, prefetched).
        val_ds: tf.data.Dataset (batched, prefetched).
        test_ds: tf.data.Dataset (batched, prefetched).
        class_names: Ordered list of class name strings (index = label id).
        class_to_idx: Dict mapping class_name -> int (for encoding labels elsewhere).
    """
    pairs = load_dataset(dataset_dir)
    if not pairs:
        raise FileNotFoundError(
            f"No images found in {dataset_dir}. "
            "Expect subdirectories per class, e.g. dataset/Tomato___Leaf_Mold/*.jpg"
        )

    class_names = get_class_names(pairs=pairs)
    class_to_idx = build_class_to_idx(class_names)

    train_pairs, val_pairs, test_pairs = get_train_val_test_split(
        pairs,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        shuffle=True,
        seed=seed,
    )

    train_paths = [p[0] for p in train_pairs]
    train_labels = encode_labels([p[1] for p in train_pairs], class_to_idx)
    val_paths = [p[0] for p in val_pairs]
    val_labels = encode_labels([p[1] for p in val_pairs], class_to_idx)
    test_paths = [p[0] for p in test_pairs]
    test_labels = encode_labels([p[1] for p in test_pairs], class_to_idx)

    train_ds = _build_dataset(
        train_paths,
        train_labels,
        image_size,
        batch_size,
        shuffle=True,
        shuffle_buffer_size=shuffle_buffer_size,
        seed=seed,
        is_training=True,
    )
    val_ds = _build_dataset(
        val_paths,
        val_labels,
        image_size,
        batch_size,
        shuffle=False,
        is_training=False,
    )
    test_ds = _build_dataset(
        test_paths,
        test_labels,
        image_size,
        batch_size,
        shuffle=False,
        is_training=False,
    )

    return train_ds, val_ds, test_ds, class_names, class_to_idx


def create_batch_iterator(pairs: list, batch_size: int, preprocess_fn=None, shuffle: bool = True, seed: int = 42):
    """
    Yield batches of (images, labels) for training (legacy interface).

    Prefer load_plant_village_dataset() for TensorFlow/Keras training.
    This generator is for compatibility with code that expects a Python iterator.
    """
    # Re-use dataset logic: build paths and labels, then _build_dataset without batching and iterate
    from src.data.dataset import get_class_names, build_class_to_idx, encode_labels
    class_names = get_class_names(pairs=pairs)
    class_to_idx = build_class_to_idx(class_names)
    paths = [p[0] for p in pairs]
    labels = encode_labels([p[1] for p in pairs], class_to_idx)
    ds = _build_dataset(paths, labels, DEFAULT_IMAGE_SIZE, batch_size, shuffle=shuffle, seed=seed, is_training=shuffle)
    yield from ds
