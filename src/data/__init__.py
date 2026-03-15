"""
Dataset loader for plant/disease images.

Loads PlantVillage-style layout (dataset/Class_Name/*.jpg), supports
train/val/test split, and returns tf.data.Dataset pipelines for training.
"""

from src.data.dataset import (
    load_dataset,
    get_train_val_split,
    get_train_val_test_split,
    get_class_names,
    build_class_to_idx,
    encode_labels,
)
from src.data.dataloader import load_plant_village_dataset, create_batch_iterator

__all__ = [
    "load_dataset",
    "get_train_val_split",
    "get_train_val_test_split",
    "get_class_names",
    "build_class_to_idx",
    "encode_labels",
    "load_plant_village_dataset",
    "create_batch_iterator",
]
