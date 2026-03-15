"""
Model training utilities for CNN and text classifier.

Train TensorFlow MobileNetV2 on plant/disease images and sklearn text
classifier on labeled treatment text; config holds hyperparameters and paths.
"""

from src.training.config import get_config
from src.training.train_cnn import train_cnn
from src.training.train_text import train_text_classifier

__all__ = ["get_config", "train_cnn", "train_text_classifier"]
