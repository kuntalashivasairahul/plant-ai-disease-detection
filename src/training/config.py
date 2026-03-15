"""
Central configuration for hyperparameters and paths.

Image size, batch size, epochs, learning rate, model save paths, and
text model path. Used by train_cnn and train_text for reproducibility.
"""

import os

# Paths (relative to project root)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

# CNN (MobileNetV2) defaults
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-4
CNN_MODEL_NAME = "plant_disease_cnn"
CNN_SAVE_PATH = os.path.join(MODELS_DIR, CNN_MODEL_NAME)

# Text classifier
TEXT_MODEL_NAME = "text_classifier.pkl"
TEXT_MODEL_PATH = os.path.join(MODELS_DIR, TEXT_MODEL_NAME)


def get_config():
    """
    Return a dict or namespace with all config values for training scripts.

    Returns:
        Object or dict with DATASET_DIR, MODELS_DIR, IMAGE_SIZE, BATCH_SIZE,
        EPOCHS, LEARNING_RATE, CNN_SAVE_PATH, TEXT_MODEL_PATH, etc.
    """
    return {
        "dataset_dir": DATASET_DIR,
        "models_dir": MODELS_DIR,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "cnn_save_path": CNN_SAVE_PATH,
        "text_model_path": TEXT_MODEL_PATH,
    }
