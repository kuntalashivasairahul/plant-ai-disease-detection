"""
Single preprocessing pipeline: load → resize → normalize → tensor-ready array.

Produces arrays suitable for TensorFlow MobileNetV2 input (e.g. fixed size,
normalized). Used by the prediction module and the Streamlit UI.
"""

import numpy as np


# Default input size for MobileNetV2 (height, width)
DEFAULT_INPUT_SIZE = (224, 224)


def preprocess_for_model(image: np.ndarray, input_size=None) -> np.ndarray:
    """
    Run the full pipeline: resize to model input size and normalize.

    Args:
        image: BGR image array (H, W, C) from load_image or similar.
        input_size: (height, width) for the model; defaults to DEFAULT_INPUT_SIZE.

    Returns:
        numpy.ndarray: Float array of shape (1, H, W, 3) or (H, W, 3) ready for model inference.
    """
    pass  # TODO: resize to input_size, normalize, add batch dim if needed


def preprocess_from_path(path: str, input_size=None) -> np.ndarray:
    """
    Load image from path and preprocess for model.

    Args:
        path: Path to image file.
        input_size: (height, width); defaults to DEFAULT_INPUT_SIZE.

    Returns:
        numpy.ndarray: Tensor-ready array.
    """
    pass  # TODO: load_image(path) then preprocess_for_model(image, input_size)
