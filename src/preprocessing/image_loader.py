"""
Load image from path or bytes and return a NumPy array.

Handles common formats (JPEG, PNG, etc.) and is used by the preprocessing
pipeline and data loader. Uses OpenCV for decoding.
"""

import numpy as np


def load_image(path_or_bytes):
    """
    Load an image from a file path or raw bytes.

    Args:
        path_or_bytes: Either a path string to an image file, or bytes (e.g. from upload).

    Returns:
        numpy.ndarray: Image as BGR array (H, W, C). Raises on failure.
    """
    pass  # TODO: use cv2.imread or cv2.imdecode


def load_image_from_path(path: str) -> np.ndarray:
    """
    Load image from filesystem path.

    Args:
        path: Path to image file.

    Returns:
        numpy.ndarray: Image as BGR array (H, W, C).
    """
    pass  # TODO: use cv2.imread(path)


def load_image_from_bytes(data: bytes) -> np.ndarray:
    """
    Load image from raw bytes (e.g. uploaded file).

    Args:
        data: Raw image bytes.

    Returns:
        numpy.ndarray: Image as BGR array (H, W, C).
    """
    pass  # TODO: use np.frombuffer + cv2.imdecode
