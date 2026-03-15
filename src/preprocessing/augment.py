"""
OpenCV-based image augmentations for training and validation.

Provides resize, normalize, crop, and optional flip/rotate transforms
used when preparing batches for the CNN. Keeps model input and
augmentation logic in one place.
"""

import numpy as np


def augment_image(image: np.ndarray, resize_shape=None, normalize=True, flip_h=False, rotate_deg=0):
    """
    Apply optional augmentations to an image.

    Args:
        image: BGR image array (H, W, C).
        resize_shape: Optional (height, width) to resize to.
        normalize: If True, scale pixels to [0, 1] or model-specific range.
        flip_h: If True, flip horizontally.
        rotate_deg: Rotation angle in degrees (0 = no rotation).

    Returns:
        numpy.ndarray: Augmented image of same type/dtype as appropriate.
    """
    pass  # TODO: cv2.resize, normalize, cv2.flip, cv2.getRotationMatrix2D + warpAffine


def resize(image: np.ndarray, target_size: tuple) -> np.ndarray:
    """
    Resize image to target (height, width).

    Args:
        image: BGR image array.
        target_size: (height, width).

    Returns:
        numpy.ndarray: Resized image.
    """
    pass  # TODO: cv2.resize(image, (width, height))


def normalize(image: np.ndarray) -> np.ndarray:
    """
    Normalize pixel values (e.g. to [0, 1] or MobileNetV2 scale).

    Args:
        image: Image array.

    Returns:
        numpy.ndarray: Normalized float array.
    """
    pass  # TODO: scale to [0,1] or ImageNet mean/std for MobileNetV2
