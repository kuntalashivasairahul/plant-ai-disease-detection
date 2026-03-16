"""
OpenCV-based image preprocessing pipeline.

Reusable functions: read image, resize, Gaussian blur, BGR→RGB, normalize.
Optional feature extraction: Canny edges, HSV conversion, histogram equalization.
"""

import cv2
import numpy as np
from typing import Tuple, Union

# Default size for model input (height, width)
DEFAULT_SIZE = (224, 224)


# -----------------------------------------------------------------------------
# Core pipeline steps (reusable)
# -----------------------------------------------------------------------------


def read_image(source: Union[str, bytes]) -> np.ndarray:
    """
    Read image from file path or raw bytes. Returns BGR array.

    Args:
        source: File path (str) or image bytes (e.g. from upload).

    Returns:
        numpy.ndarray: Image as BGR, shape (H, W, 3). Raises on failure.
    """
    if isinstance(source, str):
        img = cv2.imread(source)
    else:
        arr = np.frombuffer(source, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to read image from source")
    return img


def resize_image(image: np.ndarray, size: Tuple[int, int] = DEFAULT_SIZE) -> np.ndarray:
    """
    Resize image to (height, width).

    Args:
        image: BGR or RGB image (H, W, C).
        size: (height, width); default (224, 224).

    Returns:
        numpy.ndarray: Resized image, same dtype.
    """
    return cv2.resize(image, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)


def gaussian_blur(
    image: np.ndarray,
    kernel_size: Tuple[int, int] = (5, 5),
    sigma_x: float = 0,
    sigma_y: float = 0,
) -> np.ndarray:
    """
    Apply Gaussian blur to reduce noise. Kernel size must be odd.

    Args:
        image: BGR or RGB image (H, W, C).
        kernel_size: (width, height) of kernel; default (5, 5).
        sigma_x: Gaussian sigma on X; 0 = auto from kernel.
        sigma_y: Gaussian sigma on Y; 0 = auto from kernel.

    Returns:
        numpy.ndarray: Blurred image, same shape and dtype.
    """
    kx, ky = kernel_size
    if kx % 2 == 0:
        kx += 1
    if ky % 2 == 0:
        ky += 1
    return cv2.GaussianBlur(image, (kx, ky), sigmaX=sigma_x, sigmaY=sigma_y)


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """
    Convert color space from BGR (OpenCV default) to RGB.

    Args:
        image: BGR image (H, W, 3).

    Returns:
        numpy.ndarray: RGB image (H, W, 3), same dtype.
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def normalize_pixels(image: np.ndarray, max_val: float = 255.0) -> np.ndarray:
    """
    Normalize pixel values to [0, 1]. Converts to float if needed.

    Args:
        image: Image array (any dtype, typically uint8).
        max_val: Current max value for scaling; default 255.0.

    Returns:
        numpy.ndarray: Float array in [0, 1], same shape.
    """
    out = image.astype(np.float32) / max_val
    return np.clip(out, 0.0, 1.0)


# -----------------------------------------------------------------------------
# Full pipeline: read → resize → blur → BGR→RGB → normalize
# -----------------------------------------------------------------------------


def preprocess_pipeline(
    source: Union[str, bytes],
    size: Tuple[int, int] = DEFAULT_SIZE,
    blur_kernel: Tuple[int, int] = (5, 5),
    blur_sigma_x: float = 0,
    blur_sigma_y: float = 0,
) -> np.ndarray:
    """
    Run the full preprocessing pipeline:
    read → resize → Gaussian blur → BGR to RGB → normalize [0, 1].

    Args:
        source: File path or image bytes.
        size: (height, width) for resize; default (224, 224).
        blur_kernel: Gaussian kernel (w, h); default (5, 5).
        blur_sigma_x: Sigma X for Gaussian; 0 = auto.
        blur_sigma_y: Sigma Y for Gaussian; 0 = auto.

    Returns:
        numpy.ndarray: Float RGB image, shape (H, W, 3), values in [0, 1].
    """
    img = read_image(source)
    img = resize_image(img, size)
    img = gaussian_blur(img, kernel_size=blur_kernel, sigma_x=blur_sigma_x, sigma_y=blur_sigma_y)
    img = bgr_to_rgb(img)
    img = normalize_pixels(img)
    return img


# -----------------------------------------------------------------------------
# Optional feature extraction
# -----------------------------------------------------------------------------


def canny_edge_detection(
    image: np.ndarray,
    low_threshold: float = 50,
    high_threshold: float = 150,
) -> np.ndarray:
    """
    Canny edge detection. Expects single-channel or BGR; converts to grayscale if needed.

    Args:
        image: BGR image (H, W, 3) or grayscale (H, W).
        low_threshold: Lower hysteresis threshold.
        high_threshold: Upper hysteresis threshold.

    Returns:
        numpy.ndarray: Edge map, uint8, shape (H, W).
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    return cv2.Canny(gray, low_threshold, high_threshold)


def hsv_conversion(image: np.ndarray) -> np.ndarray:
    """
    Convert BGR image to enhanced HSV view for display.

    Args:
        image: BGR image (H, W, 3), uint8.

    Returns:
        numpy.ndarray: RGB image converted from HSV after saturation equalization.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = cv2.equalizeHist(hsv[:, :, 1])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def histogram_equalization(image: np.ndarray, use_color: bool = False) -> np.ndarray:
    """
    Histogram equalization to improve contrast.

    Args:
        image: BGR image (H, W, 3) or grayscale (H, W).
        use_color: If True, equalize in LAB space (L channel only then merge)
                   to avoid color shift. If False, convert to grayscale and equalize.

    Returns:
        numpy.ndarray: Equalized image, same shape as input (or grayscale (H, W) if not use_color).
    """
    if image.ndim == 2:
        return cv2.equalizeHist(image)

    if use_color:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.equalizeHist(l)
        lab = cv2.merge([l, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.equalizeHist(gray)
