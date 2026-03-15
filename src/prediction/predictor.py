"""
Accept preprocessed image array and run model inference.

Returns top-k plant/disease class IDs and confidence scores for display
in the UI or downstream use (e.g. feeding disease name into treatment search).
"""

import numpy as np
from typing import List, Tuple, Union

# Type for one prediction: (class_id, class_name, confidence)
PredictionTuple = Tuple[int, str, float]


def predict_top_k(
    model,
    image_batch: np.ndarray,
    class_names: List[str],
    k: int = 5,
) -> List[List[PredictionTuple]]:
    """
    Run inference and return top-k predictions per sample.

    - Runs model.predict(image_batch)
    - For each prediction vector, takes top k class indices (argsort)
    - Maps indices to class_names and returns (class_id, class_name, confidence)
    - Confidence is a float probability in [0, 1].

    Args:
        model: Loaded TensorFlow/Keras model (from model_loader).
        image_batch: Preprocessed batch of shape (N, H, W, 3).
        class_names: List of class labels; index i corresponds to output logit i.
        k: Number of top classes to return per sample.

    Returns:
        List of length N. Each element is a list of up to k tuples
        (class_id, class_name, confidence), sorted by confidence descending.
    """
    probs = model.predict(image_batch, verbose=0)
    if hasattr(probs, "numpy"):
        probs = probs.numpy()
    probs = np.asarray(probs)
    n_samples = probs.shape[0]
    num_classes = probs.shape[1]
    k = min(k, num_classes)

    results = []
    for i in range(n_samples):
        row = probs[i]
        top_indices = np.argsort(row)[::-1][:k]
        sample_preds = []
        for idx in top_indices:
            class_id = int(idx)
            class_name = class_names[class_id] if class_id < len(class_names) else str(class_id)
            confidence = float(row[idx])
            sample_preds.append((class_id, class_name, confidence))
        results.append(sample_preds)
    return results


def predict_single(
    model,
    image: np.ndarray,
    class_names: List[str],
    k: int = 5,
) -> List[PredictionTuple]:
    """
    Run inference for a single image. Adds batch dimension if needed.

    Args:
        model: Loaded model.
        image: Single preprocessed image (H, W, 3) or already batched (1, H, W, 3).
        class_names: Class label list.
        k: Top-k results to return.

    Returns:
        List of (class_id, class_name, confidence) for this image, length up to k.
    """
    img = np.asarray(image)
    if img.ndim == 3:
        img = np.expand_dims(img, axis=0)
    batch_results = predict_top_k(model, img, class_names, k=k)
    return batch_results[0]
