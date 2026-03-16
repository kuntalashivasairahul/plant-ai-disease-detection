"""Grad-CAM utilities for visualizing model attention on leaf images."""

from __future__ import annotations

import cv2
import numpy as np
import tensorflow as tf


def _is_conv_like(layer) -> bool:
    """Return True for convolution-style feature extractor layers."""
    conv_types = (
        tf.keras.layers.Conv1D,
        tf.keras.layers.Conv2D,
        tf.keras.layers.Conv3D,
        tf.keras.layers.DepthwiseConv2D,
        tf.keras.layers.SeparableConv1D,
        tf.keras.layers.SeparableConv2D,
        tf.keras.layers.Conv2DTranspose,
        tf.keras.layers.Conv3DTranspose,
    )
    if isinstance(layer, conv_types):
        return True
    name = layer.name.lower()
    return "conv" in name and "bn" not in name and "batch" not in name


def find_last_conv_layer(model):
    """
    Automatically find the last convolutional layer in the model.

    This scans nested sub-models as well, which is important for transfer-learning
    models where MobileNetV2 is wrapped as a backbone layer.
    """

    def _search(layers):
        for layer in reversed(layers):
            if _is_conv_like(layer):
                return layer.name
            if isinstance(layer, tf.keras.Model):
                nested = _search(layer.layers)
                if nested is not None:
                    return nested
        return None

    layer_name = _search(model.layers)
    if layer_name is None:
        raise ValueError("No convolution layer found in model.")
    return layer_name


def _resolve_target_layer(model, last_conv_layer_name: str):
    """Resolve target layer with fallback to automatic convolution-layer detection."""
    layer_names = [l.name for l in model.layers]
    if last_conv_layer_name not in layer_names:
        last_conv_layer_name = find_last_conv_layer(model)

    try:
        return model.get_layer(last_conv_layer_name)
    except Exception:
        # If the layer is nested inside a backbone model, locate it recursively.
        stack = list(model.layers)
        while stack:
            layer = stack.pop()
            if layer.name == last_conv_layer_name:
                return layer
            if isinstance(layer, tf.keras.Model):
                stack.extend(layer.layers)
        raise ValueError(f"Could not resolve Grad-CAM layer '{last_conv_layer_name}'")


def make_gradcam_heatmap(img_array, model, last_conv_layer_name="Conv_1"):
    """
    Generate a Grad-CAM heatmap for the model's top predicted class.

    Args:
        img_array: Image tensor of shape (H, W, 3) or (1, H, W, 3), normalized for model input.
        model: Loaded tf.keras model.
        last_conv_layer_name: Preferred target layer name; falls back to last 4D layer if missing.

    Returns:
        2D numpy array heatmap normalized to [0, 1].
    """
    images = np.asarray(img_array, dtype=np.float32)
    if images.ndim == 3:
        images = np.expand_dims(images, axis=0)
    if images.ndim != 4:
        raise ValueError("img_array must have shape (H, W, C) or (N, H, W, C)")

    target_layer = _resolve_target_layer(model, last_conv_layer_name)
    grad_model = tf.keras.models.Model(
        model.inputs,
        [target_layer.output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model([images], training=False)
        if isinstance(predictions, (list, tuple)):
            predictions = predictions[0]
        if isinstance(conv_outputs, (list, tuple)):
            conv_outputs = conv_outputs[0]
        pred_index = tf.argmax(predictions[0])
        pred_channel = predictions[:, pred_index]

    grads = tape.gradient(pred_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + tf.keras.backend.epsilon())
    return heatmap.numpy()


def overlay_heatmap(heatmap, image):
    """
    Overlay a Grad-CAM heatmap on an RGB image.

    Args:
        heatmap: 2D heatmap array normalized to [0, 1].
        image: Original RGB image array (H, W, 3), uint8 or float.

    Returns:
        RGB uint8 image with heatmap overlay.
    """
    base = np.asarray(image)
    if base.ndim != 3 or base.shape[2] != 3:
        raise ValueError("image must be an RGB array with shape (H, W, 3)")

    if base.dtype != np.uint8:
        if np.max(base) <= 1.0:
            base = (base * 255.0).clip(0, 255).astype(np.uint8)
        else:
            base = base.clip(0, 255).astype(np.uint8)

    h, w = base.shape[:2]
    hm = np.asarray(heatmap, dtype=np.float32)
    hm = np.nan_to_num(hm, nan=0.0, posinf=0.0, neginf=0.0)
    hm = cv2.resize(hm, (w, h))
    hm = np.uint8(np.clip(hm, 0.0, 1.0) * 255)

    color_map_bgr = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
    base_bgr = cv2.cvtColor(base, cv2.COLOR_RGB2BGR)
    blended_bgr = cv2.addWeighted(base_bgr, 0.6, color_map_bgr, 0.4, 0)
    return cv2.cvtColor(blended_bgr, cv2.COLOR_BGR2RGB)
