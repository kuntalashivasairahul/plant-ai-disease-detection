"""
Plant disease classification model using TensorFlow and MobileNetV2.

Builds a model with ImageNet-pretrained MobileNetV2 base (frozen),
GlobalAveragePooling2D, Dense(128, ReLU), and softmax output.
Provides load_model(num_classes), train_model, evaluate_model, save_model.
Loading a saved .h5 or SavedModel is done via load_saved_model(path).
"""

import os
import json
import tensorflow as tf
from tensorflow import keras
from typing import Tuple, Optional, List

# Input shape for MobileNetV2 (height, width, channels)
INPUT_SHAPE = (224, 224, 3)
# Default path for saving the trained model
DEFAULT_MODEL_PATH = "models/plant_disease_model.h5"
# Class names file stored next to the model (same base path, .json)
CLASS_NAMES_SUFFIX = "_class_names.json"


def load_model(num_classes: int) -> keras.Model:
    """
    Build the plant disease classification model.

    - MobileNetV2 base with ImageNet pretrained weights, input (224, 224, 3)
    - Base layers are frozen
    - GlobalAveragePooling2D
    - Dense(128, ReLU)
    - Dense(num_classes, softmax)

    Args:
        num_classes: Number of plant disease classes (output units).

    Returns:
        Compiled tf.keras.Model (not trained).
    """
    base = keras.applications.MobileNetV2(
        input_shape=INPUT_SHAPE,
        include_top=False,
        weights="imagenet",
        pooling=None,
    )
    base.trainable = False

    inputs = keras.Input(shape=INPUT_SHAPE)
    x = base(inputs, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dense(128, activation="relu")(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_model(
    model: keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    epochs: int = 10,
    callbacks: Optional[List[keras.callbacks.Callback]] = None,
    **fit_kwargs,
) -> keras.callbacks.History:
    """
    Train the model on train_ds with validation on val_ds.

    Args:
        model: Model returned by load_model(num_classes).
        train_ds: Batched tf.data.Dataset yielding (images, labels).
        val_ds: Batched tf.data.Dataset for validation.
        epochs: Number of training epochs.
        callbacks: Optional list of Keras callbacks (e.g. EarlyStopping, ModelCheckpoint).
        **fit_kwargs: Passed to model.fit (e.g. steps_per_epoch, validation_steps).

    Returns:
        History object from model.fit().
    """
    if callbacks is None:
        callbacks = []
    return model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        **fit_kwargs,
    )


def evaluate_model(
    model: keras.Model,
    test_ds: tf.data.Dataset,
) -> List[float]:
    """
    Evaluate the model on the test dataset.

    Args:
        model: Trained model.
        test_ds: Batched tf.data.Dataset yielding (images, labels).

    Returns:
        List of metric values (e.g. [loss, accuracy]).
    """
    return model.evaluate(test_ds)


def save_model(
    model: keras.Model,
    path: str = DEFAULT_MODEL_PATH,
    class_names: Optional[List[str]] = None,
) -> None:
    """
    Save the model to disk. Optionally save class names alongside for inference.

    Model is saved as .h5 (e.g. models/plant_disease_model.h5).
    If class_names is provided, saves a JSON file next to it with the same base
    name plus _class_names.json (e.g. models/plant_disease_model_class_names.json).

    Args:
        model: Trained model to save.
        path: File path for the model (.h5 or directory for SavedModel).
        class_names: Optional list of class name strings (index-aligned with output).
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    model.save(path)
    if class_names is not None:
        base, _ = os.path.splitext(path)
        names_path = base + CLASS_NAMES_SUFFIX
        with open(names_path, "w", encoding="utf-8") as f:
            json.dump(class_names, f, indent=2)


def load_saved_model(model_path: str) -> keras.Model:
    """
    Load a saved plant/disease classification model from disk.

    Args:
        model_path: Path to .h5 file or SavedModel directory (e.g. models/plant_disease_model.h5).

    Returns:
        Loaded tf.keras.Model.
    """
    return keras.models.load_model(model_path)


def get_class_names(model_path: str) -> List[str]:
    """
    Return the ordered list of class names for the model.

    Looks for a JSON file next to the model with the same base name and
    suffix _class_names.json (e.g. plant_disease_model_class_names.json).

    Args:
        model_path: Path to the model file (e.g. models/plant_disease_model.h5).

    Returns:
        List of class name strings, or empty list if file not found.
    """
    base, _ = os.path.splitext(model_path)
    names_path = base + CLASS_NAMES_SUFFIX
    if not os.path.isfile(names_path):
        return []
    with open(names_path, "r", encoding="utf-8") as f:
        return json.load(f)
