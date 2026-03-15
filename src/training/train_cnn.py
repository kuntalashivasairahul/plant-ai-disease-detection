"""
Build and train TensorFlow MobileNetV2 for plant/disease classification.

Uses transfer learning: load ImageNet-pretrained MobileNetV2, add a
classification head, train on dataset from the data loader, and save
the model to models/. Logs epochs, loss, and accuracy.
"""


def train_cnn(dataset_dir=None, save_path=None, epochs=None, batch_size=32, image_size=(224, 224)):
    """
    Train the CNN and save to models/.

    Args:
        dataset_dir: Path to dataset (default from config).
        save_path: Where to save the model (default from config).
        epochs: Number of epochs (default from config).
        batch_size: Batch size for training.
        image_size: (height, width) for model input.
    """
    pass  # TODO: load dataset via src.data, build MobileNetV2 + Dense head, model.compile/fit, model.save(save_path)


def build_model(num_classes: int, input_shape=(224, 224, 3)):
    """
    Build MobileNetV2 with a classification head.

    Args:
        num_classes: Number of plant/disease classes.
        input_shape: (H, W, C) for input images.

    Returns:
        Compiled tf.keras.Model (not yet trained).
    """
    pass  # TODO: tf.keras.applications.MobileNetV2(include_top=False); GlobalAveragePooling2D; Dense(num_classes); compile
