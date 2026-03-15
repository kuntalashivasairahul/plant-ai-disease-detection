"""
Load and run scikit-learn text classifier (e.g. TF-IDF + classifier pipeline).

Predicts category or label from preprocessed text; exposes predict() and
optional predict_proba() for use by the UI or pipeline.
"""


def load_text_classifier(model_path: str):
    """
    Load a saved sklearn pipeline (e.g. joblib/pickle) from models/.

    Args:
        model_path: Path to .pkl or .joblib file.

    Returns:
        Loaded pipeline with .predict() and optionally .predict_proba().
    """
    pass  # TODO: joblib.load or pickle.load; return pipeline


def predict_label(pipeline, text: str) -> str:
    """
    Predict a single label for the given (preprocessed) text.

    Args:
        pipeline: Loaded sklearn pipeline.
        text: Preprocessed string (or raw; pipeline may include vectorizer).

    Returns:
        Predicted class label as string.
    """
    pass  # TODO: pipeline.predict([text])[0]


def predict_proba(pipeline, text: str):
    """
    Return class probabilities if the pipeline supports it.

    Args:
        pipeline: Loaded pipeline.
        text: Input text.

    Returns:
        Array of probabilities or list of (class, prob) tuples.
    """
    pass  # TODO: pipeline.predict_proba([text]) if available
