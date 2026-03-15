"""
Train scikit-learn text classifier (e.g. TF-IDF + classifier) on labeled text.

Load labeled examples, train pipeline, optionally evaluate (accuracy/F1),
and save to models/ for use by text_processing.classifier.
"""


def train_text_classifier(labeled_texts: list, labels: list, save_path: str = None):
    """
    Train and save the text classification pipeline.

    Args:
        labeled_texts: List of raw or preprocessed text strings.
        labels: List of labels (same length as labeled_texts).
        save_path: Path to save .pkl (default from config).
    """
    pass  # TODO: TfidfVectorizer + LogisticRegression or similar; fit; joblib.dump(pipeline, save_path)


def evaluate_pipeline(pipeline, X_test, y_test) -> dict:
    """
    Compute accuracy and F1 for the trained pipeline.

    Args:
        pipeline: Fitted sklearn pipeline.
        X_test: Test texts.
        y_test: Test labels.

    Returns:
        Dict with "accuracy" and "f1" (or f1 per class).
    """
    pass  # TODO: accuracy_score, f1_score from sklearn.metrics
