"""
Wire preprocess → classifier: raw scraped text in, predicted label(s) or filtered suggestions out.

Used by the UI to clean and optionally classify treatment snippets before display.
"""


def run_text_pipeline(raw_texts: list, classifier_path: str = None) -> list:
    """
    Preprocess each text and optionally run the classifier.

    Args:
        raw_texts: List of raw scraped strings (e.g. from treatment_search).
        classifier_path: Optional path to sklearn pipeline; if None, only preprocessing is applied.

    Returns:
        List of dicts or tuples: e.g. {"text": preprocessed, "label": predicted_label} or just preprocessed strings.
    """
    pass  # TODO: preprocess_text for each; if classifier_path, load and predict_label; return structured list


def filter_by_relevance(texts: list, classifier_path: str, min_confidence: float = 0.5) -> list:
    """
    Keep only texts classified as relevant (e.g. treatment-related) above a confidence threshold.

    Args:
        texts: List of raw or preprocessed strings.
        classifier_path: Path to classifier.
        min_confidence: Minimum predict_proba for the positive class.

    Returns:
        Filtered list of strings or (text, score) pairs.
    """
    pass  # TODO: predict_proba and filter by min_confidence
