"""
Text preprocessing and classification using NLTK and scikit-learn.

Cleans and tokenizes scraped treatment text, and classifies it (e.g. by
treatment type or relevance) for display or filtering in the UI.
"""

from src.text_processing.preprocess import preprocess_text
from src.text_processing.classifier import load_text_classifier, predict_label
from src.text_processing.pipeline import run_text_pipeline

__all__ = ["preprocess_text", "load_text_classifier", "predict_label", "run_text_pipeline"]
