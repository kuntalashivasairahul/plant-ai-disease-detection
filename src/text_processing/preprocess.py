"""
NLTK-based text preprocessing pipeline.

Tokenize, lowercase, optionally remove stopwords, and apply stemming or
lemmatization. Input is raw string; output is token list or rejoined string
for use by the classifier.
"""


def preprocess_text(text: str, remove_stopwords: bool = True, stem: bool = True) -> str:
    """
    Clean and normalize text for classification.

    Args:
        text: Raw input string (e.g. scraped paragraph).
        remove_stopwords: Whether to remove NLTK English stopwords.
        stem: Whether to apply stemming (or lemmatization).

    Returns:
        Processed string (tokens rejoined with spaces) or single string representation.
    """
    pass  # TODO: nltk.word_tokenize, lower, stopwords, PorterStemmer or WordNetLemmatizer; return " ".join(tokens)


def tokenize(text: str) -> list:
    """
    Tokenize and lowercase only.

    Args:
        text: Raw string.

    Returns:
        List of tokens.
    """
    pass  # TODO: nltk.word_tokenize and lowercasing
