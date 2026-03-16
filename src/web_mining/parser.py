"""
Parse HTML with BeautifulSoup to extract treatment-related text.

Extracts sections, paragraphs, or list items that are relevant to plant
disease and treatment. Returns structured text or a list of snippets
for downstream text_processing or display in the UI.
"""

import re
from bs4 import BeautifulSoup

# Keywords that suggest treatment / prevention / care content
TREATMENT_KEYWORDS = (
    "treatment",
    "control",
    "manage",
    "management",
    "prevent",
    "fungicide",
    "remove",
    "spray",
    "airflow",
    "avoid",
    "disease",
    "infection",
)

MIN_TEXT_LENGTH = 40
MAX_TREATMENT_SUGGESTIONS = 8
NAVIGATION_PATTERNS = (
    "toggle",
    "navigation",
    "contents",
    "jump to",
    "edit",
    "sign in",
    "log in",
    "privacy policy",
    "disclaimer",
)

BAD_WORDS = (
    "isbn",
    "retrieved",
    "editor",
    "volume",
    "springer",
    "doi",
)


def _clean_text(text: str) -> str:
    """Normalize whitespace and strip common reference markers like [1], [23]."""
    text = re.sub(r"\[[0-9]+\]", "", text)
    text = re.sub(r"\[citation needed\]", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _is_navigation_text(text: str) -> bool:
    """Heuristic filter for non-content navigation and boilerplate text."""
    lowered = text.lower()
    if any(token in lowered for token in NAVIGATION_PATTERNS):
        return True
    if lowered.startswith("toggle "):
        return True
    return False


def _has_bad_words(text: str) -> bool:
    """Filter references and bibliographic metadata that are not treatment advice."""
    lowered = text.lower()
    return any(word in lowered for word in BAD_WORDS)


def extract_all_paragraphs(html: str) -> list:
    """
    Extract all paragraph text from the page (simpler fallback).

    Args:
        html: Raw HTML.

    Returns:
        List of non-empty paragraph texts (stripped).
    """
    soup = BeautifulSoup(html, "html.parser")
    paragraphs = []
    for p in soup.find_all("p"):
        text = _clean_text(p.get_text(separator=" ", strip=True))
        if text and len(text) > 20 and not _is_navigation_text(text):
            paragraphs.append(text)
    return paragraphs


def extract_treatment_text(html: str) -> list:
    """
    Parse HTML and return a list of text blocks about disease/treatment.

    Prefers paragraphs and list items that mention treatment, prevention,
    or care. Falls back to all paragraphs if few keyword matches.

    Args:
        html: Raw HTML string from fetcher.

    Returns:
        List of strings (paragraphs or bullet points) that look like treatment advice.
    """
    soup = BeautifulSoup(html, "html.parser")
    keywords = re.compile("|".join(re.escape(k) for k in TREATMENT_KEYWORDS), re.I)
    collected = []
    seen = set()

    # Prefer paragraph content for cleaner, suggestion-like output.
    for tag in soup.find_all("p"):
        text = _clean_text(tag.get_text(separator=" ", strip=True))
        if not text or len(text) <= MIN_TEXT_LENGTH or _is_navigation_text(text):
            continue
        if _has_bad_words(text):
            continue
        if not keywords.search(text):
            continue
        if text in seen:
            continue
        seen.add(text)
        collected.append(text)
        if len(collected) >= MAX_TREATMENT_SUGGESTIONS:
            return collected

    # Fallback to list items if paragraphs are too sparse.
    if len(collected) < 6:
        for tag in soup.find_all("li"):
            text = _clean_text(tag.get_text(separator=" ", strip=True))
            if not text or len(text) <= MIN_TEXT_LENGTH or _is_navigation_text(text):
                continue
            if _has_bad_words(text):
                continue
            if not keywords.search(text):
                continue
            if text in seen:
                continue
            seen.add(text)
            collected.append(text)
            if len(collected) >= MAX_TREATMENT_SUGGESTIONS:
                break

    return collected
