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
    "treatment", "prevention", "prevent", "care", "control", "manage",
    "fungicide", "remove", "apply", "ensure", "avoid", "spray", "infected",
    "disease", "symptoms", "water", "airflow", "prune", "sanitation",
)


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
        text = p.get_text(separator=" ", strip=True)
        if text and len(text) > 20:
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

    for tag in soup.find_all(["p", "li"]):
        text = tag.get_text(separator=" ", strip=True)
        if not text or len(text) < 15:
            continue
        # Skip navigation / boilerplate
        if len(text) > 800:
            text = text[:800].rsplit(".", 1)[0] + "."
        if keywords.search(text):
            collected.append(text)

    if not collected:
        collected = extract_all_paragraphs(html)
    return collected
