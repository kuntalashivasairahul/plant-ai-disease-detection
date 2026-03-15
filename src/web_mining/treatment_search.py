"""
High-level API: given plant and disease name, retrieve treatment suggestions.

Builds a search query, fetches from Wikipedia and agriculture extension
sources, uses fetcher and parser to extract paragraphs about treatment,
prevention, and care. Returns 5–10 short text suggestions.
"""

import re
from typing import Optional
from urllib.parse import quote_plus, urljoin

from src.web_mining.fetcher import fetch_html_safe
from src.web_mining.parser import extract_treatment_text, extract_all_paragraphs

# Reliable plant disease / agriculture sources
WIKIPEDIA_SEARCH_URL = "https://en.wikipedia.org/w/index.php"
WIKIPEDIA_BASE = "https://en.wikipedia.org"
EXTENSION_SEARCH_URL = "https://search.extension.org/search?q="
# Max suggestions to return (user asked for 5–10)
MIN_SUGGESTIONS = 5
MAX_SUGGESTIONS = 10
# Prefer paragraphs under this length for "short" suggestions
MAX_SNIPPET_LEN = 300


def _build_query(plant_name: str, disease_name: str) -> str:
    """Build search query: '{plant_name} {disease_name} treatment'."""
    parts = [s.strip() for s in (plant_name, disease_name) if s and s.strip()]
    query = " ".join(parts) + " treatment"
    return query.strip()


def _wikipedia_search_url(query: str) -> str:
    """URL for Wikipedia full-text search."""
    return f"{WIKIPEDIA_SEARCH_URL}?search={quote_plus(query)}&title=Special:Search&fulltext=1"


def _first_wikipedia_result_link(html: str) -> Optional[str]:
    """Parse Wikipedia search results page and return first result article URL (absolute)."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    # Search results: links inside .mw-search-result that point to /wiki/ (not Special:)
    for div in soup.select(".mw-search-result"):
        a = div.find("a", href=True)
        if not a:
            continue
        href = a.get("href", "")
        if href.startswith("/wiki/") and ":" not in href.split("/wiki/", 1)[-1][:20]:
            return urljoin(WIKIPEDIA_BASE, href)
    return None


def _fetch_wikipedia_content(query: str) -> Optional[str]:
    """Fetch Wikipedia search page, then fetch first result article; return its HTML or None."""
    search_url = _wikipedia_search_url(query)
    search_html = fetch_html_safe(search_url, timeout=10)
    if not search_html:
        return None
    article_url = _first_wikipedia_result_link(search_html)
    if not article_url:
        # Fallback: try direct wiki page from query (e.g. Tomato_leaf_mold)
        title = query.replace(" ", "_")
        article_url = f"{WIKIPEDIA_BASE}/wiki/{quote_plus(title)}"
    return fetch_html_safe(article_url, timeout=10)


def _fetch_extension_content(query: str) -> Optional[str]:
    """Fetch extension.org search results page HTML."""
    url = EXTENSION_SEARCH_URL + quote_plus(query)
    return fetch_html_safe(url, timeout=10)


def _shorten_and_clean(suggestions: list[str], max_len: int = MAX_SNIPPET_LEN) -> list[str]:
    """Shorten long strings to sentences, dedupe, and return a clean list."""
    seen = set()
    out = []
    for s in suggestions:
        s = s.strip()
        if not s or s in seen:
            continue
        # Prefer first sentence(s) if too long
        if len(s) > max_len:
            sentences = re.split(r"(?<=[.!])\s+", s)
            chunk = ""
            for sent in sentences:
                if len(chunk) + len(sent) + 1 <= max_len:
                    chunk = (chunk + " " + sent).strip()
                else:
                    break
            s = chunk or s[: max_len - 3].rsplit(" ", 1)[0] + "..."
        s = s.strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def search_treatments(
    plant_name: str,
    disease_name: str,
    max_results: int = MAX_SUGGESTIONS,
) -> list[str]:
    """
    Search for treatment suggestions for the given plant and disease.

    1. Builds query: "{plant_name} {disease_name} treatment"
    2. Fetches from Wikipedia (and optionally extension search)
    3. Uses fetcher and parser to extract paragraphs about treatment, prevention, care
    4. Returns 5–10 short text suggestions (list of strings).

    Args:
        plant_name: e.g. "Tomato", "Apple"
        disease_name: e.g. "Leaf Mold", "Scab"
        max_results: Maximum number of suggestions (default 10; will return 5–10 if available).

    Returns:
        List of short paragraph strings, e.g.:
        ["Remove infected leaves immediately.", "Apply neem oil or fungicide spray.", ...]
    """
    query = _build_query(plant_name, disease_name)
    if not query or query == "treatment":
        return []

    all_snippets = []

    # Wikipedia: search then first result article
    article_html = _fetch_wikipedia_content(query)
    if article_html:
        all_snippets.extend(extract_treatment_text(article_html))
    if len(all_snippets) < MIN_SUGGESTIONS:
        if article_html:
            all_snippets.extend(extract_all_paragraphs(article_html))
        # Try extension search page
        ext_html = _fetch_extension_content(query)
        if ext_html:
            all_snippets.extend(extract_treatment_text(ext_html))
            if len(all_snippets) < MIN_SUGGESTIONS:
                all_snippets.extend(extract_all_paragraphs(ext_html))

    cleaned = _shorten_and_clean(all_snippets)
    return cleaned[:max_results]


def get_treatment_url(plant_name: str, disease_name: str) -> str:
    """
    Return a URL that can be used to look up treatments (Wikipedia search).

    Args:
        plant_name: e.g. "Tomato"
        disease_name: e.g. "Leaf Mold"

    Returns:
        A single URL string (Wikipedia search for "{plant_name} {disease_name} treatment").
    """
    query = _build_query(plant_name, disease_name)
    return _wikipedia_search_url(query) if query else ""
