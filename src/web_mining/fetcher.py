"""
Fetch HTML from a given URL using requests.

Handles timeouts, basic error handling, and optional custom User-Agent
to avoid being blocked. Used by the parser and treatment_search modules.
"""

import requests

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; rv:91.0) Gecko/20100101 Firefox/91.0"
)


def fetch_html(url: str, timeout: int = 10, user_agent: str = None) -> str:
    """
    Fetch the raw HTML content of a URL.

    Args:
        url: Full URL to request.
        timeout: Request timeout in seconds.
        user_agent: Optional User-Agent header string.

    Returns:
        HTML as string. Raises on connection error or non-2xx response.
    """
    headers = {"User-Agent": user_agent or DEFAULT_USER_AGENT}
    response = requests.get(url, timeout=timeout, headers=headers)
    response.raise_for_status()
    return response.text


def fetch_html_safe(url: str, timeout: int = 10):
    """
    Fetch HTML and return None on any error (for robust scraping).

    Args:
        url: Full URL.
        timeout: Timeout in seconds.

    Returns:
        HTML string or None if request failed.
    """
    try:
        return fetch_html(url, timeout=timeout)
    except Exception:
        return None
