"""
Web mining for treatment suggestions using requests and BeautifulSoup.

Fetches HTML from URLs, parses content relevant to plant disease/treatment,
and provides a high-level API to search for suggestions by disease/plant name.
"""

from src.web_mining.fetcher import fetch_html
from src.web_mining.parser import extract_treatment_text
from src.web_mining.treatment_search import search_treatments

__all__ = ["fetch_html", "extract_treatment_text", "search_treatments"]
