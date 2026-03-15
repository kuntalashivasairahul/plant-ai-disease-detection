"""
Reusable Streamlit components for the Smart Plant Care UI.

Placeholder for result cards (prediction class, confidence), suggestion lists
(treatment snippets), and any shared layout or styling used across app.py.
"""

import streamlit as st


def render_result_card(class_name: str, confidence: float):
    """
    Display a single prediction result (class name and confidence score).

    Args:
        class_name: Predicted plant/disease label.
        confidence: Confidence score in [0, 1].
    """
    st.metric(label=class_name, value=f"{confidence:.1%}")


def render_suggestion_list(suggestions: list):
    """
    Display a list of treatment suggestion snippets.

    Args:
        suggestions: List of strings (or dicts with 'text' key).
    """
    for i, item in enumerate(suggestions, 1):
        text = item.get("text", item) if isinstance(item, dict) else item
        st.write(f"{i}. {text}")
