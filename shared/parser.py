"""JSON parsing utilities for agent pipeline outputs.

Provides safe helpers for extracting structured data from the varied response
formats returned by LLM agents (raw dicts, JSON strings, Pydantic models, and
free-form text containing embedded JSON).
"""

import json
from typing import Any


def extract_json_from_text(text: Any) -> Any:
    """Extract and return a JSON-compatible value from heterogeneous input.

    Normalises the diverse output shapes produced by different LLM agents into
    a plain Python ``dict`` or ``list`` so downstream code can process them
    uniformly.

    Resolution order:
    1. ``dict`` / ``list`` — returned unchanged.
    2. Pydantic ``BaseModel`` — converted via ``model_dump()``.
    3. Non-string primitive — returned unchanged (cannot be parsed).
    4. Valid JSON string — parsed directly with ``json.loads``.
    5. String containing embedded JSON — extracted via regex, then parsed.
    6. Unrecognised string — returned as-is.

    Args:
        text: Agent response in any of the formats listed above.

    Returns:
        A ``dict``, ``list``, or the original value when extraction fails.
    """
    # 1. If it's already a dict or list, return as is
    if isinstance(text, (dict, list)):
        return text

    # 2. If it's a Pydantic model, convert to dict
    if hasattr(text, "model_dump"):
        return text.model_dump()

    # 3. If it's not a string, we can't parse it; return as is
    if not isinstance(text, str):
        return text

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Fallback: Try to extract JSON from within a string using regex
        import re

        match = re.search(r"\[.*\]|\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except:
                pass
        return text
