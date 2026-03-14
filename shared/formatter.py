"""
Generic markdown formatter for any Pydantic model.
Correctly handles str, List, Dict, and other field types.
"""

from pydantic import BaseModel
from typing import Any
import json


def pydantic_to_markdown(data: Any, indent: int = 0) -> str:
    """
    Convert any Pydantic model or dict to clean markdown.

    This is completely generic and works with ANY Pydantic model structure.

    Args:
        data: Pydantic BaseModel instance or dict
        indent: Current indentation level for nested structures

    Returns:
        Formatted markdown string
    """
    indent_str = "  " * indent

    # Convert Pydantic models to dict
    if isinstance(data, BaseModel):
        data = data.model_dump()

    # Handle dictionaries (the main case for Pydantic models)
    if isinstance(data, dict):
        lines = []

        for key, value in data.items():
            # Format key as a readable label
            key_formatted = key.replace("_", " ").title()

            if value is None:
                # Skip None values
                continue

            elif isinstance(value, dict):
                # Nested dict: create a subsection
                lines.append(f"\n### {key_formatted}\n")
                lines.append(pydantic_to_markdown(value, indent + 1))

            elif isinstance(value, (list, tuple)):
                if not value:
                    # Empty list: skip it
                    continue

                # Check if it's a list of dicts
                if isinstance(value[0], dict):
                    lines.append(f"\n### {key_formatted}\n")
                    for item in value:
                        lines.append(pydantic_to_markdown(item, indent + 1))

                # Otherwise it's a simple list (strings, numbers, etc.)
                else:
                    lines.append(f"\n### {key_formatted}\n")
                    for item in value:
                        if isinstance(item, (dict, BaseModel)):
                            lines.append(pydantic_to_markdown(item, indent + 1))
                        else:
                            lines.append(f"{indent_str}- {item}\n")

            else:
                # Primitive value (str, int, float, bool, etc.)
                # This correctly handles strings without iterating characters
                lines.append(f"**{key_formatted}:** {value}\n")

        return "\n".join(lines)

    # Handle lists
    elif isinstance(data, (list, tuple)):
        lines = []
        for item in data:
            if isinstance(item, (dict, BaseModel)):
                lines.append(pydantic_to_markdown(item, indent + 1))
            else:
                lines.append(f"{indent_str}- {item}\n")
        return "\n".join(lines)

    # Handle primitives (str, int, float, bool, etc.)
    else:
        return f"{indent_str}{data}\n"


# Alias for compatibility with old code
def pydantic2md(data: Any) -> str:
    """
    Drop-in replacement for the broken pydantic2md library.
    Works with any Pydantic model.

    Args:
        data: Pydantic BaseModel instance or dict

    Returns:
        Formatted markdown string
    """
    return pydantic_to_markdown(data)
