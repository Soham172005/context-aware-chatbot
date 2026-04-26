"""Helper utilities."""

from typing import Any, Dict, List
import json


def format_dict(data: Dict, indent: int = 2) -> str:
    """Format dictionary for display."""
    return json.dumps(data, indent=indent, ensure_ascii=False)


def truncate_text(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """Truncate text to specified length."""
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix


def safe_get(dictionary: Dict, *keys, default: Any = None) -> Any:
    """Safely get nested dictionary values."""
    result = dictionary
    for key in keys:
        if isinstance(result, dict):
            result = result.get(key, default)
        else:
            return default
    return result


def list_to_string(items: List, separator: str = ", ", last_separator: str = " and ") -> str:
    """Convert list to human-readable string."""
    if not items:
        return ""
    if len(items) == 1:
        return str(items[0])
    if len(items) == 2:
        return f"{items[0]}{last_separator}{items[1]}"
    return separator.join(str(i) for i in items[:-1]) + last_separator + str(items[-1])


def validate_input(text: str, min_length: int = 1, max_length: int = 5000) -> bool:
    """Validate user input."""
    if not text:
        return False
    if not isinstance(text, str):
        return False
    if len(text.strip()) < min_length:
        return False
    if len(text) > max_length:
        return False
    return True