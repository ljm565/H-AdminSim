from typing import Any
from datetime import date



def is_number(value: Any, allow_none: bool = False) -> bool:
    """
    Whether a value is a number (an int or a float, not a bool).

    Args:
        value (Any): The value.
        allow_none (bool, optional): Whether None passes too. Defaults to False.

    Returns:
        bool: True for a number (or None with `allow_none`).
    """
    return (allow_none and value is None) or (isinstance(value, (int, float)) and not isinstance(value, bool))



def is_integer(value: Any) -> bool:
    """
    Whether a value is an int (not a bool).

    Args:
        value (Any): The value.

    Returns:
        bool: True for an int.
    """
    return isinstance(value, int) and not isinstance(value, bool)



def is_text_list(value: Any) -> bool:
    """
    Whether a value is a non-empty list of non-blank strings.

    Args:
        value (Any): The value.

    Returns:
        bool: True for such a list.
    """
    return isinstance(value, list) and bool(value) and all(isinstance(v, str) and v.strip() for v in value)



def is_iso_date(value: Any) -> bool:
    """
    Whether a value is an ISO date string (``YYYY-MM-DD``, a real calendar date).

    Args:
        value (Any): The value.

    Returns:
        bool: True for such a string.
    """
    try:
        return isinstance(value, str) and len(value) == 10 and date.fromisoformat(value) is not None
    except ValueError:
        return False
