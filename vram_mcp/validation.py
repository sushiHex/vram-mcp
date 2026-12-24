"""Validation for values that become durable coordination records."""

from __future__ import annotations

import math
import sys


def is_count(value) -> bool:
    """A whole number >= 0. ``bool`` is excluded: ``isinstance(True, int)``."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def is_finite_number(value) -> bool:
    """A real int or float that is neither a bool, NaN, infinite, nor an int
    beyond any float."""
    try:
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value))
    except OverflowError:
        return False


def is_nonblank(value) -> bool:
    """A string with something besides whitespace in it."""
    return isinstance(value, str) and bool(value.strip())


def nonblank_text(value, name: str) -> str:
    if not is_nonblank(value):
        raise ValueError(f"{name} must be a non-blank string")
    return value.strip()


def positive_gb(value) -> float:
    if isinstance(value, bool):
        raise ValueError(f"gb must be a positive finite number, got {value!r}")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"gb must be a positive finite number, got {value!r}")
    if (not math.isfinite(value) or value <= 0
            or value > sys.maxsize / 1024):
        raise ValueError(f"gb must be a positive finite number, got {value!r}")
    return value


def positive_ttl_seconds(value) -> int:
    """Validate a TTL that survives the ledger's whole-second ISO format."""
    if isinstance(value, bool):
        raise ValueError("ttl_seconds must be a positive whole number of seconds")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("ttl_seconds must be a positive whole number of seconds")
    if not math.isfinite(number) or number <= 0 or not number.is_integer():
        raise ValueError("ttl_seconds must be a positive whole number of seconds")
    return int(number)
