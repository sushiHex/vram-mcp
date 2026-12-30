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


def _number(value) -> float:
    """``value`` as a float; NaN, which passes no range check, if it isn't one."""
    try:
        return math.nan if isinstance(value, bool) else float(value)
    except (TypeError, ValueError, OverflowError):
        return math.nan


def positive_gb(value) -> float:
    number = _number(value)
    if not 0 < number <= sys.maxsize / 1024:
        raise ValueError(f"gb must be a positive finite number, got {value!r}")
    return number


def positive_ttl_seconds(value) -> int:
    """Validate a TTL that survives the ledger's whole-second ISO format."""
    number = _number(value)
    if not (0 < number < math.inf and number.is_integer()):
        raise ValueError("ttl_seconds must be a positive whole number of seconds")
    return int(number)
