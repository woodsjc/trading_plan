"""Shared date, numeric, pacing, and unit helpers."""

import time
from datetime import date, datetime
from typing import Any

import numpy as np

from .config import MARKET_TZ


def market_today() -> date:
    """Return the current date in US market time (America/New_York)."""
    return datetime.now(MARKET_TZ).date()


def parse_date(s: str) -> date:
    """Parse a YYYY-MM-DD string into a date."""
    return date.fromisoformat(s)


def days_to_expiry(exp: str, today: date | None = None) -> int:
    """Return calendar days from ``today`` (market date by default) to expiry."""
    return (parse_date(exp) - (today or market_today())).days


def tenor_years(days: int | float) -> float:
    """Convert calendar days to years using a 365-day year."""
    return float(days) / 365.0


def to_float(value: Any) -> float:
    """Coerce a value to a finite float, returning NaN on failure."""
    try:
        result = float(value)
    except TypeError, ValueError:
        return np.nan
    return result if np.isfinite(result) else np.nan


def round_or_nan(value: Any, ndigits: int) -> float:
    """Round a finite numeric value, returning NaN otherwise."""
    number = to_float(value)
    return round(number, ndigits) if np.isfinite(number) else np.nan


def pause(seconds: float) -> None:
    """Sleep between symbols when a positive delay is configured."""
    if seconds > 0:
        time.sleep(seconds)


def as_percent(decimal_value: Any) -> float:
    """Convert a decimal rate (for example 0.30) to percent (30.0)."""
    return to_float(decimal_value) * 100.0


def as_decimal(percent_value: Any) -> float:
    """Convert a percent rate (for example 30.0) to decimal (0.30)."""
    return to_float(percent_value) / 100.0


def format_optional_number(value: float, digits: int) -> str:
    """Format a finite number or return ``NaN`` for missing values."""
    number = to_float(value)
    return f"{number:.{digits}f}" if np.isfinite(number) else "NaN"
