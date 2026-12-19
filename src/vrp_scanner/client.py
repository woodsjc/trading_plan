"""Yahoo Finance client setup, ticker creation, and retry helpers."""

import logging
import time
from collections.abc import Callable
from typing import Any

import yfinance as yf

from .config import EARNINGS_LOOKUP_BACKOFF_SECONDS, EARNINGS_LOOKUP_RETRIES

logger = logging.getLogger(__name__)

try:
    from curl_cffi import requests as c_requests

    session = c_requests.Session(impersonate="chrome")
except Exception:
    session = None


def new_ticker(symbol: str) -> Any:
    """Create a yfinance ticker using the shared HTTP session."""
    return yf.Ticker(symbol, session=session)


def ensure_ticker(ticker: str, tk: Any = None) -> Any:
    """Return an existing ticker object or create one for ``ticker``."""
    return new_ticker(ticker) if tk is None else tk


def call_with_retries(func: Callable[[], Any], symbol: str, label: str) -> Any:
    """Run ``func`` with bounded exponential-backoff retries."""
    last_exception: Exception | None = None
    for attempt in range(EARNINGS_LOOKUP_RETRIES):
        try:
            return func()
        except Exception as exc:
            last_exception = exc
            logger.debug(
                "%s: %s attempt %d/%d failed: %s",
                symbol,
                label,
                attempt + 1,
                EARNINGS_LOOKUP_RETRIES,
                exc,
            )
            if attempt + 1 < EARNINGS_LOOKUP_RETRIES:
                time.sleep(EARNINGS_LOOKUP_BACKOFF_SECONDS * (2**attempt))
    assert last_exception is not None
    raise last_exception
