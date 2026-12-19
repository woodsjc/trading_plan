"""Underlying price history, historical volatility, and dividend yield."""

import logging
from typing import Any

import numpy as np
import pandas as pd

from . import client, utils
from .config import MIN_PRICE_HISTORY, TRAILING_DIVIDEND_DAYS
from .models import HVResult

logger = logging.getLogger(__name__)


def get_hv_and_price(ticker: str, tk: Any = None) -> HVResult:
    """Compute HV10/20/30 from adjusted closes and the latest raw close."""
    try:
        tk = client.ensure_ticker(ticker, tk)
        hist = tk.history(period="1y", auto_adjust=False)
        if hist is None or hist.empty or len(hist) < MIN_PRICE_HISTORY or "Close" not in hist.columns:
            return HVResult(np.nan, np.nan, np.nan, np.nan, pd.DataFrame())
        raw_close = pd.to_numeric(hist["Close"], errors="coerce")
        adj_close = pd.to_numeric(hist["Adj Close"], errors="coerce") if "Adj Close" in hist.columns else raw_close
        price = utils.to_float(raw_close.iloc[-1])
        if not np.isfinite(price) or price <= 0:
            price = np.nan
        valid = adj_close.where(np.isfinite(adj_close) & (adj_close > 0))
        log_ret = np.log(valid / valid.shift(1)).replace([np.inf, -np.inf], np.nan).dropna()

        def _hv(window: int) -> float:
            tail = log_ret.tail(window)
            if len(tail) < window:
                return np.nan
            value = float(tail.std() * np.sqrt(252) * 100)
            return value if np.isfinite(value) and value > 0 else np.nan

        return HVResult(_hv(10), _hv(20), _hv(30), price, hist)
    except Exception as exc:
        logger.debug("%s: history lookup failed: %s", ticker, exc)
        return HVResult(np.nan, np.nan, np.nan, np.nan, pd.DataFrame())


def get_dividend_yield(ticker: str, last_price: float, tk: Any = None) -> float:
    """Return the trailing 1-year dividend yield as a fraction (0.0 if unavailable)."""
    try:
        price = utils.to_float(last_price)
        if not np.isfinite(price) or price <= 0:
            return 0.0
        tk = client.ensure_ticker(ticker, tk)
        divs = tk.dividends
        if divs is None or divs.empty:
            return 0.0
        if not isinstance(divs.index, pd.DatetimeIndex):
            divs = divs.copy()
            divs.index = pd.to_datetime(divs.index)
        cutoff = pd.Timestamp.now(tz=divs.index.tz) - pd.Timedelta(days=TRAILING_DIVIDEND_DAYS)
        trailing = divs[divs.index >= cutoff]
        total = float(pd.to_numeric(trailing, errors="coerce").sum())
        result = total / price
        return result if np.isfinite(result) and result >= 0 else 0.0
    except Exception as exc:
        logger.debug("%s: dividend yield lookup failed: %s", ticker, exc)
        return 0.0
