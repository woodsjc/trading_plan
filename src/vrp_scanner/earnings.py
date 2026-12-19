"""Earnings-date lookup with retries and explicit outcome statuses."""

import logging
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from . import client, utils
from .models import EarningsLookupResult, EarningsStatus

logger = logging.getLogger(__name__)


def get_next_earnings_date(ticker: str, tk: Any = None) -> EarningsLookupResult:
    """Look up the next future earnings date.

    Returns an explicit result that distinguishes a found date, a successful
    lookup with no upcoming date, and a lookup failure. Failures are retried
    with bounded exponential backoff.
    """
    today = utils.market_today()
    if tk is None:
        try:
            tk = client.call_with_retries(lambda: client.new_ticker(ticker), ticker, "ticker creation")
        except Exception as exc:
            logger.warning("%s: earnings ticker creation failed: %s", ticker, exc)
            return EarningsLookupResult(EarningsStatus.FAILED, reason=str(exc))

    dates: list[date] = []
    failures: list[str] = []

    def _add_dates(raw: Any) -> None:
        if raw is None:
            return
        if isinstance(raw, (list, tuple, np.ndarray, pd.Series, pd.Index)):
            items = list(raw)
        else:
            items = [raw]
        for item in items:
            try:
                ts = pd.Timestamp(item)
                if pd.isna(ts):
                    continue
                dates.append(ts.date())
            except Exception as exc:
                logger.debug("%s: bad earnings date %r: %s", ticker, item, exc)

    try:
        cal = client.call_with_retries(lambda: tk.calendar, ticker, "calendar lookup")
        if isinstance(cal, dict):
            _add_dates(cal.get("Earnings Date"))
        elif isinstance(cal, pd.DataFrame) and "Earnings Date" in cal.index:
            _add_dates(cal.loc["Earnings Date"].dropna().tolist())
    except Exception as exc:
        failures.append(f"calendar: {exc}")
        logger.warning("%s: calendar lookup failed after retries: %s", ticker, exc)

    if not any(d >= today for d in dates):
        try:
            earnings_dates = client.call_with_retries(
                lambda: tk.get_earnings_dates(limit=8),
                ticker,
                "earnings dates lookup",
            )
            if earnings_dates is not None and not earnings_dates.empty:
                _add_dates(earnings_dates.index)
        except Exception as exc:
            failures.append(f"earnings_dates: {exc}")
            logger.warning("%s: earnings dates lookup failed after retries: %s", ticker, exc)

    future = sorted(d for d in dates if isinstance(d, date) and d >= today)
    if future:
        return EarningsLookupResult(EarningsStatus.FOUND, date=future[0])
    if failures:
        return EarningsLookupResult(EarningsStatus.FAILED, reason="; ".join(failures))
    return EarningsLookupResult(EarningsStatus.NOT_FOUND)
