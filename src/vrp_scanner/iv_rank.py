"""Historical IV rank and percentile for a fixed option contract."""

import logging

import numpy as np
import pandas as pd

from . import client, pricing, utils
from .config import (
    IV_RANK_FLAT_TOLERANCE,
    MAX_IV_HISTORY_POINTS,
    MIN_HISTORY_POINTS,
    RISK_FREE_RATE,
)
from .models import ContractInfo, IVRankResult

logger = logging.getLogger(__name__)


def filter_option_history(opt_hist: pd.DataFrame | None) -> pd.DataFrame:
    """Keep option-history rows with a positive close and positive volume."""
    if opt_hist is None or opt_hist.empty or "Close" not in opt_hist.columns:
        return pd.DataFrame()
    close = pd.to_numeric(opt_hist["Close"], errors="coerce")
    price_ok = pd.Series(np.isfinite(close), index=opt_hist.index) & (close > 0)
    if "Volume" in opt_hist.columns:
        volume = pd.to_numeric(opt_hist["Volume"], errors="coerce").fillna(0)
        volume_ok = volume > 0
    else:
        volume_ok = pd.Series(False, index=opt_hist.index)
    return opt_hist[price_ok & volume_ok].copy()


def get_iv_rank(
    ticker: str,
    current_iv: float,
    hist_1y: pd.DataFrame,
    contract_info: ContractInfo | None,
    q: float = 0.0,
) -> IVRankResult:
    """Compute IV rank/percentile against the fixed contract's trading history.

    ``current_iv`` is in percent-space (e.g. 30.0 for 30% IV). Both the current
    and historical IVs refer to one fixed strike/expiry call contract; history
    is filtered to positive volume/price observations and the configured
    ``IV_MIN``/``IV_MAX`` bounds. DTE and moneyness change across that history,
    so this is an approximation and its lookback is the contract's listing
    history, not 52 weeks.
    """
    if contract_info is None:
        return IVRankResult(np.nan, np.nan, np.nan, np.nan, 0)
    current = utils.to_float(current_iv)
    if not np.isfinite(current):
        return IVRankResult(np.nan, np.nan, np.nan, np.nan, 0)
    if hist_1y is None or hist_1y.empty or "Close" not in hist_1y.columns:
        return IVRankResult(np.nan, np.nan, np.nan, np.nan, 0)
    try:
        strike = utils.to_float(contract_info.strike)
        if not np.isfinite(strike) or strike <= 0:
            return IVRankResult(np.nan, np.nan, np.nan, np.nan, 0)
        exp_date = utils.parse_date(contract_info.exp_str)
        symbols = [contract_info.occ, *contract_info.alt_tickers]
        opt_hist = pd.DataFrame()
        for opt_symbol in symbols:
            try:
                raw = client.new_ticker(opt_symbol).history(period="1y", auto_adjust=False)
            except Exception as exc:
                logger.debug("%s: option history lookup failed for %s: %s", ticker, opt_symbol, exc)
                continue
            filtered = filter_option_history(raw)
            if len(filtered) > len(opt_hist):
                opt_hist = filtered
            if len(opt_hist) >= MIN_HISTORY_POINTS:
                break
        if len(opt_hist) < MIN_HISTORY_POINTS:
            return IVRankResult(np.nan, np.nan, np.nan, np.nan, len(opt_hist))

        merged = pd.merge(
            hist_1y[["Close"]].rename(columns={"Close": "Underlying"}),
            opt_hist[["Close"]].rename(columns={"Close": "OptClose"}),
            left_index=True,
            right_index=True,
            how="inner",
        )
        if len(merged) < MIN_HISTORY_POINTS:
            return IVRankResult(np.nan, np.nan, np.nan, np.nan, len(merged))

        iv_series: list[float] = []
        today = utils.market_today()
        for idx, row in merged.tail(MAX_IV_HISTORY_POINTS).iterrows():
            spot = utils.to_float(row["Underlying"])
            opt_price = utils.to_float(row["OptClose"])
            if not np.isfinite(spot) or spot <= 0 or not np.isfinite(opt_price) or opt_price <= 0:
                continue
            hist_date = idx.date() if hasattr(idx, "date") else today
            tenor = utils.tenor_years((exp_date - hist_date).days)
            if tenor <= 0.01:
                continue
            iv = pricing.calc_iv(opt_price, spot, strike, tenor, r=RISK_FREE_RATE, opt_type="call", q=q)
            if pricing.valid_iv(iv):
                iv_series.append(utils.as_percent(iv))

        if len(iv_series) < MIN_HISTORY_POINTS:
            return IVRankResult(np.nan, np.nan, np.nan, np.nan, len(iv_series))
        series = np.array(iv_series, dtype=float)
        iv_low = float(np.min(series))
        iv_high = float(np.max(series))
        if iv_high - iv_low <= IV_RANK_FLAT_TOLERANCE:
            return IVRankResult(0.0, iv_low, iv_high, 50.0, len(series))
        rank = float(np.clip((current - iv_low) / (iv_high - iv_low) * 100.0, 0.0, 100.0))
        percentile = float((series < current).sum() / len(series) * 100.0)
        return IVRankResult(rank, iv_low, iv_high, percentile, len(series))
    except Exception as exc:
        logger.debug("%s: IV rank error: %s", ticker, exc)
        return IVRankResult(np.nan, np.nan, np.nan, np.nan, 0)
