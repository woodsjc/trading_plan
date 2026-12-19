"""Option-chain access, ATM contract selection, and per-expiry IV."""

import logging
from typing import Any

import numpy as np
import pandas as pd

from . import client, pricing, utils
from .config import MAX_DTE, MAX_RELATIVE_SPREAD, MIN_DTE, RISK_FREE_RATE, TARGET_DTE
from .models import ContractInfo

logger = logging.getLogger(__name__)


def _get_option_chain(tk: Any, exp: str, chain_cache: dict[str, Any] | None) -> Any:
    if chain_cache is not None and exp in chain_cache:
        return chain_cache[exp]
    chain = tk.option_chain(exp)
    if chain_cache is not None:
        chain_cache[exp] = chain
    return chain


def numeric_strikes(df: pd.DataFrame) -> pd.Series:
    """Return the strike column coerced to numeric values."""
    return pd.to_numeric(df["strike"], errors="coerce")


def valid_strike_rows(df: pd.DataFrame | None) -> pd.DataFrame:
    """Return rows with a finite, positive strike."""
    if df is None or df.empty or "strike" not in df.columns:
        return pd.DataFrame()
    strikes = numeric_strikes(df)
    return df[strikes.notna() & (strikes > 0)]


def exact_strike_rows(df: pd.DataFrame | None, target: float) -> pd.DataFrame:
    """Return rows whose strike is within $0.01 of ``target``."""
    valid = valid_strike_rows(df)
    if valid.empty:
        return valid
    strikes = numeric_strikes(valid)
    return valid[(strikes - target).abs() <= 0.01]


def nearest_strike_rows(df: pd.DataFrame | None, spot: float, n: int) -> pd.DataFrame:
    """Return up to ``n`` rows with strikes closest to ``spot``."""
    valid = valid_strike_rows(df)
    if valid.empty:
        return valid
    strikes = numeric_strikes(valid)
    return valid.iloc[(strikes - spot).abs().argsort()[:n]]


def get_atm_contract_info(
    ticker: str,
    last_price: float,
    tk: Any = None,
    chain_cache: dict[str, Any] | None = None,
) -> ContractInfo | None:
    """Find the near-30-DTE ATM call and build its OCC contract symbol."""
    try:
        price = utils.to_float(last_price)
        if not np.isfinite(price) or price <= 0:
            return None
        tk = client.ensure_ticker(ticker, tk)
        exps = tk.options
        if not exps:
            return None
        today = utils.market_today()
        candidates: list[tuple[str, int]] = []
        for exp in exps:
            try:
                days = utils.days_to_expiry(exp, today)
            except ValueError:
                continue
            if MIN_DTE <= days <= MAX_DTE:
                candidates.append((exp, days))
        if not candidates:
            fallback: list[tuple[str, int]] = []
            for exp in exps:
                try:
                    days = utils.days_to_expiry(exp, today)
                except ValueError:
                    continue
                if days > 0:
                    fallback.append((exp, days))
            if not fallback:
                return None
            fallback.sort(key=lambda item: abs(item[1] - TARGET_DTE))
            candidates = [fallback[0]]
        candidates.sort(key=lambda item: abs(item[1] - TARGET_DTE))
        exp_str, _ = candidates[0]
        chain = _get_option_chain(tk, exp_str, chain_cache)
        valid_calls = valid_strike_rows(chain.calls)
        if valid_calls.empty:
            return None
        atm = nearest_strike_rows(valid_calls, price, 1).iloc[0]
        strike = float(atm["strike"])
        strike_int = round(strike * 1000)
        exp_yymmdd = utils.parse_date(exp_str).strftime("%y%m%d")
        root = ticker.upper().replace(".", "-")
        occ = f"{root}{exp_yymmdd}C{strike_int:08d}"
        alt_tickers = [f"{root.replace('-', '.')}{exp_yymmdd}C{strike_int:08d}"] if "-" in root else []
        return ContractInfo(
            exp_str=exp_str,
            strike=strike,
            occ=occ,
            alt_tickers=alt_tickers,
            candidates=candidates,
        )
    except Exception as exc:
        logger.warning("%s: contract info error: %s", ticker, exc)
        return None


def _row_float(row: Any, key: str) -> float:
    try:
        return utils.to_float(row.get(key, np.nan))
    except Exception:
        return np.nan


def _iv_from_row(row: Any, spot: float, tenor: float, opt_type: str, q: float) -> float:
    """Compute IV from a valid two-sided mid first, then yfinance IV fallback."""
    strike = _row_float(row, "strike")
    spot = utils.to_float(spot)
    tenor = utils.to_float(tenor)
    if not np.isfinite(strike) or strike <= 0 or not np.isfinite(spot) or spot <= 0:
        return np.nan
    if not np.isfinite(tenor) or tenor <= 0:
        return np.nan
    bid = _row_float(row, "bid")
    ask = _row_float(row, "ask")
    if (np.isfinite(bid) and bid < 0) or (np.isfinite(ask) and ask < 0):
        return np.nan
    if np.isfinite(bid) and np.isfinite(ask) and bid > 0 and ask > 0:
        if ask < bid:
            return np.nan
        mid = (bid + ask) / 2.0
        if mid > 0 and (ask - bid) / mid <= MAX_RELATIVE_SPREAD:
            iv = pricing.calc_iv(mid, spot, strike, tenor, r=RISK_FREE_RATE, opt_type=opt_type, q=q)
            if pricing.valid_iv(iv):
                return float(iv)
    yf_iv = _row_float(row, "impliedVolatility")
    if pricing.valid_iv(yf_iv):
        return float(yf_iv)
    return np.nan


def get_expiry_iv(
    ticker: str,
    exp: str,
    last_price: float,
    q: float = 0.0,
    tk: Any = None,
    chain_cache: dict[str, Any] | None = None,
    target_strike: float | None = None,
) -> float:
    """Return IV (decimal) for one expiry, or NaN.

    With ``target_strike`` set, use only the exact-strike call row (the fixed
    contract used by IV rank). Otherwise return the median near-ATM IV across
    calls and puts for IV30.
    """
    try:
        tk = client.ensure_ticker(ticker, tk)
        chain = _get_option_chain(tk, exp, chain_cache)
        today = utils.market_today()
        tenor = utils.tenor_years(utils.days_to_expiry(exp, today))
        spot = utils.to_float(last_price)
        if not np.isfinite(tenor) or tenor <= 0 or not np.isfinite(spot) or spot <= 0:
            return np.nan
        ivs: list[float] = []
        if target_strike is not None:
            target = utils.to_float(target_strike)
            if not np.isfinite(target) or target <= 0:
                return np.nan
            exact = exact_strike_rows(chain.calls, target)
            if exact.empty:
                return np.nan
            for _, row in exact.iterrows():
                iv = _iv_from_row(row, spot, tenor, "call", q)
                if pricing.valid_iv(iv):
                    ivs.append(float(iv))
            return float(np.median(ivs)) if ivs else np.nan
        for df, opt_type in ((chain.calls, "call"), (chain.puts, "put")):
            if df is None or df.empty or "strike" not in df.columns:
                continue
            near = nearest_strike_rows(df, spot, 5)
            for _, row in near.iterrows():
                iv = _iv_from_row(row, spot, tenor, opt_type, q)
                if pricing.valid_iv(iv):
                    ivs.append(float(iv))
        return float(np.median(ivs)) if ivs else np.nan
    except Exception as exc:
        logger.debug("%s: IV for expiry %s failed: %s", ticker, exp, exc)
        return np.nan
