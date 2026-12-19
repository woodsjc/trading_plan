"""VRP scanner.

Scans a tier-1 universe of US stocks and index ETFs, filters out names with
upcoming earnings, and estimates historical/implied volatility metrics from
yfinance data.

Important limitations:

- yfinance data is unofficial and may be incomplete, delayed, or changed.
- Historical option-chain data is limited, so IV rank/percentile is computed
  from one fixed near-term contract's trading history. It is not a true 52-week
  or 30-day IV rank: DTE, moneyness, and the contract listing history vary.
- IV30 is interpolated from the nearest expiries bracketing 30 DTE.
- This tool is for research/education only and is not financial advice.
"""

import argparse
import logging
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import brentq
from scipy.stats import norm

logger = logging.getLogger(__name__)

try:
    from curl_cffi import requests as c_requests

    session = c_requests.Session(impersonate="chrome")
except Exception:
    session = None

MARKET_TZ = ZoneInfo("America/New_York")
EARNINGS_WINDOW_DAYS = 21
EARNINGS_LOOKUP_FAILURE_POLICY = "exclude"
EARNINGS_LOOKUP_RETRIES = 3
EARNINGS_LOOKUP_BACKOFF_SECONDS = 0.25
VRP_THRESHOLD = 1.2
DEFAULT_SLEEP_SECONDS = 0.4
RISK_FREE_RATE = 0.045
IV_MIN = 0.05
IV_MAX = 1.50
MIN_DTE = 20
MAX_DTE = 55
TARGET_DTE = 30
MIN_HISTORY_POINTS = 20
MIN_PRICE_HISTORY = 35
INTRINSIC_TOLERANCE = 0.95
MAX_RELATIVE_SPREAD = 0.50
TRAILING_DIVIDEND_DAYS = 365
MAX_IV_HISTORY_POINTS = 252
IV_RANK_FLAT_TOLERANCE = 1e-6

EXCLUDED_COLUMNS = ["Ticker", "Next_Earnings", "Days_To_Earnings", "Reason", "Lookup_Error"]
RESULT_COLUMNS = [
    "Ticker",
    "Type",
    "Price",
    "Scan_Timestamp",
    "Data_Source",
    "Expiry",
    "Next_Earnings",
    "Days_To_Earnings",
    "HV10",
    "HV20",
    "HV30",
    "IV30",
    "IV30_nearest",
    "IV_low_hist",
    "IV_high_hist",
    "IV_Rank",
    "IV_Perc",
    "IV_Rank_N",
    "IV_Rank_Expiry",
    "IV_Rank_Strike",
    "VRP_30",
    "VRP_20",
    "Prem30",
]

TIER1_STOCKS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "GOOG",
    "META",
    "BRK-B",
    "AVGO",
    "TSLA",
    "LLY",
    "JPM",
    "UNH",
    "V",
    "MA",
    "COST",
    "HD",
    "PG",
    "NFLX",
    "ABBV",
    "CRM",
    "BAC",
    "XOM",
    "CVX",
    "KO",
    "PEP",
    "TMO",
    "CSCO",
    "ACN",
    "WMT",
    "MRK",
    "ABT",
    "ADBE",
    "WFC",
    "MCD",
    "AMD",
    "NOW",
    "IBM",
    "DIS",
    "GE",
    "CAT",
    "TXN",
    "INTU",
    "VZ",
    "AMGN",
    "PFE",
    "ISRG",
    "GS",
    "BKNG",
    "AMAT",
    "CMCSA",
    "LOW",
    "RTX",
    "MS",
    "BLK",
    "COP",
    "EL",
    "BA",
    "SYK",
    "AXP",
    "GILD",
    "LRCX",
    "CVS",
    "TJX",
    "REGN",
    "ADI",
    "CI",
    "AMT",
    "ZTS",
    "TMUS",
    "ETN",
    "MO",
    "SHW",
]
TIER1_INDEX = ["SPY", "QQQ", "IWM", "DIA", "XLE", "XLF", "XLK", "GLD", "SLV", "TLT", "XLV", "RSP", "EEM"]
ALL_SYMBOLS = TIER1_STOCKS + TIER1_INDEX


@dataclass
class HVResult:
    hv10: float
    hv20: float
    hv30: float
    price: float
    history: pd.DataFrame


@dataclass
class ContractInfo:
    exp_str: str
    strike: float
    occ: str
    alt_tickers: list[str]
    candidates: list[tuple[str, int]]


@dataclass
class IV30Result:
    iv30: float
    nearest: float
    dtes: str
    expiries: str


@dataclass
class IVRankResult:
    rank: float
    low: float
    high: float
    percentile: float
    n_points: int


class EarningsStatus(StrEnum):
    FOUND = "found"
    NOT_FOUND = "not_found"
    FAILED = "failed"


@dataclass
class EarningsLookupResult:
    status: EarningsStatus
    date: date | None = None
    reason: str | None = None


def market_today() -> date:
    """Return the current date in US market time (America/New_York)."""
    return datetime.now(MARKET_TZ).date()


def parse_date(s: str) -> date:
    """Parse a YYYY-MM-DD string into a date."""
    return date.fromisoformat(s)


def get_output_paths(output_dir: Path | str) -> tuple[Path, Path]:
    """Return (earnings_excluded_csv, scan_results_csv) for an output directory."""
    directory = Path(output_dir).expanduser()
    return directory / "earnings_excluded.csv", directory / "vrp_scan_results.csv"


def _new_ticker(symbol: str) -> Any:
    return yf.Ticker(symbol, session=session)


def _to_float(value: Any) -> float:
    try:
        result = float(value)
    except TypeError, ValueError:
        return np.nan
    return result if np.isfinite(result) else np.nan


def _round_or_nan(value: Any, ndigits: int) -> float:
    number = _to_float(value)
    return round(number, ndigits) if np.isfinite(number) else np.nan


def _pause(seconds: float) -> None:
    if seconds > 0:
        time.sleep(seconds)


def bs_price(S, K, T, r, sigma, opt_type="call", q=0.0):
    """Black-Scholes price for a European call or put (decimal IV, not percent).

    Returns NaN for invalid inputs. Raises ValueError for an unknown opt_type.
    """
    if opt_type not in ("call", "put"):
        raise ValueError(f"opt_type must be 'call' or 'put', got {opt_type!r}")
    values = (S, K, T, r, sigma, q)
    if not all(np.isfinite(_to_float(v)) for v in values):
        return np.nan
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return np.nan
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if opt_type == "call":
        return float(S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))
    return float(K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1))


def calc_iv(mkt_price, S, K, T, r=RISK_FREE_RATE, opt_type="call", q=0.0):
    """Invert Black-Scholes for IV; returns a decimal IV or NaN on failure."""
    if opt_type not in ("call", "put"):
        raise ValueError(f"opt_type must be 'call' or 'put', got {opt_type!r}")
    mkt = _to_float(mkt_price)
    spot = _to_float(S)
    strike = _to_float(K)
    tenor = _to_float(T)
    rate = _to_float(r)
    div_yield = _to_float(q)
    if not all(np.isfinite(v) for v in (mkt, spot, strike, tenor, rate, div_yield)):
        return np.nan
    if mkt <= 0 or tenor <= 0 or spot <= 0 or strike <= 0:
        return np.nan
    try:
        if opt_type == "call":
            intrinsic = max(spot * np.exp(-div_yield * tenor) - strike * np.exp(-rate * tenor), 0.0)
        else:
            intrinsic = max(strike * np.exp(-rate * tenor) - spot * np.exp(-div_yield * tenor), 0.0)
        if mkt < intrinsic * INTRINSIC_TOLERANCE:
            return np.nan

        def objective(sigma: float) -> float:
            price = bs_price(spot, strike, tenor, rate, sigma, opt_type, div_yield)
            return price - mkt if np.isfinite(price) else np.nan

        return float(brentq(objective, 0.01, 5.0, maxiter=200))
    except ValueError, RuntimeError, ZeroDivisionError, FloatingPointError:
        return np.nan


def _call_with_retries(func: Callable[[], Any], symbol: str, label: str) -> Any:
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


def get_next_earnings_date(ticker: str, tk: Any = None) -> EarningsLookupResult:
    """Look up the next future earnings date.

    Returns an explicit result that distinguishes a found date, a successful
    lookup with no upcoming date, and a lookup failure. Failures are retried
    with bounded exponential backoff.
    """
    today = market_today()
    if tk is None:
        try:
            tk = _call_with_retries(lambda: _new_ticker(ticker), ticker, "ticker creation")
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
        cal = _call_with_retries(lambda: tk.calendar, ticker, "calendar lookup")
        if isinstance(cal, dict):
            _add_dates(cal.get("Earnings Date"))
        elif isinstance(cal, pd.DataFrame) and "Earnings Date" in cal.index:
            _add_dates(cal.loc["Earnings Date"].dropna().tolist())
    except Exception as exc:
        failures.append(f"calendar: {exc}")
        logger.warning("%s: calendar lookup failed after retries: %s", ticker, exc)

    if not any(d >= today for d in dates):
        try:
            earnings_dates = _call_with_retries(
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


def get_hv_and_price(ticker: str, tk: Any = None) -> HVResult:
    """Compute HV10/20/30 from adjusted closes and the latest raw close."""
    try:
        if tk is None:
            tk = _new_ticker(ticker)
        hist = tk.history(period="1y", auto_adjust=False)
        if hist is None or hist.empty or len(hist) < MIN_PRICE_HISTORY or "Close" not in hist.columns:
            return HVResult(np.nan, np.nan, np.nan, np.nan, pd.DataFrame())
        raw_close = pd.to_numeric(hist["Close"], errors="coerce")
        adj_close = pd.to_numeric(hist["Adj Close"], errors="coerce") if "Adj Close" in hist.columns else raw_close
        price = _to_float(raw_close.iloc[-1])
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
        price = _to_float(last_price)
        if not np.isfinite(price) or price <= 0:
            return 0.0
        if tk is None:
            tk = _new_ticker(ticker)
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


def _get_option_chain(tk: Any, exp: str, chain_cache: dict[str, Any] | None) -> Any:
    if chain_cache is not None and exp in chain_cache:
        return chain_cache[exp]
    chain = tk.option_chain(exp)
    if chain_cache is not None:
        chain_cache[exp] = chain
    return chain


def get_atm_contract_info(
    ticker: str,
    last_price: float,
    tk: Any = None,
    chain_cache: dict[str, Any] | None = None,
) -> ContractInfo | None:
    """Find the near-30-DTE ATM call and build its OCC contract symbol."""
    try:
        price = _to_float(last_price)
        if not np.isfinite(price) or price <= 0:
            return None
        if tk is None:
            tk = _new_ticker(ticker)
        exps = tk.options
        if not exps:
            return None
        today = market_today()
        candidates: list[tuple[str, int]] = []
        for exp in exps:
            try:
                days = (parse_date(exp) - today).days
            except ValueError:
                continue
            if MIN_DTE <= days <= MAX_DTE:
                candidates.append((exp, days))
        if not candidates:
            fallback: list[tuple[str, int]] = []
            for exp in exps:
                try:
                    days = (parse_date(exp) - today).days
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
        calls = chain.calls
        if calls is None or calls.empty or "strike" not in calls.columns:
            return None
        strikes = pd.to_numeric(calls["strike"], errors="coerce")
        valid_calls = calls[strikes.notna() & (strikes > 0)]
        if valid_calls.empty:
            return None
        valid_strikes = pd.to_numeric(valid_calls["strike"], errors="coerce")
        atm = valid_calls.iloc[(valid_strikes - price).abs().argsort()[:1]].iloc[0]
        strike = float(atm["strike"])
        strike_int = round(strike * 1000)
        exp_yymmdd = parse_date(exp_str).strftime("%y%m%d")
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


def _valid_iv(iv: float) -> bool:
    return bool(np.isfinite(iv) and IV_MIN < iv < IV_MAX)


def _row_float(row: Any, key: str) -> float:
    try:
        return _to_float(row.get(key, np.nan))
    except Exception:
        return np.nan


def _iv_from_row(row: Any, spot: float, tenor: float, opt_type: str, q: float) -> float:
    """Compute IV from a valid two-sided mid first, then yfinance IV fallback."""
    strike = _row_float(row, "strike")
    spot = _to_float(spot)
    tenor = _to_float(tenor)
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
            iv = calc_iv(mid, spot, strike, tenor, r=RISK_FREE_RATE, opt_type=opt_type, q=q)
            if _valid_iv(iv):
                return float(iv)
    yf_iv = _row_float(row, "impliedVolatility")
    if _valid_iv(yf_iv):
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
        if tk is None:
            tk = _new_ticker(ticker)
        chain = _get_option_chain(tk, exp, chain_cache)
        today = market_today()
        tenor = (parse_date(exp) - today).days / 365.0
        spot = _to_float(last_price)
        if not np.isfinite(tenor) or tenor <= 0 or not np.isfinite(spot) or spot <= 0:
            return np.nan
        ivs: list[float] = []
        if target_strike is not None:
            target = _to_float(target_strike)
            if not np.isfinite(target) or target <= 0:
                return np.nan
            calls = chain.calls
            if calls is None or calls.empty or "strike" not in calls.columns:
                return np.nan
            strikes = pd.to_numeric(calls["strike"], errors="coerce")
            exact = calls[strikes.notna() & ((strikes - target).abs() <= 0.01)]
            if exact.empty:
                return np.nan
            for _, row in exact.iterrows():
                iv = _iv_from_row(row, spot, tenor, "call", q)
                if _valid_iv(iv):
                    ivs.append(float(iv))
            return float(np.median(ivs)) if ivs else np.nan
        for df, opt_type in ((chain.calls, "call"), (chain.puts, "put")):
            if df is None or df.empty or "strike" not in df.columns:
                continue
            strikes = pd.to_numeric(df["strike"], errors="coerce")
            valid = df[strikes.notna() & (strikes > 0)]
            if valid.empty:
                continue
            valid_strikes = pd.to_numeric(valid["strike"], errors="coerce")
            near = valid.iloc[(valid_strikes - spot).abs().argsort()[:5]]
            for _, row in near.iterrows():
                iv = _iv_from_row(row, spot, tenor, opt_type, q)
                if _valid_iv(iv):
                    ivs.append(float(iv))
        return float(np.median(ivs)) if ivs else np.nan
    except Exception as exc:
        logger.debug("%s: IV for expiry %s failed: %s", ticker, exp, exc)
        return np.nan


def get_iv30_interp_and_nearest(
    ticker: str,
    last_price: float,
    contract_candidates: list[tuple[str, int]],
    q: float = 0.0,
    tk: Any = None,
    chain_cache: dict[str, Any] | None = None,
) -> IV30Result:
    """Interpolate total variance to 30 DTE and report the nearest-expiry IV (percent)."""
    try:
        if tk is None:
            tk = _new_ticker(ticker)
        ordered = sorted(contract_candidates, key=lambda item: item[1])
        if not ordered:
            return IV30Result(np.nan, np.nan, "", "")
        lower = upper = None
        for exp, days in ordered:
            if days <= TARGET_DTE:
                lower = (exp, days)
            if days >= TARGET_DTE and upper is None:
                upper = (exp, days)
        if lower is None:
            lower = ordered[0]
        if upper is None:
            upper = ordered[-1]

        def iv_for_exp(exp: str) -> float:
            return get_expiry_iv(ticker, exp, last_price, q=q, tk=tk, chain_cache=chain_cache)

        if lower[0] == upper[0]:
            iv = iv_for_exp(lower[0])
            if pd.isna(iv):
                return IV30Result(np.nan, np.nan, "", "")
            return IV30Result(float(iv * 100), float(iv * 100), f"{lower[1]:.0f}", lower[0])

        iv_low = iv_for_exp(lower[0])
        iv_up = iv_for_exp(upper[0])
        if pd.isna(iv_low) and pd.isna(iv_up):
            return IV30Result(np.nan, np.nan, "", "")
        if pd.isna(iv_low):
            return IV30Result(float(iv_up * 100), float(iv_up * 100), f"{upper[1]:.0f}", upper[0])
        if pd.isna(iv_up):
            return IV30Result(float(iv_low * 100), float(iv_low * 100), f"{lower[1]:.0f}", lower[0])
        t_low = lower[1] / 365.0
        t_up = upper[1] / 365.0
        t_target = TARGET_DTE / 365.0
        if upper[1] != lower[1]:
            weight = (t_target - t_low) / (t_up - t_low)
            weight = min(max(weight, 0.0), 1.0)
        else:
            weight = 0.0
        total_var = (1 - weight) * iv_low**2 * t_low + weight * iv_up**2 * t_up
        iv30 = float(np.sqrt(total_var / t_target))
        iv_nearest = iv_low if abs(lower[1] - TARGET_DTE) < abs(upper[1] - TARGET_DTE) else iv_up
        return IV30Result(
            float(iv30 * 100),
            float(iv_nearest * 100),
            f"{lower[1]:.0f}/{upper[1]:.0f}",
            f"{lower[0]}/{upper[0]}",
        )
    except Exception as exc:
        logger.debug("%s: IV30 error: %s", ticker, exc)
        return IV30Result(np.nan, np.nan, "", "")


def _filter_option_history(opt_hist: pd.DataFrame | None) -> pd.DataFrame:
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
    current = _to_float(current_iv)
    if not np.isfinite(current):
        return IVRankResult(np.nan, np.nan, np.nan, np.nan, 0)
    if hist_1y is None or hist_1y.empty or "Close" not in hist_1y.columns:
        return IVRankResult(np.nan, np.nan, np.nan, np.nan, 0)
    try:
        strike = _to_float(contract_info.strike)
        if not np.isfinite(strike) or strike <= 0:
            return IVRankResult(np.nan, np.nan, np.nan, np.nan, 0)
        exp_date = parse_date(contract_info.exp_str)
        symbols = [contract_info.occ, *contract_info.alt_tickers]
        opt_hist = pd.DataFrame()
        for opt_symbol in symbols:
            try:
                raw = _new_ticker(opt_symbol).history(period="1y", auto_adjust=False)
            except Exception as exc:
                logger.debug("%s: option history lookup failed for %s: %s", ticker, opt_symbol, exc)
                continue
            filtered = _filter_option_history(raw)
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
        today = market_today()
        for idx, row in merged.tail(MAX_IV_HISTORY_POINTS).iterrows():
            spot = _to_float(row["Underlying"])
            opt_price = _to_float(row["OptClose"])
            if not np.isfinite(spot) or spot <= 0 or not np.isfinite(opt_price) or opt_price <= 0:
                continue
            hist_date = idx.date() if hasattr(idx, "date") else today
            tenor = (exp_date - hist_date).days / 365.0
            if tenor <= 0.01:
                continue
            iv = calc_iv(opt_price, spot, strike, tenor, r=RISK_FREE_RATE, opt_type="call", q=q)
            if _valid_iv(iv):
                iv_series.append(float(iv) * 100.0)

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


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan symbols for VRP and IV metrics.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for output CSV files (default: current directory).",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=DEFAULT_SLEEP_SECONDS,
        help=f"Seconds to pause between symbols (default: {DEFAULT_SLEEP_SECONDS}).",
    )
    parser.add_argument(
        "--symbols",
        type=str,
        default=None,
        help="Comma-separated symbols to scan instead of the built-in universe.",
    )
    parser.add_argument(
        "--earnings-failure-policy",
        choices=("exclude", "include"),
        default=EARNINGS_LOOKUP_FAILURE_POLICY,
        help="Behavior when earnings lookup fails (default: exclude).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print configuration and exit.")
    return parser.parse_args(argv)


def _format_optional_number(value: float, digits: int) -> str:
    number = _to_float(value)
    return f"{number:.{digits}f}" if np.isfinite(number) else "NaN"


def main(argv: Sequence[str] | None = None) -> None:
    """Run the scan, write output CSVs, and print the VRP screen."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    output_dir = Path.cwd() if args.output_dir is None else Path(args.output_dir).expanduser()
    earnings_path, results_path = get_output_paths(output_dir)
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()] if args.symbols else list(ALL_SYMBOLS)
    today = market_today()
    earnings_cutoff = today + timedelta(days=EARNINGS_WINDOW_DAYS)
    if args.dry_run:
        print(
            f"Dry run: {len(symbols)} symbols, output_dir={output_dir}, "
            f"earnings_failure_policy={args.earnings_failure_policy}, sleep={args.sleep}"
        )
        print("Symbols: " + ", ".join(symbols))
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    sleep_seconds = max(0.0, float(args.sleep))
    results: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    skip_counts: Counter[str] = Counter()
    scan_timestamp = datetime.now(MARKET_TZ).isoformat(timespec="seconds")

    print(
        f"Scanning {len(symbols)} symbols for VRP + IV Rank "
        f"(skipping stocks with earnings on or before {earnings_cutoff})...\n"
    )

    for symbol in symbols:
        tk = None
        try:
            tk = _new_ticker(symbol)
        except Exception as exc:
            logger.warning("%s: ticker creation failed: %s", symbol, exc)

        next_earn: date | None = None
        days_to_earn = np.nan
        if symbol not in TIER1_INDEX:
            try:
                earnings_result = get_next_earnings_date(symbol, tk=tk)
            except Exception as exc:
                earnings_result = EarningsLookupResult(EarningsStatus.FAILED, reason=str(exc))
            if earnings_result.status == EarningsStatus.FAILED:
                reason_text = earnings_result.reason or "unknown error"
                if args.earnings_failure_policy == "exclude":
                    print(f"{symbol}: EARNINGS LOOKUP FAILED ({reason_text}) - SKIPPED")
                    excluded.append(
                        {
                            "Ticker": symbol,
                            "Next_Earnings": None,
                            "Days_To_Earnings": np.nan,
                            "Reason": "lookup_failed",
                            "Lookup_Error": reason_text,
                        }
                    )
                    skip_counts["earnings_lookup_failed"] += 1
                    _pause(sleep_seconds)
                    continue
                print(f"{symbol}: warning - earnings lookup failed ({reason_text}), keeping per policy")
            elif earnings_result.status == EarningsStatus.FOUND and earnings_result.date is not None:
                next_earn = earnings_result.date
                days_to_earn = (next_earn - today).days
                if next_earn <= earnings_cutoff:
                    print(f"{symbol}: EARNINGS {next_earn} (in {days_to_earn}d) - SKIPPED")
                    excluded.append(
                        {
                            "Ticker": symbol,
                            "Next_Earnings": next_earn,
                            "Days_To_Earnings": days_to_earn,
                            "Reason": "earnings",
                            "Lookup_Error": "",
                        }
                    )
                    skip_counts["earnings"] += 1
                    _pause(sleep_seconds)
                    continue

        try:
            chain_cache: dict[str, Any] = {}
            hv_result = get_hv_and_price(symbol, tk=tk)
            price = hv_result.price
            if not np.isfinite(price) or price <= 0:
                print(f"{symbol}: NO PRICE")
                skip_counts["no_price"] += 1
                _pause(sleep_seconds)
                continue
            if not all(np.isfinite(value) and value > 0 for value in (hv_result.hv10, hv_result.hv20, hv_result.hv30)):
                print(
                    f"{symbol}: INVALID HV (HV10={hv_result.hv10:.2f}, "
                    f"HV20={hv_result.hv20:.2f}, HV30={hv_result.hv30:.2f}) - SKIPPED"
                )
                skip_counts["invalid_hv"] += 1
                _pause(sleep_seconds)
                continue
            contract_info = get_atm_contract_info(
                symbol,
                price,
                tk=tk,
                chain_cache=chain_cache,
            )
            if contract_info is None:
                print(f"{symbol}: NO CONTRACT")
                skip_counts["no_contract"] += 1
                _pause(sleep_seconds)
                continue
            q = get_dividend_yield(symbol, price, tk=tk)
            iv30_result = get_iv30_interp_and_nearest(
                symbol,
                price,
                contract_info.candidates,
                q=q,
                tk=tk,
                chain_cache=chain_cache,
            )
            if not np.isfinite(iv30_result.iv30):
                print(f"{symbol}: NO IV30")
                skip_counts["no_iv30"] += 1
                _pause(sleep_seconds)
                continue
            current_contract_iv = get_expiry_iv(
                symbol,
                contract_info.exp_str,
                price,
                q=q,
                tk=tk,
                chain_cache=chain_cache,
                target_strike=contract_info.strike,
            )
            current_iv_pct = current_contract_iv * 100.0 if np.isfinite(current_contract_iv) else np.nan
            rank_result = get_iv_rank(
                symbol,
                current_iv_pct,
                hv_result.history,
                contract_info,
                q=q,
            )
            vrp30 = iv30_result.iv30 / hv_result.hv30 if hv_result.hv30 > 0 else np.nan
            vrp20 = iv30_result.iv30 / hv_result.hv20 if hv_result.hv20 > 0 else np.nan
            results.append(
                {
                    "Ticker": symbol,
                    "Type": "ETF/INDEX" if symbol in TIER1_INDEX else "STOCK",
                    "Price": _round_or_nan(price, 2),
                    "Scan_Timestamp": scan_timestamp,
                    "Data_Source": "yfinance",
                    "Expiry": iv30_result.expiries,
                    "Next_Earnings": next_earn if next_earn is not None else "",
                    "Days_To_Earnings": days_to_earn,
                    "HV10": _round_or_nan(hv_result.hv10, 2),
                    "HV20": _round_or_nan(hv_result.hv20, 2),
                    "HV30": _round_or_nan(hv_result.hv30, 2),
                    "IV30": _round_or_nan(iv30_result.iv30, 2),
                    "IV30_nearest": _round_or_nan(iv30_result.nearest, 2),
                    "IV_low_hist": _round_or_nan(rank_result.low, 2),
                    "IV_high_hist": _round_or_nan(rank_result.high, 2),
                    "IV_Rank": _round_or_nan(rank_result.rank, 1),
                    "IV_Perc": _round_or_nan(rank_result.percentile, 1),
                    "IV_Rank_N": rank_result.n_points,
                    "IV_Rank_Expiry": contract_info.exp_str,
                    "IV_Rank_Strike": _round_or_nan(contract_info.strike, 2),
                    "VRP_30": _round_or_nan(vrp30, 2),
                    "VRP_20": _round_or_nan(vrp20, 2),
                    "Prem30": _round_or_nan(iv30_result.iv30 - hv_result.hv30, 2),
                }
            )
            print(
                f"{symbol}: HV30 {hv_result.hv30:.1f}% IV30 {iv30_result.iv30:.1f}% "
                f"VRP30 {vrp30:.2f} | IV Rank {_format_optional_number(rank_result.rank, 0)}% "
                f"(Low {_format_optional_number(rank_result.low, 1)}% "
                f"High {_format_optional_number(rank_result.high, 1)}%, "
                f"n={rank_result.n_points})"
            )
        except Exception as exc:
            logger.warning("%s: unexpected error - skipping: %s", symbol, exc)
            print(f"{symbol}: ERROR - SKIPPED")
            skip_counts["error"] += 1
        _pause(sleep_seconds)

    excluded_df = pd.DataFrame(excluded, columns=EXCLUDED_COLUMNS)
    excluded_df.to_csv(earnings_path, index=False)
    if excluded:
        print(f"\nExcluded {len(excluded)} symbols -> {earnings_path}")

    if skip_counts:
        summary = ", ".join(f"{key}={value}" for key, value in sorted(skip_counts.items()))
        print(f"Skipped summary: {summary}")

    if not results:
        pd.DataFrame(columns=RESULT_COLUMNS).to_csv(results_path, index=False)
        print("No data")
        return
    df = pd.DataFrame(results, columns=RESULT_COLUMNS)
    df.to_csv(results_path, index=False)
    print(f"\nSaved {len(df)} scanned symbols -> {results_path}")
    df_vrp = df[df["VRP_30"] > VRP_THRESHOLD].sort_values("VRP_30", ascending=False)
    print(f"\n=== VRP_30 > {VRP_THRESHOLD} (Schwab matched, no earnings in next {EARNINGS_WINDOW_DAYS} days) ===")
    print(df_vrp.to_string(index=False))


if __name__ == "__main__":
    main()
