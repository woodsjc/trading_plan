import logging
import time
from datetime import date, datetime, timedelta
from pathlib import Path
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
EXCLUDE_UNKNOWN_EARNINGS = False
VRP_THRESHOLD = 1.2
OUTPUT_DIR = Path(__file__).resolve().parent.parent
EARNINGS_EXCLUDED_CSV = OUTPUT_DIR / "earnings_excluded.csv"
SCAN_RESULTS_CSV = OUTPUT_DIR / "vrp_scan_results.csv"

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


def market_today() -> date:
    """Return the current date in US market time (America/New_York)."""
    return datetime.now(MARKET_TZ).date()


def parse_date(s: str) -> date:
    """Parse a YYYY-MM-DD string into a date."""
    return date.fromisoformat(s)


def bs_price(S, K, T, r, sigma, opt_type="call", q=0.0):
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if opt_type == "call":
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def calc_iv(mkt_price, S, K, T, r=0.045, opt_type="call", q=0.0):
    try:
        if mkt_price <= 0 or T <= 0 or S <= 0:
            return np.nan
        # intrinsic bound
        intrinsic = (
            max(S * np.exp(-q * T) - K * np.exp(-r * T), 0)
            if opt_type == "call"
            else max(K * np.exp(-r * T) - S * np.exp(-q * T), 0)
        )
        if mkt_price < intrinsic * 0.95:
            return np.nan
        return brentq(lambda s: bs_price(S, K, T, r, s, opt_type, q) - mkt_price, 0.01, 5.0, maxiter=200)
    except Exception:
        return np.nan


def get_next_earnings_date(ticker):
    """Return the next upcoming earnings date (datetime.date) or None if it can't be found."""
    today = market_today()
    try:
        tk = yf.Ticker(ticker, session=session)
    except Exception as e:
        logger.debug("%s: ticker creation failed: %s", ticker, e)
        return None
    dates = []

    def _add_dates(raw):
        if raw is None:
            return
        if isinstance(raw, (list, tuple, np.ndarray, pd.Series, pd.Index)):
            items = list(raw)
        else:
            items = [raw]
        for d in items:
            try:
                ts = pd.Timestamp(d)
                if pd.isna(ts):
                    continue
                dates.append(ts.date())
            except Exception as e:
                logger.debug("%s: bad earnings date %r: %s", ticker, d, e)

    # Source 1: calendar (fast, usually has the next confirmed/estimated date)
    try:
        cal = tk.calendar
        if isinstance(cal, dict):
            _add_dates(cal.get("Earnings Date"))
        elif isinstance(cal, pd.DataFrame) and "Earnings Date" in cal.index:
            _add_dates(cal.loc["Earnings Date"].dropna().tolist())
    except Exception as e:
        logger.debug("%s: calendar lookup failed: %s", ticker, e)

    # Source 2: earnings-dates table (fallback if calendar gave nothing in the future)
    if not any(d >= today for d in dates):
        try:
            ed = tk.get_earnings_dates(limit=8)
            if ed is not None and not ed.empty:
                _add_dates(ed.index)
        except Exception as e:
            logger.debug("%s: get_earnings_dates failed: %s", ticker, e)

    future = sorted(d for d in dates if isinstance(d, date) and d >= today)
    return future[0] if future else None


def get_hv_and_price(ticker):
    try:
        hist = yf.Ticker(ticker, session=session).history(period="1y", auto_adjust=True)
        if hist.empty or len(hist) < 35:
            return np.nan, np.nan, np.nan, np.nan, hist
        close = hist["Close"]
        log_ret = np.log(close / close.shift(1)).dropna()
        hv10 = log_ret.tail(10).std() * np.sqrt(252) * 100
        hv20 = log_ret.tail(20).std() * np.sqrt(252) * 100
        hv30 = log_ret.tail(30).std() * np.sqrt(252) * 100
        last_price = float(close.iloc[-1])
        return float(hv10), float(hv20), float(hv30), last_price, hist
    except Exception as e:
        logger.debug("%s: history lookup failed: %s", ticker, e)
        return np.nan, np.nan, np.nan, np.nan, pd.DataFrame()


def get_dividend_yield(ticker, last_price):
    """Return the trailing 1-year dividend yield as a fraction (0.0 if unavailable)."""
    try:
        if not last_price or last_price <= 0:
            return 0.0
        divs = yf.Ticker(ticker, session=session).dividends
        if divs is None or divs.empty:
            return 0.0
        cutoff = pd.Timestamp.now(tz=divs.index.tz) - pd.Timedelta(days=365)
        trailing = divs[divs.index >= cutoff]
        return float(trailing.sum() / last_price)
    except Exception as e:
        logger.debug("%s: dividend yield lookup failed: %s", ticker, e)
        return 0.0


def get_atm_contract_info(ticker, last_price):
    try:
        tk = yf.Ticker(ticker, session=session)
        exps = tk.options
        if not exps:
            return None
        today = market_today()
        # find 25-50 DTE expiry for IV30
        candidates = []
        for exp in exps:
            d = parse_date(exp)
            days = (d - today).days
            if 20 <= days <= 55:
                candidates.append((exp, days))
        if not candidates:
            # Fallback: use the expiry closest to 30 DTE, keeping its real DTE
            fallback = []
            for exp in exps:
                days = (parse_date(exp) - today).days
                if days > 0:
                    fallback.append((exp, days))
            if not fallback:
                return None
            fallback.sort(key=lambda x: abs(x[1] - 30))
            candidates = [fallback[0]]
        candidates.sort(key=lambda x: abs(x[1] - 30))
        exp_str, _ = candidates[0]
        chain = tk.option_chain(exp_str)
        calls = chain.calls
        if calls.empty:
            return None
        atm = calls.iloc[(abs(calls["strike"] - last_price)).argsort()[:1]].iloc[0]
        strike = float(atm["strike"])
        # Build OCC symbol for history download: e.g. SPY260930C00770000
        strike_int = round(strike * 1000)
        exp_YYMMDD = parse_date(exp_str).strftime("%y%m%d")
        root = ticker.upper().replace(".", "-")
        occ = f"{root}{exp_YYMMDD}C{strike_int:08d}"
        # Some data sources use dots instead of dashes for class-share roots (e.g. BRK.B)
        alt_tickers = [f"{root.replace('-', '.')}{exp_YYMMDD}C{strike_int:08d}"] if "-" in root else []
        return {
            "exp_str": exp_str,
            "strike": strike,
            "occ": occ,
            "opt_ticker_yf": occ,
            "alt_opt_tickers": alt_tickers,
            "candidates": candidates,
        }
    except Exception as e:
        logger.warning("%s: contract info error: %s", ticker, e)
        return None


def get_iv_rank(ticker, current_iv, last_price, hist_1y, contract_info, q=0.0):
    try:
        if contract_info is None:
            return np.nan, np.nan, np.nan, np.nan, np.nan

        exp_str = contract_info["exp_str"]
        strike = contract_info["strike"]
        symbols = [contract_info["opt_ticker_yf"], *contract_info.get("alt_opt_tickers", [])]

        # Download 1 year of this specific option contract history
        # This is the key to get 52-week IV range without paid API
        opt_hist = pd.DataFrame()
        for opt_symbol in symbols:
            opt_hist = yf.Ticker(opt_symbol, session=session).history(period="1y", auto_adjust=True)
            if not opt_hist.empty and len(opt_hist) >= 20:
                break
        if opt_hist.empty or len(opt_hist) < 20:
            return np.nan, np.nan, np.nan, np.nan, np.nan

        # Align dates
        merged = pd.merge(
            hist_1y[["Close"]].rename(columns={"Close": "Underlying"}),
            opt_hist[["Close"]].rename(columns={"Close": "OptClose"}),
            left_index=True,
            right_index=True,
            how="inner",
        )
        if len(merged) < 20:
            return np.nan, np.nan, np.nan, np.nan, np.nan

        iv_series = []
        today = market_today()
        exp_date = parse_date(exp_str)
        for idx, row in merged.tail(252).iterrows():
            S = float(row["Underlying"])
            opt_price = float(row["OptClose"])
            # T = time to expiry on that historical date
            hist_date = idx.date() if hasattr(idx, "date") else today
            T = (exp_date - hist_date).days / 365
            if T <= 0.01:
                continue
            iv = calc_iv(opt_price, S, strike, T, opt_type="call", q=q)
            if not np.isnan(iv):
                iv_series.append(iv * 100)

        if len(iv_series) < 20:
            return np.nan, np.nan, np.nan, np.nan, np.nan

        iv_series = np.array(iv_series)
        iv_low = float(np.min(iv_series))
        iv_high = float(np.max(iv_series))
        if iv_high == iv_low:
            return 0.0, iv_low, iv_high, 50.0, len(iv_series)

        iv_rank = (current_iv - iv_low) / (iv_high - iv_low) * 100
        # IV Percentile: % of days IV was below current
        iv_perc = float((iv_series < current_iv).sum() / len(iv_series) * 100)

        return float(np.clip(iv_rank, 0, 100)), iv_low, iv_high, iv_perc, len(iv_series)
    except Exception as e:
        logger.debug("%s: IV rank error: %s", ticker, e)
        return np.nan, np.nan, np.nan, np.nan, np.nan


def get_iv30_interp_and_nearest(ticker, last_price, contract_candidates, q=0.0):
    try:
        tk = yf.Ticker(ticker, session=session)
        today = market_today()
        ordered = sorted(contract_candidates, key=lambda x: x[1])

        # Find the two expiries bracketing 30 DTE
        lower = upper = None
        for exp, days in ordered:
            if days <= 30:
                lower = (exp, days)
            if days >= 30 and upper is None:
                upper = (exp, days)
        if lower is None:
            lower = ordered[0]
        if upper is None:
            upper = ordered[-1]

        def iv_for_exp(exp):
            chain = tk.option_chain(exp)
            T = (parse_date(exp) - today).days / 365
            ivs = []
            for df, opt_type in [(chain.calls, "call"), (chain.puts, "put")]:
                if df.empty:
                    continue
                near = df.iloc[(abs(df["strike"] - last_price)).argsort()[:5]]
                for _, c in near.iterrows():
                    raw_iv = c.get("impliedVolatility", np.nan)
                    try:
                        iv = float(raw_iv)
                    except TypeError, ValueError:
                        iv = np.nan
                    if pd.isna(iv) or not 0.05 < iv < 1.50:
                        try:
                            strike = float(c["strike"])
                            bid = float(c.get("bid", 0) or 0)
                            ask = float(c.get("ask", 0) or 0)
                            last = float(c.get("lastPrice", 0) or 0)
                        except TypeError, ValueError:
                            continue
                        mid = (bid + ask) / 2 if bid > 0 and ask > 0 else last
                        iv = calc_iv(mid, last_price, strike, T, opt_type=opt_type, q=q)
                    if not pd.isna(iv) and 0.05 < iv < 1.50:
                        ivs.append(float(iv))
            return float(np.median(ivs)) if ivs else np.nan

        if lower[0] == upper[0]:
            iv = iv_for_exp(lower[0])
            if pd.isna(iv):
                return np.nan, np.nan, "", ""
            return iv * 100, iv * 100, f"{lower[1]:.0f}", lower[0]

        iv_low = iv_for_exp(lower[0])
        iv_up = iv_for_exp(upper[0])
        if pd.isna(iv_low) and pd.isna(iv_up):
            return np.nan, np.nan, "", ""
        if pd.isna(iv_low):
            return iv_up * 100, iv_up * 100, f"{upper[1]:.0f}", upper[0]
        if pd.isna(iv_up):
            return iv_low * 100, iv_low * 100, f"{lower[1]:.0f}", lower[0]

        # Interpolate total variance linearly in time, then convert back to IV at 30 DTE
        t_low = lower[1] / 365
        t_up = upper[1] / 365
        t_target = 30 / 365
        if upper[1] != lower[1]:
            w = (t_target - t_low) / (t_up - t_low)
            w = min(max(w, 0.0), 1.0)
        else:
            w = 0.0
        total_var = (1 - w) * iv_low**2 * t_low + w * iv_up**2 * t_up
        iv30 = float(np.sqrt(total_var / t_target))
        iv_nearest = iv_low if abs(lower[1] - 30) < abs(upper[1] - 30) else iv_up
        return float(iv30 * 100), float(iv_nearest * 100), f"{lower[1]:.0f}/{upper[1]:.0f}", f"{lower[0]}/{upper[0]}"
    except Exception as e:
        logger.debug("%s: IV30 error: %s", ticker, e)
        return np.nan, np.nan, "", ""


def main():
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    results = []
    excluded = []
    today = market_today()
    earnings_cutoff = today + timedelta(days=EARNINGS_WINDOW_DAYS)

    print(
        f"Scanning {len(ALL_SYMBOLS)} symbols for VRP + IV Rank "
        f"(skipping stocks with earnings on or before {earnings_cutoff})...\n"
    )
    for t in ALL_SYMBOLS:
        # --- Earnings filter (stocks only; ETFs/indexes have no earnings) ---
        next_earn = None
        days_to_earn = np.nan
        if t not in TIER1_INDEX:
            try:
                next_earn = get_next_earnings_date(t)
            except Exception as e:
                logger.debug("%s: earnings lookup failed: %s", t, e)
                next_earn = None
            if next_earn is not None:
                days_to_earn = (next_earn - today).days
                if next_earn <= earnings_cutoff:
                    print(f"{t}: EARNINGS {next_earn} (in {days_to_earn}d) - SKIPPED")
                    excluded.append({"Ticker": t, "Next_Earnings": next_earn, "Days_To_Earnings": days_to_earn})
                    time.sleep(0.2)
                    continue
            elif EXCLUDE_UNKNOWN_EARNINGS:
                print(f"{t}: EARNINGS DATE UNKNOWN - SKIPPED")
                excluded.append({"Ticker": t, "Next_Earnings": None, "Days_To_Earnings": np.nan})
                time.sleep(0.2)
                continue
            else:
                print(f"{t}: warning - earnings date unknown, keeping")

        hv10, hv20, hv30, price, hist_1y = get_hv_and_price(t)
        if np.isnan(price):
            print(f"{t}: NO PRICE")
            time.sleep(0.3)
            continue
        cinfo = get_atm_contract_info(t, price)
        if cinfo is None:
            print(f"{t}: NO CONTRACT")
            time.sleep(0.3)
            continue
        q = get_dividend_yield(t, price)
        iv30_interp, iv30_nearest, _dtes, exps = get_iv30_interp_and_nearest(t, price, cinfo["candidates"], q=q)
        if np.isnan(iv30_interp):
            print(f"{t}: NO IV30")
            time.sleep(0.3)
            continue

        iv_rank, iv_low_52w, iv_high_52w, iv_perc, _n_pts = get_iv_rank(t, iv30_interp, price, hist_1y, cinfo, q=q)

        vrp30 = iv30_interp / hv30 if hv30 > 0 else np.nan
        vrp20 = iv30_interp / hv20 if hv20 > 0 else np.nan

        results.append(
            {
                "Ticker": t,
                "Type": "ETF/INDEX" if t in TIER1_INDEX else "STOCK",
                "Price": round(price, 2),
                "Expiry": exps,
                "Next_Earnings": next_earn if next_earn is not None else "",
                "Days_To_Earnings": days_to_earn,
                "HV10": round(hv10, 2),
                "HV20": round(hv20, 2),
                "HV30": round(hv30, 2),
                "IV30": round(iv30_interp, 2),
                "IV30_nearest": round(iv30_nearest, 2),
                "IV_low_52w": round(iv_low_52w, 2) if not np.isnan(iv_low_52w) else np.nan,
                "IV_high_52w": round(iv_high_52w, 2) if not np.isnan(iv_high_52w) else np.nan,
                "IV_Rank": round(iv_rank, 1) if not np.isnan(iv_rank) else np.nan,
                "IV_Perc": round(iv_perc, 1) if not np.isnan(iv_perc) else np.nan,
                "VRP_30": round(vrp30, 2),
                "VRP_20": round(vrp20, 2),
                "Prem30": round(iv30_interp - hv30, 2),
            }
        )
        print(
            f"{t}: HV30 {hv30:.1f}% IV30 {iv30_interp:.1f}% VRP30 {vrp30:.2f} | IV Rank {iv_rank:.0f}% (Low {iv_low_52w:.1f}% High {iv_high_52w:.1f}%)"
        )
        time.sleep(0.4)

    pd.DataFrame(excluded, columns=["Ticker", "Next_Earnings", "Days_To_Earnings"]).to_csv(
        EARNINGS_EXCLUDED_CSV, index=False
    )
    if excluded:
        print(f"\nExcluded {len(excluded)} symbols for earnings -> {EARNINGS_EXCLUDED_CSV}")

    df = pd.DataFrame(results)
    if df.empty:
        print("No data")
        return
    df.to_csv(SCAN_RESULTS_CSV, index=False)
    print(f"\nSaved {len(df)} scanned symbols -> {SCAN_RESULTS_CSV}")
    df_vrp = df[df["VRP_30"] > VRP_THRESHOLD].sort_values("VRP_30", ascending=False)
    print(f"\n=== VRP_30 > {VRP_THRESHOLD} (Schwab matched, no earnings in next {EARNINGS_WINDOW_DAYS} days) ===")
    print(df_vrp.to_string(index=False))


if __name__ == "__main__":
    main()
