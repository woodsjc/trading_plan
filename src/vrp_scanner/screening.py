"""Per-symbol screening pipeline, skip accounting, and row builders."""

import logging
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np

from . import client, earnings, iv30, iv_rank, options, underlying, utils
from .config import EARNINGS_WINDOW_DAYS, TIER1_INDEX
from .models import ContractInfo, EarningsLookupResult, EarningsStatus, HVResult, IV30Result, IVRankResult

logger = logging.getLogger(__name__)


@dataclass
class ScanOutcome:
    result: dict[str, Any] | None = None
    excluded: dict[str, Any] | None = None
    skip_reason: str | None = None


@dataclass
class ScanResults:
    results: list[dict[str, Any]]
    excluded: list[dict[str, Any]]
    skip_counts: Counter[str]


def build_excluded_row(
    ticker: str,
    *,
    next_earnings: date | None,
    days_to_earnings: float,
    reason: str,
    lookup_error: str,
) -> dict[str, Any]:
    """Build one row for ``earnings_excluded.csv``."""
    return {
        "Ticker": ticker,
        "Next_Earnings": next_earnings,
        "Days_To_Earnings": days_to_earnings,
        "Reason": reason,
        "Lookup_Error": lookup_error,
    }


def build_result_row(
    symbol: str,
    *,
    price: float,
    scan_timestamp: str,
    next_earn: date | None,
    days_to_earn: float,
    hv_result: HVResult,
    iv30_result: IV30Result,
    rank_result: IVRankResult,
    contract_info: ContractInfo,
    vrp30: float,
    vrp20: float,
) -> dict[str, Any]:
    """Build one row for ``vrp_scan_results.csv``."""
    return {
        "Ticker": symbol,
        "Type": "ETF/INDEX" if symbol in TIER1_INDEX else "STOCK",
        "Price": utils.round_or_nan(price, 2),
        "Scan_Timestamp": scan_timestamp,
        "Data_Source": "yfinance",
        "Expiry": iv30_result.expiries,
        "Next_Earnings": next_earn if next_earn is not None else "",
        "Days_To_Earnings": days_to_earn,
        "HV10": utils.round_or_nan(hv_result.hv10, 2),
        "HV20": utils.round_or_nan(hv_result.hv20, 2),
        "HV30": utils.round_or_nan(hv_result.hv30, 2),
        "IV30": utils.round_or_nan(iv30_result.iv30, 2),
        "IV30_nearest": utils.round_or_nan(iv30_result.nearest, 2),
        "IV_low_hist": utils.round_or_nan(rank_result.low, 2),
        "IV_high_hist": utils.round_or_nan(rank_result.high, 2),
        "IV_Rank": utils.round_or_nan(rank_result.rank, 1),
        "IV_Perc": utils.round_or_nan(rank_result.percentile, 1),
        "IV_Rank_N": rank_result.n_points,
        "IV_Rank_Expiry": contract_info.exp_str,
        "IV_Rank_Strike": utils.round_or_nan(contract_info.strike, 2),
        "VRP_30": utils.round_or_nan(vrp30, 2),
        "VRP_20": utils.round_or_nan(vrp20, 2),
        "Prem30": utils.round_or_nan(iv30_result.iv30 - hv_result.hv30, 2),
    }


def scan_symbol(
    symbol: str,
    *,
    earnings_failure_policy: str,
    today: date,
    scan_timestamp: str,
) -> ScanOutcome:
    """Run the earnings filter and metric pipeline for one symbol."""
    earnings_cutoff = today + timedelta(days=EARNINGS_WINDOW_DAYS)
    tk = None
    try:
        tk = client.new_ticker(symbol)
    except Exception as exc:
        logger.warning("%s: ticker creation failed: %s", symbol, exc)

    next_earn: date | None = None
    days_to_earn = np.nan
    if symbol not in TIER1_INDEX:
        try:
            earnings_result = earnings.get_next_earnings_date(symbol, tk=tk)
        except Exception as exc:
            earnings_result = EarningsLookupResult(EarningsStatus.FAILED, reason=str(exc))
        if earnings_result.status == EarningsStatus.FAILED:
            reason_text = earnings_result.reason or "unknown error"
            if earnings_failure_policy == "exclude":
                print(f"{symbol}: EARNINGS LOOKUP FAILED ({reason_text}) - SKIPPED")
                return ScanOutcome(
                    excluded=build_excluded_row(
                        symbol,
                        next_earnings=None,
                        days_to_earnings=np.nan,
                        reason="lookup_failed",
                        lookup_error=reason_text,
                    ),
                    skip_reason="earnings_lookup_failed",
                )
            print(f"{symbol}: warning - earnings lookup failed ({reason_text}), keeping per policy")
        elif earnings_result.status == EarningsStatus.FOUND and earnings_result.date is not None:
            next_earn = earnings_result.date
            days_to_earn = (next_earn - today).days
            if next_earn <= earnings_cutoff:
                print(f"{symbol}: EARNINGS {next_earn} (in {days_to_earn}d) - SKIPPED")
                return ScanOutcome(
                    excluded=build_excluded_row(
                        symbol,
                        next_earnings=next_earn,
                        days_to_earnings=days_to_earn,
                        reason="earnings",
                        lookup_error="",
                    ),
                    skip_reason="earnings",
                )

    try:
        chain_cache: dict[str, Any] = {}
        hv_result = underlying.get_hv_and_price(symbol, tk=tk)
        price = hv_result.price
        if not np.isfinite(price) or price <= 0:
            print(f"{symbol}: NO PRICE")
            return ScanOutcome(skip_reason="no_price")
        if not all(np.isfinite(value) and value > 0 for value in (hv_result.hv10, hv_result.hv20, hv_result.hv30)):
            print(
                f"{symbol}: INVALID HV (HV10={hv_result.hv10:.2f}, "
                f"HV20={hv_result.hv20:.2f}, HV30={hv_result.hv30:.2f}) - SKIPPED"
            )
            return ScanOutcome(skip_reason="invalid_hv")
        contract_info = options.get_atm_contract_info(
            symbol,
            price,
            tk=tk,
            chain_cache=chain_cache,
        )
        if contract_info is None:
            print(f"{symbol}: NO CONTRACT")
            return ScanOutcome(skip_reason="no_contract")
        q = underlying.get_dividend_yield(symbol, price, tk=tk)
        iv30_result = iv30.get_iv30_interp_and_nearest(
            symbol,
            price,
            contract_info.candidates,
            q=q,
            tk=tk,
            chain_cache=chain_cache,
        )
        if not np.isfinite(iv30_result.iv30):
            print(f"{symbol}: NO IV30")
            return ScanOutcome(skip_reason="no_iv30")
        current_contract_iv = options.get_expiry_iv(
            symbol,
            contract_info.exp_str,
            price,
            q=q,
            tk=tk,
            chain_cache=chain_cache,
            target_strike=contract_info.strike,
        )
        current_iv_pct = utils.as_percent(current_contract_iv) if np.isfinite(current_contract_iv) else np.nan
        rank_result = iv_rank.get_iv_rank(
            symbol,
            current_iv_pct,
            hv_result.history,
            contract_info,
            q=q,
        )
        vrp30 = iv30_result.iv30 / hv_result.hv30 if hv_result.hv30 > 0 else np.nan
        vrp20 = iv30_result.iv30 / hv_result.hv20 if hv_result.hv20 > 0 else np.nan
        row = build_result_row(
            symbol,
            price=price,
            scan_timestamp=scan_timestamp,
            next_earn=next_earn,
            days_to_earn=days_to_earn,
            hv_result=hv_result,
            iv30_result=iv30_result,
            rank_result=rank_result,
            contract_info=contract_info,
            vrp30=vrp30,
            vrp20=vrp20,
        )
        print(
            f"{symbol}: HV30 {hv_result.hv30:.1f}% IV30 {iv30_result.iv30:.1f}% "
            f"VRP30 {vrp30:.2f} | IV Rank {utils.format_optional_number(rank_result.rank, 0)}% "
            f"(Low {utils.format_optional_number(rank_result.low, 1)}% "
            f"High {utils.format_optional_number(rank_result.high, 1)}%, "
            f"n={rank_result.n_points})"
        )
        return ScanOutcome(result=row)
    except Exception as exc:
        logger.warning("%s: unexpected error - skipping: %s", symbol, exc)
        print(f"{symbol}: ERROR - SKIPPED")
        return ScanOutcome(skip_reason="error")


def run_scan(
    symbols: list[str],
    *,
    sleep_seconds: float,
    earnings_failure_policy: str,
    today: date,
    scan_timestamp: str,
) -> ScanResults:
    """Scan all symbols with per-symbol skip isolation and pacing."""
    earnings_cutoff = today + timedelta(days=EARNINGS_WINDOW_DAYS)
    results: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    skip_counts: Counter[str] = Counter()

    print(
        f"Scanning {len(symbols)} symbols for VRP + IV Rank "
        f"(skipping stocks with earnings on or before {earnings_cutoff})...\n"
    )

    for symbol in symbols:
        outcome = scan_symbol(
            symbol,
            earnings_failure_policy=earnings_failure_policy,
            today=today,
            scan_timestamp=scan_timestamp,
        )
        if outcome.result is not None:
            results.append(outcome.result)
        if outcome.excluded is not None:
            excluded.append(outcome.excluded)
        if outcome.skip_reason is not None:
            skip_counts[outcome.skip_reason] += 1
        utils.pause(sleep_seconds)

    return ScanResults(results=results, excluded=excluded, skip_counts=skip_counts)
