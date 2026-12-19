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

from .cli import main, parse_args
from .config import (
    ALL_SYMBOLS,
    DEFAULT_SLEEP_SECONDS,
    EARNINGS_LOOKUP_BACKOFF_SECONDS,
    EARNINGS_LOOKUP_FAILURE_POLICY,
    EARNINGS_LOOKUP_RETRIES,
    EARNINGS_WINDOW_DAYS,
    EXCLUDED_COLUMNS,
    INTRINSIC_TOLERANCE,
    IV_MAX,
    IV_MIN,
    IV_RANK_FLAT_TOLERANCE,
    MARKET_TZ,
    MAX_DTE,
    MAX_IV_HISTORY_POINTS,
    MAX_RELATIVE_SPREAD,
    MIN_DTE,
    MIN_HISTORY_POINTS,
    MIN_PRICE_HISTORY,
    RESULT_COLUMNS,
    RISK_FREE_RATE,
    TARGET_DTE,
    TIER1_INDEX,
    TIER1_STOCKS,
    TRAILING_DIVIDEND_DAYS,
    VRP_THRESHOLD,
)
from .earnings import get_next_earnings_date
from .iv30 import get_iv30_interp_and_nearest
from .iv_rank import get_iv_rank
from .models import (
    ContractInfo,
    EarningsLookupResult,
    EarningsStatus,
    HVResult,
    IV30Result,
    IVRankResult,
)
from .options import get_atm_contract_info, get_expiry_iv
from .pricing import bs_price, calc_iv
from .reporting import get_output_paths
from .underlying import get_dividend_yield, get_hv_and_price
from .utils import market_today, parse_date

__all__ = [
    "ALL_SYMBOLS",
    "DEFAULT_SLEEP_SECONDS",
    "EARNINGS_LOOKUP_BACKOFF_SECONDS",
    "EARNINGS_LOOKUP_FAILURE_POLICY",
    "EARNINGS_LOOKUP_RETRIES",
    "EARNINGS_WINDOW_DAYS",
    "EXCLUDED_COLUMNS",
    "INTRINSIC_TOLERANCE",
    "IV_MAX",
    "IV_MIN",
    "IV_RANK_FLAT_TOLERANCE",
    "MARKET_TZ",
    "MAX_DTE",
    "MAX_IV_HISTORY_POINTS",
    "MAX_RELATIVE_SPREAD",
    "MIN_DTE",
    "MIN_HISTORY_POINTS",
    "MIN_PRICE_HISTORY",
    "RESULT_COLUMNS",
    "RISK_FREE_RATE",
    "TARGET_DTE",
    "TIER1_INDEX",
    "TIER1_STOCKS",
    "TRAILING_DIVIDEND_DAYS",
    "VRP_THRESHOLD",
    "ContractInfo",
    "EarningsLookupResult",
    "EarningsStatus",
    "HVResult",
    "IV30Result",
    "IVRankResult",
    "bs_price",
    "calc_iv",
    "get_atm_contract_info",
    "get_dividend_yield",
    "get_expiry_iv",
    "get_hv_and_price",
    "get_iv30_interp_and_nearest",
    "get_iv_rank",
    "get_next_earnings_date",
    "get_output_paths",
    "main",
    "market_today",
    "parse_args",
    "parse_date",
]
