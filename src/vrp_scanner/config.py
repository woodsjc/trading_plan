"""Configuration, output schema, and scanned symbol universe."""

from zoneinfo import ZoneInfo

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
