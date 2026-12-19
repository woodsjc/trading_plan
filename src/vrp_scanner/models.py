"""Domain models used across the scanner."""

from dataclasses import dataclass
from datetime import date
from enum import StrEnum

import pandas as pd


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
