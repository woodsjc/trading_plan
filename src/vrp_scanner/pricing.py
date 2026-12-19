"""Black-Scholes pricing and implied-volatility inversion."""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from .config import INTRINSIC_TOLERANCE, IV_MAX, IV_MIN, RISK_FREE_RATE
from .utils import to_float


def valid_iv(iv: float) -> bool:
    """Return whether an implied volatility is finite and within configured bounds."""
    return bool(np.isfinite(iv) and IV_MIN < iv < IV_MAX)


def bs_price(S, K, T, r, sigma, opt_type="call", q=0.0):
    """Black-Scholes price for a European call or put (decimal IV, not percent).

    Returns NaN for invalid inputs. Raises ValueError for an unknown opt_type.
    """
    if opt_type not in ("call", "put"):
        raise ValueError(f"opt_type must be 'call' or 'put', got {opt_type!r}")
    values = (S, K, T, r, sigma, q)
    if not all(np.isfinite(to_float(v)) for v in values):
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
    mkt = to_float(mkt_price)
    spot = to_float(S)
    strike = to_float(K)
    tenor = to_float(T)
    rate = to_float(r)
    div_yield = to_float(q)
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
