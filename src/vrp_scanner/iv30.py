"""30-DTE implied-volatility interpolation from bracketing expiries."""

import logging
from typing import Any

import numpy as np
import pandas as pd

from . import client, options, utils
from .config import TARGET_DTE
from .models import IV30Result

logger = logging.getLogger(__name__)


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
        tk = client.ensure_ticker(ticker, tk)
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
            return options.get_expiry_iv(ticker, exp, last_price, q=q, tk=tk, chain_cache=chain_cache)

        if lower[0] == upper[0]:
            iv = iv_for_exp(lower[0])
            if pd.isna(iv):
                return IV30Result(np.nan, np.nan, "", "")
            iv_pct = utils.as_percent(iv)
            return IV30Result(iv_pct, iv_pct, f"{lower[1]:.0f}", lower[0])

        iv_low = iv_for_exp(lower[0])
        iv_up = iv_for_exp(upper[0])
        if pd.isna(iv_low) and pd.isna(iv_up):
            return IV30Result(np.nan, np.nan, "", "")
        if pd.isna(iv_low):
            iv_up_pct = utils.as_percent(iv_up)
            return IV30Result(iv_up_pct, iv_up_pct, f"{upper[1]:.0f}", upper[0])
        if pd.isna(iv_up):
            iv_low_pct = utils.as_percent(iv_low)
            return IV30Result(iv_low_pct, iv_low_pct, f"{lower[1]:.0f}", lower[0])
        t_low = utils.tenor_years(lower[1])
        t_up = utils.tenor_years(upper[1])
        t_target = utils.tenor_years(TARGET_DTE)
        if upper[1] != lower[1]:
            weight = (t_target - t_low) / (t_up - t_low)
            weight = min(max(weight, 0.0), 1.0)
        else:
            weight = 0.0
        total_var = (1 - weight) * iv_low**2 * t_low + weight * iv_up**2 * t_up
        iv30 = float(np.sqrt(total_var / t_target))
        iv_nearest = iv_low if abs(lower[1] - TARGET_DTE) < abs(upper[1] - TARGET_DTE) else iv_up
        return IV30Result(
            utils.as_percent(iv30),
            utils.as_percent(iv_nearest),
            f"{lower[1]:.0f}/{upper[1]:.0f}",
            f"{lower[0]}/{upper[0]}",
        )
    except Exception as exc:
        logger.debug("%s: IV30 error: %s", ticker, exc)
        return IV30Result(np.nan, np.nan, "", "")
