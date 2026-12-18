from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

import vrp_scanner as vrp


def test_parse_date():
    assert vrp.parse_date("2026-12-18") == vrp.date(2026, 12, 18)


def test_bs_price_put_call_parity_with_dividend_yield():
    S, K, T, r, q, sigma = 100.0, 95.0, 0.5, 0.04, 0.02, 0.25
    call = vrp.bs_price(S, K, T, r, sigma, "call", q)
    put = vrp.bs_price(S, K, T, r, sigma, "put", q)
    assert call - put == pytest.approx(S * np.exp(-q * T) - K * np.exp(-r * T), rel=1e-9)


def test_calc_iv_round_trip_with_dividend_yield():
    S, K, T, r, q, sigma = 100.0, 105.0, 30 / 365, 0.045, 0.03, 0.28
    price = vrp.bs_price(S, K, T, r, sigma, "call", q)
    assert vrp.calc_iv(price, S, K, T, r, "call", q) == pytest.approx(sigma, rel=1e-5)


class FakeTicker:
    def __init__(self, ticker, session=None):
        self.ticker = ticker
        self.session = session

    def history(self, **kwargs):
        return pd.DataFrame()


class FakeContractTicker(FakeTicker):
    def __init__(self, ticker, session=None, chains=None, options=None, earnings_calendar=None):
        super().__init__(ticker, session)
        self.chains = chains or {}
        self.options = options or []
        self.calendar = earnings_calendar or {}

    def option_chain(self, exp):
        return self.chains[exp]

    def get_earnings_dates(self, limit=8):
        return pd.DataFrame()


class FakeChain:
    def __init__(self, calls, puts=None):
        self.calls = calls
        self.puts = puts if puts is not None else pd.DataFrame()


def _chain_df(rows):
    return pd.DataFrame(
        rows,
        columns=["strike", "impliedVolatility", "bid", "ask", "lastPrice"],
    )


def test_get_next_earnings_date_skips_nat(monkeypatch):
    today = vrp.market_today()
    future = today + timedelta(days=5)
    cal = {"Earnings Date": np.array([pd.NaT, future.strftime("%Y-%m-%d")], dtype=object)}
    monkeypatch.setattr(
        vrp.yf,
        "Ticker",
        lambda ticker, session=None: FakeContractTicker(ticker, session=session, earnings_calendar=cal),
    )
    assert vrp.get_next_earnings_date("TEST") == future


def test_get_next_earnings_date_handles_errors(monkeypatch):
    class BrokenTicker(FakeTicker):
        @property
        def calendar(self):
            raise RuntimeError("calendar down")

        def get_earnings_dates(self, limit=8):
            raise RuntimeError("earnings down")

    monkeypatch.setattr(vrp.yf, "Ticker", BrokenTicker)
    assert vrp.get_next_earnings_date("TEST") is None


def test_iv30_all_below_30d_does_not_extrapolate(monkeypatch):
    today = vrp.market_today()
    exp28 = (today + timedelta(days=28)).strftime("%Y-%m-%d")
    exp20 = (today + timedelta(days=20)).strftime("%Y-%m-%d")
    chains = {
        exp28: FakeChain(_chain_df([[100, 0.30, 1, 1, 1]])),
        exp20: FakeChain(_chain_df([[100, 0.20, 1, 1, 1]])),
    }
    monkeypatch.setattr(
        vrp.yf,
        "Ticker",
        lambda ticker, session=None: FakeContractTicker(ticker, session=session, chains=chains),
    )
    iv30, nearest, dtes, exps = vrp.get_iv30_interp_and_nearest("TEST", 100.0, [(exp28, 28), (exp20, 20)])
    assert iv30 == pytest.approx(30.0)
    assert nearest == pytest.approx(30.0)
    assert dtes == "28"
    assert exps == exp28


def test_iv30_interpolates_variance_for_bracketing_expiries(monkeypatch):
    today = vrp.market_today()
    exp20 = (today + timedelta(days=20)).strftime("%Y-%m-%d")
    exp40 = (today + timedelta(days=40)).strftime("%Y-%m-%d")
    chains = {
        exp20: FakeChain(_chain_df([[100, 0.20, 1, 1, 1]])),
        exp40: FakeChain(_chain_df([[100, 0.40, 1, 1, 1]])),
    }
    monkeypatch.setattr(
        vrp.yf,
        "Ticker",
        lambda ticker, session=None: FakeContractTicker(ticker, session=session, chains=chains),
    )
    iv30, _, dtes, _ = vrp.get_iv30_interp_and_nearest("TEST", 100.0, [(exp20, 20), (exp40, 40)])
    expected = np.sqrt((0.5 * 0.20**2 * 20 + 0.5 * 0.40**2 * 40) / 30) * 100
    assert iv30 == pytest.approx(expected)
    assert dtes == "20/40"


def test_iv_for_exp_falls_back_to_mid_price_iv(monkeypatch):
    today = vrp.market_today()
    exp = (today + timedelta(days=30)).strftime("%Y-%m-%d")
    T = 30 / 365
    mid = vrp.bs_price(100.0, 100.0, T, 0.045, 0.25, "call")
    chains = {
        exp: FakeChain(_chain_df([[100, None, mid - 0.05, mid + 0.05, mid]])),
    }
    monkeypatch.setattr(
        vrp.yf,
        "Ticker",
        lambda ticker, session=None: FakeContractTicker(ticker, session=session, chains=chains),
    )
    iv30, nearest, _, _ = vrp.get_iv30_interp_and_nearest("TEST", 100.0, [(exp, 30)])
    assert iv30 == pytest.approx(25.0, abs=0.05)
    assert nearest == pytest.approx(25.0, abs=0.05)


def test_atm_contract_fallback_keeps_real_dte(monkeypatch):
    today = vrp.market_today()
    exp = (today + timedelta(days=5)).strftime("%Y-%m-%d")
    chains = {exp: FakeChain(_chain_df([[100, 0.3, 1, 1, 1]]))}
    monkeypatch.setattr(
        vrp.yf,
        "Ticker",
        lambda ticker, session=None: FakeContractTicker(ticker, session=session, chains=chains, options=[exp]),
    )
    cinfo = vrp.get_atm_contract_info("TEST", 100.0)
    assert cinfo is not None
    assert cinfo["candidates"] == [(exp, 5)]


def test_alt_option_ticker_for_class_shares(monkeypatch):
    today = vrp.market_today()
    exp = (today + timedelta(days=30)).strftime("%Y-%m-%d")
    chains = {exp: FakeChain(_chain_df([[100, 0.3, 1, 1, 1]]))}
    monkeypatch.setattr(
        vrp.yf,
        "Ticker",
        lambda ticker, session=None: FakeContractTicker(ticker, session=session, chains=chains, options=[exp]),
    )
    cinfo = vrp.get_atm_contract_info("BRK-B", 100.0)
    assert cinfo is not None
    assert cinfo["opt_ticker_yf"].startswith("BRK-B")
    assert cinfo["alt_opt_tickers"][0].startswith("BRK.B")
