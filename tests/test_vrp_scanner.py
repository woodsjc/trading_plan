from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

import vrp_scanner as vrp
import vrp_scanner.cli as cli_mod
import vrp_scanner.client as client_mod
import vrp_scanner.earnings as earnings_mod
import vrp_scanner.iv30 as iv30_mod
import vrp_scanner.iv_rank as iv_rank_mod
import vrp_scanner.options as options_mod
import vrp_scanner.underlying as underlying_mod


def _chain_df(rows):
    return pd.DataFrame(
        rows,
        columns=["strike", "impliedVolatility", "bid", "ask", "lastPrice"],
    )


class FakeChain:
    def __init__(self, calls, puts=None):
        self.calls = calls
        self.puts = puts if puts is not None else pd.DataFrame()


class FakeTicker:
    def __init__(
        self,
        ticker,
        session=None,
        *,
        history_df=None,
        dividends=None,
        chains=None,
        options=None,
        calendar=None,
        earnings_dates=None,
        calendar_exc=None,
        earnings_dates_exc=None,
        chain_exc=None,
        history_exc=None,
        dividends_exc=None,
    ):
        self.ticker = ticker
        self.session = session
        self._history = history_df if history_df is not None else pd.DataFrame()
        self._dividends = dividends
        self._chains = chains or {}
        self.options = options or []
        self._calendar = calendar if calendar is not None else {}
        self._earnings_dates = earnings_dates if earnings_dates is not None else pd.DataFrame()
        self._calendar_exc = calendar_exc
        self._earnings_dates_exc = earnings_dates_exc
        self._chain_exc = chain_exc or {}
        self._history_exc = history_exc
        self._dividends_exc = dividends_exc

    @property
    def calendar(self):
        if self._calendar_exc is not None:
            raise self._calendar_exc
        return self._calendar

    @property
    def dividends(self):
        if self._dividends_exc is not None:
            raise self._dividends_exc
        if self._dividends is None:
            return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
        return self._dividends

    def history(self, **kwargs):
        if self._history_exc is not None:
            raise self._history_exc
        return self._history.copy()

    def option_chain(self, exp):
        if exp in self._chain_exc:
            raise self._chain_exc[exp]
        return self._chains[exp]

    def get_earnings_dates(self, limit=8):
        if self._earnings_dates_exc is not None:
            raise self._earnings_dates_exc
        return self._earnings_dates


def _make_history(closes, adj_close=None):
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=len(closes))
    data = {"Close": closes}
    if adj_close is not None:
        data["Adj Close"] = adj_close
    return pd.DataFrame(data, index=dates)


def test_parse_date():
    assert vrp.parse_date("2026-12-18") == date(2026, 12, 18)


def test_output_paths_are_constructed_without_network(tmp_path):
    excluded, results = vrp.get_output_paths(tmp_path)
    assert excluded == tmp_path / "earnings_excluded.csv"
    assert results == tmp_path / "vrp_scan_results.csv"


def test_bs_price_put_call_parity_with_dividend_yield():
    S, K, T, r, q, sigma = 100.0, 95.0, 0.5, 0.04, 0.02, 0.25
    call = vrp.bs_price(S, K, T, r, sigma, "call", q)
    put = vrp.bs_price(S, K, T, r, sigma, "put", q)
    assert call - put == pytest.approx(S * np.exp(-q * T) - K * np.exp(-r * T), rel=1e-9)


def test_bs_price_invalid_inputs_return_nan_and_unknown_type_raises():
    assert np.isnan(vrp.bs_price(0, 100, 0.5, 0.04, 0.2))
    assert np.isnan(vrp.bs_price(100, 100, 0.5, 0.04, 0.0))
    with pytest.raises(ValueError):
        vrp.bs_price(100, 100, 0.5, 0.04, 0.2, "straddle")


def test_calc_iv_round_trip_with_dividend_yield():
    S, K, T, r, q, sigma = 100.0, 105.0, 30 / 365, 0.045, 0.03, 0.28
    price = vrp.bs_price(S, K, T, r, sigma, "call", q)
    assert vrp.calc_iv(price, S, K, T, r, "call", q) == pytest.approx(sigma, rel=1e-5)


def test_calc_iv_put_round_trip():
    S, K, T, r, q, sigma = 100.0, 95.0, 0.5, 0.04, 0.01, 0.32
    price = vrp.bs_price(S, K, T, r, sigma, "put", q)
    assert vrp.calc_iv(price, S, K, T, r, "put", q) == pytest.approx(sigma, rel=1e-5)


def test_calc_iv_rejects_below_intrinsic_and_bad_inputs():
    S, K, T = 100.0, 100.0, 0.25
    intrinsic = S - K * np.exp(-vrp.RISK_FREE_RATE * T)
    assert np.isnan(vrp.calc_iv(intrinsic * 0.5, S, K, T))
    assert np.isnan(vrp.calc_iv(0.0, S, K, T))
    assert np.isnan(vrp.calc_iv(1.0, -1.0, K, T))
    assert np.isnan(vrp.calc_iv(1.0, S, K, 0.0))
    with pytest.raises(ValueError):
        vrp.calc_iv(1.0, S, K, T, opt_type="straddle")


def test_get_next_earnings_date_found_skips_nat():
    today = vrp.market_today()
    future = today + timedelta(days=5)
    cal = {"Earnings Date": np.array([pd.NaT, future.strftime("%Y-%m-%d")], dtype=object)}
    tk = FakeTicker("TEST", calendar=cal)
    result = vrp.get_next_earnings_date("TEST", tk=tk)
    assert result.status == vrp.EarningsStatus.FOUND
    assert result.date == future


def test_get_next_earnings_date_calendar_and_table_fail(monkeypatch):
    monkeypatch.setattr(client_mod.time, "sleep", lambda _seconds: None)
    tk = FakeTicker(
        "TEST",
        calendar_exc=RuntimeError("calendar down"),
        earnings_dates_exc=RuntimeError("earnings down"),
    )
    result = vrp.get_next_earnings_date("TEST", tk=tk)
    assert result.status == vrp.EarningsStatus.FAILED
    assert result.date is None
    assert "calendar" in (result.reason or "")
    assert "earnings_dates" in (result.reason or "")


def test_get_next_earnings_date_table_failure_after_empty_calendar(monkeypatch):
    monkeypatch.setattr(client_mod.time, "sleep", lambda _seconds: None)
    tk = FakeTicker("TEST", calendar={}, earnings_dates_exc=RuntimeError("table down"))
    result = vrp.get_next_earnings_date("TEST", tk=tk)
    assert result.status == vrp.EarningsStatus.FAILED
    assert "earnings_dates" in (result.reason or "")


def test_get_next_earnings_date_not_found_when_lookup_succeeds():
    tk = FakeTicker("TEST", calendar={}, earnings_dates=pd.DataFrame())
    result = vrp.get_next_earnings_date("TEST", tk=tk)
    assert result.status == vrp.EarningsStatus.NOT_FOUND
    assert result.date is None
    assert result.reason is None


def test_get_next_earnings_date_retries_transient_failure(monkeypatch):
    monkeypatch.setattr(client_mod.time, "sleep", lambda _seconds: None)
    today = vrp.market_today()
    future = today + timedelta(days=10)

    class FlakyTicker(FakeTicker):
        def __init__(self):
            super().__init__("TEST")
            self.calendar_calls = 0

        @property
        def calendar(self):
            self.calendar_calls += 1
            if self.calendar_calls == 1:
                raise RuntimeError("temporary")
            return {"Earnings Date": future}

    tk = FlakyTicker()
    result = vrp.get_next_earnings_date("TEST", tk=tk)
    assert result.status == vrp.EarningsStatus.FOUND
    assert result.date == future
    assert tk.calendar_calls == 2


def test_iv30_all_below_30d_does_not_extrapolate(monkeypatch):
    today = vrp.market_today()
    exp28 = (today + timedelta(days=28)).strftime("%Y-%m-%d")
    exp20 = (today + timedelta(days=20)).strftime("%Y-%m-%d")
    chains = {
        exp28: FakeChain(_chain_df([[100, 0.30, 0, 0, 1]])),
        exp20: FakeChain(_chain_df([[100, 0.20, 0, 0, 1]])),
    }
    monkeypatch.setattr(
        client_mod,
        "new_ticker",
        lambda ticker: FakeTicker(ticker, chains=chains, options=[exp28, exp20]),
    )
    result = vrp.get_iv30_interp_and_nearest("TEST", 100.0, [(exp28, 28), (exp20, 20)])
    assert result.iv30 == pytest.approx(30.0)
    assert result.nearest == pytest.approx(30.0)
    assert result.dtes == "28"
    assert result.expiries == exp28


def test_iv30_interpolates_variance_for_bracketing_expiries(monkeypatch):
    today = vrp.market_today()
    exp20 = (today + timedelta(days=20)).strftime("%Y-%m-%d")
    exp40 = (today + timedelta(days=40)).strftime("%Y-%m-%d")
    chains = {
        exp20: FakeChain(_chain_df([[100, 0.20, 0, 0, 1]])),
        exp40: FakeChain(_chain_df([[100, 0.40, 0, 0, 1]])),
    }
    monkeypatch.setattr(
        client_mod,
        "new_ticker",
        lambda ticker: FakeTicker(ticker, chains=chains, options=[exp20, exp40]),
    )
    result = vrp.get_iv30_interp_and_nearest("TEST", 100.0, [(exp20, 20), (exp40, 40)])
    expected = np.sqrt((0.5 * 0.20**2 * 20 + 0.5 * 0.40**2 * 40) / 30) * 100
    assert result.iv30 == pytest.approx(expected)
    assert result.dtes == "20/40"


def test_iv30_exact_30dte(monkeypatch):
    today = vrp.market_today()
    exp = (today + timedelta(days=30)).strftime("%Y-%m-%d")
    chains = {exp: FakeChain(_chain_df([[100, 0.25, 0, 0, 1]]))}
    monkeypatch.setattr(
        client_mod,
        "new_ticker",
        lambda ticker: FakeTicker(ticker, chains=chains, options=[exp]),
    )
    result = vrp.get_iv30_interp_and_nearest("TEST", 100.0, [(exp, 30)])
    assert result.iv30 == pytest.approx(25.0)
    assert result.nearest == pytest.approx(25.0)
    assert result.dtes == "30"
    assert result.expiries == exp


def test_iv30_all_above_30d_does_not_extrapolate(monkeypatch):
    today = vrp.market_today()
    exp40 = (today + timedelta(days=40)).strftime("%Y-%m-%d")
    exp50 = (today + timedelta(days=50)).strftime("%Y-%m-%d")
    chains = {
        exp40: FakeChain(_chain_df([[100, 0.30, 0, 0, 1]])),
        exp50: FakeChain(_chain_df([[100, 0.50, 0, 0, 1]])),
    }
    monkeypatch.setattr(
        client_mod,
        "new_ticker",
        lambda ticker: FakeTicker(ticker, chains=chains, options=[exp40, exp50]),
    )
    result = vrp.get_iv30_interp_and_nearest("TEST", 100.0, [(exp40, 40), (exp50, 50)])
    assert result.iv30 == pytest.approx(30.0)
    assert result.nearest == pytest.approx(30.0)
    assert result.dtes == "40"
    assert result.expiries == exp40


def test_iv30_single_expiry_bad_returns_nan(monkeypatch):
    today = vrp.market_today()
    exp = (today + timedelta(days=30)).strftime("%Y-%m-%d")
    chains = {exp: FakeChain(_chain_df([[100, None, 0, 0, 0]]))}
    monkeypatch.setattr(
        client_mod,
        "new_ticker",
        lambda ticker: FakeTicker(ticker, chains=chains, options=[exp]),
    )
    result = vrp.get_iv30_interp_and_nearest("TEST", 100.0, [(exp, 30)])
    assert np.isnan(result.iv30)
    assert np.isnan(result.nearest)
    assert result.dtes == ""
    assert result.expiries == ""


def test_iv30_both_expiries_bad_returns_nan(monkeypatch):
    today = vrp.market_today()
    exp20 = (today + timedelta(days=20)).strftime("%Y-%m-%d")
    exp40 = (today + timedelta(days=40)).strftime("%Y-%m-%d")
    chains = {
        exp20: FakeChain(_chain_df([[100, None, 0, 0, 0]])),
        exp40: FakeChain(_chain_df([[100, None, 0, 0, 0]])),
    }
    monkeypatch.setattr(
        client_mod,
        "new_ticker",
        lambda ticker: FakeTicker(ticker, chains=chains, options=[exp20, exp40]),
    )
    result = vrp.get_iv30_interp_and_nearest("TEST", 100.0, [(exp20, 20), (exp40, 40)])
    assert np.isnan(result.iv30)
    assert result.expiries == ""


def test_iv_for_exp_mid_price_wins_over_stale_yfinance_iv(monkeypatch):
    today = vrp.market_today()
    exp = (today + timedelta(days=30)).strftime("%Y-%m-%d")
    tenor = 30 / 365
    mid = vrp.bs_price(100.0, 100.0, tenor, vrp.RISK_FREE_RATE, 0.25, "call")
    chains = {exp: FakeChain(_chain_df([[100, 0.60, mid - 0.05, mid + 0.05, mid]]))}
    monkeypatch.setattr(
        client_mod,
        "new_ticker",
        lambda ticker: FakeTicker(ticker, chains=chains, options=[exp]),
    )
    result = vrp.get_iv30_interp_and_nearest("TEST", 100.0, [(exp, 30)])
    assert result.iv30 == pytest.approx(25.0, abs=0.05)
    assert result.nearest == pytest.approx(25.0, abs=0.05)


def test_iv_for_exp_missing_mid_falls_back_to_yfinance_iv(monkeypatch):
    today = vrp.market_today()
    exp = (today + timedelta(days=30)).strftime("%Y-%m-%d")
    chains = {exp: FakeChain(_chain_df([[100, 0.30, 0, 0, 1]]))}
    monkeypatch.setattr(
        client_mod,
        "new_ticker",
        lambda ticker: FakeTicker(ticker, chains=chains, options=[exp]),
    )
    result = vrp.get_iv30_interp_and_nearest("TEST", 100.0, [(exp, 30)])
    assert result.iv30 == pytest.approx(30.0)


def test_expiry_iv_target_strike_selects_exact_contract_and_rejects_missing(monkeypatch):
    today = vrp.market_today()
    exp = (today + timedelta(days=30)).strftime("%Y-%m-%d")
    tenor = 30 / 365
    mid = vrp.bs_price(105.0, 100.0, tenor, vrp.RISK_FREE_RATE, 0.25, "call")
    chains = {
        exp: FakeChain(
            _chain_df(
                [
                    [95, 0.50, 0, 0, 1],
                    [100, 0.60, mid - 0.05, mid + 0.05, mid],
                    [105, 0.70, 0, 0, 1],
                ]
            )
        )
    }
    monkeypatch.setattr(
        client_mod,
        "new_ticker",
        lambda ticker: FakeTicker(ticker, chains=chains, options=[exp]),
    )
    exact = vrp.get_expiry_iv("TEST", exp, 105.0, target_strike=100.0)
    assert exact == pytest.approx(0.25, abs=0.01)
    assert np.isnan(vrp.get_expiry_iv("TEST", exp, 105.0, target_strike=110.0))


def test_iv30_one_bad_expiry_still_uses_other(monkeypatch):
    today = vrp.market_today()
    exp20 = (today + timedelta(days=20)).strftime("%Y-%m-%d")
    exp40 = (today + timedelta(days=40)).strftime("%Y-%m-%d")
    chains = {
        exp20: FakeChain(_chain_df([[100, 0.20, 0, 0, 1]])),
        exp40: FakeChain(_chain_df([[100, 0.40, 0, 0, 1]])),
    }
    monkeypatch.setattr(
        client_mod,
        "new_ticker",
        lambda ticker: FakeTicker(
            ticker,
            chains=chains,
            options=[exp20, exp40],
            chain_exc={exp20: RuntimeError("chain down")},
        ),
    )
    result = vrp.get_iv30_interp_and_nearest("TEST", 100.0, [(exp20, 20), (exp40, 40)])
    assert result.iv30 == pytest.approx(40.0)
    assert result.nearest == pytest.approx(40.0)
    assert result.dtes == "40"
    assert result.expiries == exp40


def test_iv_for_exp_rejects_crossed_quotes(monkeypatch):
    today = vrp.market_today()
    exp = (today + timedelta(days=30)).strftime("%Y-%m-%d")
    chains = {exp: FakeChain(_chain_df([[100, None, 2.0, 1.0, 1.5]]))}
    monkeypatch.setattr(
        client_mod,
        "new_ticker",
        lambda ticker: FakeTicker(ticker, chains=chains, options=[exp]),
    )
    result = vrp.get_iv30_interp_and_nearest("TEST", 100.0, [(exp, 30)])
    assert np.isnan(result.iv30)


def test_iv_for_exp_rejects_too_wide_spread_without_fallback(monkeypatch):
    today = vrp.market_today()
    exp = (today + timedelta(days=30)).strftime("%Y-%m-%d")
    chains = {exp: FakeChain(_chain_df([[100, None, 1.0, 3.0, 2.0]]))}
    monkeypatch.setattr(
        client_mod,
        "new_ticker",
        lambda ticker: FakeTicker(ticker, chains=chains, options=[exp]),
    )
    result = vrp.get_iv30_interp_and_nearest("TEST", 100.0, [(exp, 30)])
    assert np.isnan(result.iv30)


def test_atm_contract_fallback_keeps_real_dte(monkeypatch):
    today = vrp.market_today()
    exp = (today + timedelta(days=5)).strftime("%Y-%m-%d")
    chains = {exp: FakeChain(_chain_df([[100, 0.3, 1, 1, 1]]))}
    monkeypatch.setattr(
        client_mod,
        "new_ticker",
        lambda ticker: FakeTicker(ticker, chains=chains, options=[exp]),
    )
    cinfo = vrp.get_atm_contract_info("TEST", 100.0)
    assert cinfo is not None
    assert cinfo.candidates == [(exp, 5)]


def test_alt_option_ticker_for_class_shares(monkeypatch):
    today = vrp.market_today()
    exp = (today + timedelta(days=30)).strftime("%Y-%m-%d")
    chains = {exp: FakeChain(_chain_df([[100, 0.3, 1, 1, 1]]))}
    monkeypatch.setattr(
        client_mod,
        "new_ticker",
        lambda ticker: FakeTicker(ticker, chains=chains, options=[exp]),
    )
    cinfo = vrp.get_atm_contract_info("BRK-B", 100.0)
    assert cinfo is not None
    assert cinfo.occ.startswith("BRK-B")
    assert cinfo.alt_tickers[0].startswith("BRK.B")


def test_get_hv_and_price_normal_history_uses_adj_close_for_returns():
    n = 45
    raw = [100.0 + i * 0.2 for i in range(n)]
    adj = [100.0 + (i % 2) * 0.1 for i in range(n)]
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    df = pd.DataFrame({"Close": raw, "Adj Close": adj}, index=dates)
    tk = FakeTicker("TEST", history_df=df)
    result = vrp.get_hv_and_price("TEST", tk=tk)
    assert result.price == pytest.approx(raw[-1])
    log_ret = np.log(pd.Series(adj) / pd.Series(adj).shift(1)).replace([np.inf, -np.inf], np.nan).dropna()
    expected_hv30 = float(log_ret.tail(30).std() * np.sqrt(252) * 100)
    assert result.hv30 == pytest.approx(expected_hv30)
    assert result.hv10 > 0
    assert result.hv20 > 0


def test_get_hv_and_price_insufficient_history_returns_nan():
    df = _make_history([100.0] * 10, [100.0] * 10)
    tk = FakeTicker("TEST", history_df=df)
    result = vrp.get_hv_and_price("TEST", tk=tk)
    assert np.isnan(result.price)
    assert np.isnan(result.hv10)
    assert np.isnan(result.hv20)
    assert np.isnan(result.hv30)
    assert result.history.empty


def test_get_hv_and_price_history_exception_returns_nan_result():
    tk = FakeTicker("TEST", history_exc=RuntimeError("history down"))
    result = vrp.get_hv_and_price("TEST", tk=tk)
    assert np.isnan(result.price)
    assert np.isnan(result.hv10)
    assert np.isnan(result.hv20)
    assert np.isnan(result.hv30)
    assert result.history.empty


def test_get_hv_and_price_zero_and_nan_closes_do_not_produce_inf():
    n = 45
    closes = [100.0 + np.sin(i) for i in range(n)]
    closes[5] = 0.0
    closes[6] = np.nan
    df = _make_history(closes, closes)
    tk = FakeTicker("TEST", history_df=df)
    result = vrp.get_hv_and_price("TEST", tk=tk)
    assert not np.isinf(result.hv10)
    assert not np.isinf(result.hv20)
    assert not np.isinf(result.hv30)
    assert np.isfinite(result.price)


def test_get_dividend_yield_trailing_window_tz_aware():
    now = pd.Timestamp.now(tz="UTC")
    index = pd.DatetimeIndex([now - pd.Timedelta(days=400), now - pd.Timedelta(days=100), now - pd.Timedelta(days=10)])
    divs = pd.Series([1.0, 2.0, 0.5], index=index)
    tk = FakeTicker("TEST", dividends=divs)
    assert vrp.get_dividend_yield("TEST", 100.0, tk=tk) == pytest.approx(0.025)


def test_get_dividend_yield_trailing_window_tz_naive():
    now = pd.Timestamp.now()
    index = pd.DatetimeIndex([now - pd.Timedelta(days=400), now - pd.Timedelta(days=100), now - pd.Timedelta(days=10)])
    divs = pd.Series([1.0, 2.0, 0.5], index=index)
    tk = FakeTicker("TEST", dividends=divs)
    assert vrp.get_dividend_yield("TEST", 50.0, tk=tk) == pytest.approx(0.05)


def test_get_dividend_yield_empty_and_failure_return_zero():
    tk_empty = FakeTicker("TEST", dividends=pd.Series(dtype=float, index=pd.DatetimeIndex([])))
    assert vrp.get_dividend_yield("TEST", 100.0, tk=tk_empty) == 0.0
    tk_broken = FakeTicker("TEST", dividends_exc=RuntimeError("dividends down"))
    assert vrp.get_dividend_yield("TEST", 100.0, tk=tk_broken) == 0.0
    assert vrp.get_dividend_yield("TEST", 0.0, tk=tk_empty) == 0.0


def _make_iv_rank_inputs(sigmas, strike=100.0, exp_days=30, volume=10):
    today = vrp.market_today()
    exp_date = today + timedelta(days=exp_days)
    exp_str = exp_date.isoformat()
    dates = pd.bdate_range(end=pd.Timestamp(today - timedelta(days=1)), periods=len(sigmas))
    underlying = pd.DataFrame({"Close": [100.0] * len(dates)}, index=dates)
    prices = []
    volumes = []
    for idx, sigma in zip(dates, sigmas, strict=True):
        tenor = (exp_date - idx.date()).days / 365.0
        prices.append(vrp.bs_price(100.0, strike, tenor, vrp.RISK_FREE_RATE, float(sigma), "call"))
        volumes.append(volume)
    option_hist = pd.DataFrame({"Close": prices, "Volume": volumes}, index=dates)
    cinfo = vrp.ContractInfo(
        exp_str=exp_str,
        strike=strike,
        occ="TEST260101C00100000",
        alt_tickers=[],
        candidates=[(exp_str, exp_days)],
    )
    return underlying, option_hist, cinfo


def _install_iv_rank_option_history(monkeypatch, option_hist):
    monkeypatch.setattr(
        client_mod,
        "new_ticker",
        lambda ticker: FakeTicker(ticker, history_df=option_hist),
    )


def test_get_iv_rank_monotonic_history_percent_units(monkeypatch):
    sigmas = np.linspace(0.15, 0.45, 30)
    underlying, option_hist, cinfo = _make_iv_rank_inputs(sigmas)
    _install_iv_rank_option_history(monkeypatch, option_hist)
    result = vrp.get_iv_rank("TEST", 30.0, underlying, cinfo)
    assert result.low == pytest.approx(15.0, abs=0.5)
    assert result.high == pytest.approx(45.0, abs=0.5)
    assert result.low > 1.0
    assert result.rank == pytest.approx(50.0, abs=5.0)
    assert result.percentile == pytest.approx(50.0, abs=10.0)
    assert result.n_points == 30


def test_get_iv_rank_constant_history_returns_defined_fallback(monkeypatch):
    sigmas = np.full(30, 0.25)
    underlying, option_hist, cinfo = _make_iv_rank_inputs(sigmas)
    _install_iv_rank_option_history(monkeypatch, option_hist)
    result = vrp.get_iv_rank("TEST", 25.0, underlying, cinfo)
    assert result.low == pytest.approx(25.0, abs=0.5)
    assert result.high == pytest.approx(25.0, abs=0.5)
    assert result.rank == 0.0
    assert result.percentile == 50.0
    assert result.n_points == 30


def test_get_iv_rank_too_few_observations_returns_nan(monkeypatch):
    sigmas = np.linspace(0.15, 0.45, 10)
    underlying, option_hist, cinfo = _make_iv_rank_inputs(sigmas)
    _install_iv_rank_option_history(monkeypatch, option_hist)
    result = vrp.get_iv_rank("TEST", 30.0, underlying, cinfo)
    assert np.isnan(result.rank)
    assert np.isnan(result.low)
    assert result.n_points == 10


def test_get_iv_rank_filters_zero_volume_observations(monkeypatch):
    sigmas = np.linspace(0.15, 0.45, 30)
    underlying, option_hist, cinfo = _make_iv_rank_inputs(sigmas, volume=0)
    _install_iv_rank_option_history(monkeypatch, option_hist)
    result = vrp.get_iv_rank("TEST", 30.0, underlying, cinfo)
    assert np.isnan(result.rank)
    assert result.n_points == 0


def test_get_iv_rank_current_iv_outside_history_clips(monkeypatch):
    sigmas = np.linspace(0.15, 0.45, 30)
    underlying, option_hist, cinfo = _make_iv_rank_inputs(sigmas)
    _install_iv_rank_option_history(monkeypatch, option_hist)
    low_result = vrp.get_iv_rank("TEST", 5.0, underlying, cinfo)
    assert low_result.rank == 0.0
    assert low_result.percentile == 0.0
    high_result = vrp.get_iv_rank("TEST", 80.0, underlying, cinfo)
    assert high_result.rank == 100.0
    assert high_result.percentile == 100.0


def test_get_iv_rank_filters_out_of_bounds_historical_iv(monkeypatch):
    sigmas = np.linspace(0.15, 0.45, 30)
    underlying, option_hist, cinfo = _make_iv_rank_inputs(sigmas)
    _install_iv_rank_option_history(monkeypatch, option_hist)
    baseline = vrp.get_iv_rank("TEST", 30.0, underlying, cinfo)
    option_hist.loc[option_hist.index[15], "Close"] = 40.0
    result = vrp.get_iv_rank("TEST", 30.0, underlying, cinfo)
    assert result.low == pytest.approx(baseline.low, abs=0.5)
    assert result.high == pytest.approx(baseline.high, abs=0.5)
    assert result.rank == pytest.approx(baseline.rank, abs=1.0)
    assert result.n_points == baseline.n_points - 1


def test_get_iv_rank_falls_back_to_alt_option_ticker(monkeypatch):
    sigmas = np.linspace(0.15, 0.45, 30)
    underlying, option_hist, cinfo = _make_iv_rank_inputs(sigmas)
    cinfo = vrp.ContractInfo(
        exp_str=cinfo.exp_str,
        strike=cinfo.strike,
        occ="PRIMARY",
        alt_tickers=["ALT"],
        candidates=cinfo.candidates,
    )

    def factory(ticker):
        if ticker == "ALT":
            return FakeTicker(ticker, history_df=option_hist)
        return FakeTicker(ticker, history_df=pd.DataFrame())

    monkeypatch.setattr(client_mod, "new_ticker", factory)
    result = vrp.get_iv_rank("TEST", 30.0, underlying, cinfo)
    assert result.n_points == 30
    assert np.isfinite(result.rank)


def _install_successful_scan(monkeypatch):
    today = vrp.market_today()
    hv = vrp.HVResult(
        hv10=12.0,
        hv20=18.0,
        hv30=20.0,
        price=100.0,
        history=pd.DataFrame({"Close": [100.0]}),
    )
    cinfo = vrp.ContractInfo(
        exp_str=(today + timedelta(days=28)).isoformat(),
        strike=100.0,
        occ="AAPLOCC",
        alt_tickers=[],
        candidates=[((today + timedelta(days=28)).isoformat(), 28)],
    )
    iv30 = vrp.IV30Result(iv30=30.0, nearest=29.0, dtes="28", expiries=cinfo.exp_str)
    rank = vrp.IVRankResult(rank=40.0, low=15.0, high=45.0, percentile=55.0, n_points=30)
    monkeypatch.setattr(client_mod, "new_ticker", lambda symbol: object())
    monkeypatch.setattr(
        earnings_mod,
        "get_next_earnings_date",
        lambda symbol, tk=None: vrp.EarningsLookupResult(vrp.EarningsStatus.NOT_FOUND),
    )
    monkeypatch.setattr(underlying_mod, "get_hv_and_price", lambda symbol, tk=None: hv)
    monkeypatch.setattr(
        options_mod,
        "get_atm_contract_info",
        lambda symbol, last_price, tk=None, chain_cache=None: cinfo,
    )
    monkeypatch.setattr(underlying_mod, "get_dividend_yield", lambda symbol, last_price, tk=None: 0.01)
    monkeypatch.setattr(
        iv30_mod,
        "get_iv30_interp_and_nearest",
        lambda symbol, last_price, candidates, q=0.0, tk=None, chain_cache=None: iv30,
    )
    monkeypatch.setattr(
        options_mod,
        "get_expiry_iv",
        lambda symbol, exp, last_price, q=0.0, tk=None, chain_cache=None, target_strike=None: 0.28,
    )
    monkeypatch.setattr(
        iv_rank_mod,
        "get_iv_rank",
        lambda symbol, current_iv, hist_1y, contract_info, q=0.0: rank,
    )
    return hv, cinfo, iv30, rank


def test_main_happy_path_writes_both_csvs(tmp_path, monkeypatch):
    _install_successful_scan(monkeypatch)
    vrp.main(["--output-dir", str(tmp_path), "--symbols", "AAPL", "--sleep", "0"])
    excluded_path, results_path = vrp.get_output_paths(tmp_path)
    assert excluded_path.exists()
    assert results_path.exists()
    excluded = pd.read_csv(excluded_path)
    assert list(excluded.columns) == vrp.EXCLUDED_COLUMNS
    assert excluded.empty
    results = pd.read_csv(results_path)
    assert results.loc[0, "Ticker"] == "AAPL"
    assert results.loc[0, "IV_low_hist"] == pytest.approx(15.0)
    assert results.loc[0, "IV_high_hist"] == pytest.approx(45.0)
    assert results.loc[0, "IV_Rank_N"] == 30
    assert results.loc[0, "VRP_30"] == pytest.approx(1.5)
    assert results.loc[0, "Prem30"] == pytest.approx(10.0)
    assert "Scan_Timestamp" in results.columns
    assert "Data_Source" in results.columns


def test_main_uses_fixed_contract_iv_for_iv_rank(tmp_path, monkeypatch):
    _, cinfo, _, rank = _install_successful_scan(monkeypatch)
    captured = {}

    def fake_expiry_iv(symbol, exp, last_price, q=0.0, tk=None, chain_cache=None, target_strike=None):
        captured["target_strike"] = target_strike
        return 0.28

    def fake_rank(symbol, current_iv, hist_1y, contract_info, q=0.0):
        captured["current_iv"] = current_iv
        return rank

    monkeypatch.setattr(options_mod, "get_expiry_iv", fake_expiry_iv)
    monkeypatch.setattr(iv_rank_mod, "get_iv_rank", fake_rank)
    vrp.main(["--output-dir", str(tmp_path), "--symbols", "AAPL", "--sleep", "0"])
    assert captured["target_strike"] == cinfo.strike
    assert captured["current_iv"] == pytest.approx(28.0)


def test_main_missing_price_is_skipped(tmp_path, monkeypatch, capsys):
    _install_successful_scan(monkeypatch)
    no_price = vrp.HVResult(10.0, 10.0, 10.0, 0.0, pd.DataFrame({"Close": [0.0]}))
    monkeypatch.setattr(underlying_mod, "get_hv_and_price", lambda symbol, tk=None: no_price)
    vrp.main(["--output-dir", str(tmp_path), "--symbols", "AAPL", "--sleep", "0"])
    _, results_path = vrp.get_output_paths(tmp_path)
    assert pd.read_csv(results_path).empty
    output = capsys.readouterr().out
    assert "NO PRICE" in output
    assert "no_price=1" in output


def test_main_earnings_inside_window_is_excluded_with_reason(tmp_path, monkeypatch):
    _install_successful_scan(monkeypatch)
    earnings_date = vrp.market_today() + timedelta(days=5)
    monkeypatch.setattr(
        earnings_mod,
        "get_next_earnings_date",
        lambda symbol, tk=None: vrp.EarningsLookupResult(vrp.EarningsStatus.FOUND, date=earnings_date),
    )
    vrp.main(["--output-dir", str(tmp_path), "--symbols", "AAPL", "--sleep", "0"])
    excluded_path, results_path = vrp.get_output_paths(tmp_path)
    results = pd.read_csv(results_path)
    assert results.empty
    assert list(results.columns) == vrp.RESULT_COLUMNS
    excluded = pd.read_csv(excluded_path)
    assert excluded.loc[0, "Ticker"] == "AAPL"
    assert excluded.loc[0, "Reason"] == "earnings"
    assert excluded.loc[0, "Days_To_Earnings"] == 5
    assert excluded.loc[0, "Lookup_Error"] in ("", np.nan) or pd.isna(excluded.loc[0, "Lookup_Error"])


def test_main_earnings_outside_window_is_included(tmp_path, monkeypatch):
    _install_successful_scan(monkeypatch)
    earnings_date = vrp.market_today() + timedelta(days=60)
    monkeypatch.setattr(
        earnings_mod,
        "get_next_earnings_date",
        lambda symbol, tk=None: vrp.EarningsLookupResult(vrp.EarningsStatus.FOUND, date=earnings_date),
    )
    vrp.main(["--output-dir", str(tmp_path), "--symbols", "AAPL", "--sleep", "0"])
    _, results_path = vrp.get_output_paths(tmp_path)
    results = pd.read_csv(results_path)
    assert results.loc[0, "Ticker"] == "AAPL"
    assert results.loc[0, "Next_Earnings"] == earnings_date.isoformat()


def test_main_lookup_failure_excluded_by_default_with_reason(tmp_path, monkeypatch):
    _install_successful_scan(monkeypatch)
    monkeypatch.setattr(
        earnings_mod,
        "get_next_earnings_date",
        lambda symbol, tk=None: vrp.EarningsLookupResult(
            vrp.EarningsStatus.FAILED,
            reason="calendar down",
        ),
    )
    vrp.main(["--output-dir", str(tmp_path), "--symbols", "AAPL", "--sleep", "0"])
    excluded_path, results_path = vrp.get_output_paths(tmp_path)
    results = pd.read_csv(results_path)
    assert results.empty
    assert list(results.columns) == vrp.RESULT_COLUMNS
    excluded = pd.read_csv(excluded_path)
    assert excluded.loc[0, "Reason"] == "lookup_failed"
    assert excluded.loc[0, "Lookup_Error"] == "calendar down"


def test_main_lookup_failure_policy_can_include(tmp_path, monkeypatch):
    _install_successful_scan(monkeypatch)
    monkeypatch.setattr(
        earnings_mod,
        "get_next_earnings_date",
        lambda symbol, tk=None: vrp.EarningsLookupResult(
            vrp.EarningsStatus.FAILED,
            reason="calendar down",
        ),
    )
    vrp.main(
        [
            "--output-dir",
            str(tmp_path),
            "--symbols",
            "AAPL",
            "--sleep",
            "0",
            "--earnings-failure-policy",
            "include",
        ]
    )
    excluded_path, results_path = vrp.get_output_paths(tmp_path)
    assert results_path.exists()
    results = pd.read_csv(results_path)
    assert results.loc[0, "Ticker"] == "AAPL"
    excluded = pd.read_csv(excluded_path)
    assert excluded.empty


def test_main_no_data_path_writes_both_csvs(tmp_path, monkeypatch, capsys):
    _install_successful_scan(monkeypatch)
    empty_hv = vrp.HVResult(np.nan, np.nan, np.nan, np.nan, pd.DataFrame())
    monkeypatch.setattr(underlying_mod, "get_hv_and_price", lambda symbol, tk=None: empty_hv)
    vrp.main(["--output-dir", str(tmp_path), "--symbols", "AAPL", "--sleep", "0"])
    excluded_path, results_path = vrp.get_output_paths(tmp_path)
    assert excluded_path.exists()
    assert results_path.exists()
    results = pd.read_csv(results_path)
    assert results.empty
    assert list(results.columns) == vrp.RESULT_COLUMNS
    assert "No data" in capsys.readouterr().out


def test_main_invalid_hv_is_skipped(tmp_path, monkeypatch, capsys):
    _install_successful_scan(monkeypatch)
    bad_hv = vrp.HVResult(10.0, 10.0, np.nan, 100.0, pd.DataFrame({"Close": [100.0]}))
    monkeypatch.setattr(underlying_mod, "get_hv_and_price", lambda symbol, tk=None: bad_hv)
    vrp.main(["--output-dir", str(tmp_path), "--symbols", "AAPL", "--sleep", "0"])
    excluded_path, results_path = vrp.get_output_paths(tmp_path)
    assert results_path.exists()
    assert pd.read_csv(results_path).empty
    assert excluded_path.exists()
    output = capsys.readouterr().out
    assert "INVALID HV" in output
    assert "invalid_hv=1" in output


def test_main_single_symbol_error_does_not_abort_scan(tmp_path, monkeypatch, capsys):
    hv, _, _, _ = _install_successful_scan(monkeypatch)

    def hv_for(symbol, tk=None):
        if symbol == "BAD":
            raise RuntimeError("boom")
        return hv

    monkeypatch.setattr(underlying_mod, "get_hv_and_price", hv_for)
    vrp.main(["--output-dir", str(tmp_path), "--symbols", "BAD,AAPL", "--sleep", "0"])
    _, results_path = vrp.get_output_paths(tmp_path)
    results = pd.read_csv(results_path)
    assert list(results["Ticker"]) == ["AAPL"]
    assert "BAD: ERROR" in capsys.readouterr().out


def test_main_dry_run_creates_no_files(tmp_path, monkeypatch, capsys):
    _install_successful_scan(monkeypatch)
    vrp.main(["--output-dir", str(tmp_path), "--symbols", "AAPL", "--dry-run"])
    excluded_path, results_path = vrp.get_output_paths(tmp_path)
    assert not excluded_path.exists()
    assert not results_path.exists()
    output = capsys.readouterr().out
    assert "Dry run" in output
    assert "AAPL" in output


def test_cli_module_main_entrypoint_writes_csvs(tmp_path, monkeypatch):
    _install_successful_scan(monkeypatch)
    cli_mod.main(["--output-dir", str(tmp_path), "--symbols", "AAPL", "--sleep", "0"])
    _, results_path = vrp.get_output_paths(tmp_path)
    results = pd.read_csv(results_path)
    assert list(results["Ticker"]) == ["AAPL"]
