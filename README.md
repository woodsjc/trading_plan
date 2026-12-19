# options-trading-plan

Evidence-first, VRP-aware covered options screening pipeline.

Scans a tier-1 universe of US stocks and index ETFs, filters out names with
earnings inside the exclusion window, and reports:

- Realized volatility (HV10/HV20/HV30)
- Interpolated and nearest-expiry 30-day implied volatility (IV30)
- Volatility risk premium (`IV30 / HV30` and `IV30 - HV30`)
- Historical IV rank and percentile (fixed-contract approximation; see Limitations)
- Trailing dividend yield used in the Black-Scholes IV calculation

## Requirements

- Python 3.14+
- Dependencies are declared in `pyproject.toml`. Install the optional `curl`
  extra for browser-impersonating HTTP sessions with `curl_cffi`:

```bash
pip install -e ".[curl]"
```

## Usage

Run directly from the repository:

```bash
PYTHONPATH=src python -m vrp_scanner
```

Or, after installing:

```bash
vrp-scanner
```

By default, the scan writes two CSV files to the current working directory:

- `vrp_scan_results.csv` — all successfully scanned symbols
- `earnings_excluded.csv` — symbols skipped due to upcoming earnings or a
  failed earnings lookup, with a `Reason` and `Lookup_Error`

Use `--output-dir` to choose another location, `--symbols` for a small smoke
run, `--sleep` to tune API pacing, and `--dry-run` to only print configuration:

```bash
vrp-scanner --output-dir /tmp/vrp-scan --symbols AAPL,SPY --sleep 0.5
```

Configuration constants (`TIER1_STOCKS`, `TIER1_INDEX`,
`EARNINGS_WINDOW_DAYS`, `EARNINGS_LOOKUP_FAILURE_POLICY`, `VRP_THRESHOLD`,
`RISK_FREE_RATE`, and the IV/DTE bounds) live in
`src/vrp_scanner/config.py`. The package is organized into focused modules for
pricing, market data, options, IV metrics, screening, reporting, and the CLI.

Earnings lookup failures are excluded by default (fail closed). Override the
default for a run with `--earnings-failure-policy include`. A successful lookup
with no upcoming earnings date is distinct from a lookup failure and is kept.

## Development

```bash
pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest
```

Ruff is the documented formatter and linter; Black is not used.

## Limitations

- yfinance is an unofficial data source and can change, rate-limit, or return
  incomplete/stale data.
- Historical option-chain data from yfinance is limited, and option contract
  history may have zero-volume or missing observations.
- IV rank/percentile is approximated from one fixed-strike, fixed-expiry call
  contract: the current IV and the historical IV series both use that same
  contract's strike and expiry. Its lookback is the contract's listing history,
  not a true 52-week history, and DTE/moneyness vary across the historical
  observations. `IV_Rank_N` reports the number of usable observations, and
  `IV_Rank_Expiry`/`IV_Rank_Strike` identify the contract.
- The risk-free rate is fixed at `RISK_FREE_RATE` (4.5% by default), and the
  current trailing dividend yield is applied across historical IV calculations.
- This software is for research and educational purposes only and is not
  financial advice.

## License

AGPL-3.0-or-later. See [LICENSE](LICENSE).
