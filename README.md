# options-trading-plan

Evidence-first, VRP-aware covered options screening pipeline.

Scans a tier-1 universe of US stocks and index ETFs, filters out names with
earnings inside the exclusion window, and reports:

- Realized volatility (HV10/HV20/HV30)
- Interpolated and nearest-expiry 30-day implied volatility (IV30)
- Volatility risk premium (`IV30 / HV30` and `IV30 - HV30`)
- Historical IV rank and percentile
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
python src/vrp_scanner.py
```

Or, after installing:

```bash
vrp-scanner
```

The scan writes two CSV files to the repository root:

- `vrp_scan_results.csv` — all successfully scanned symbols
- `earnings_excluded.csv` — symbols skipped due to upcoming earnings

Configuration constants (`TIER1_STOCKS`, `TIER1_INDEX`,
`EARNINGS_WINDOW_DAYS`, `EXCLUDE_UNKNOWN_EARNINGS`, `VRP_THRESHOLD`) live at
the top of `src/vrp_scanner.py`.

## Development

```bash
pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest
```

## License

AGPL-3.0-or-later. See [LICENSE](LICENSE).

This software is for research and educational purposes only and is not
financial advice.
