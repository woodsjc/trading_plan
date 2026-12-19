"""Command-line interface for the VRP scanner."""

import argparse
import logging
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from . import reporting, screening, utils
from .config import (
    ALL_SYMBOLS,
    DEFAULT_SLEEP_SECONDS,
    EARNINGS_LOOKUP_FAILURE_POLICY,
    MARKET_TZ,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan symbols for VRP and IV metrics.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for output CSV files (default: current directory).",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=DEFAULT_SLEEP_SECONDS,
        help=f"Seconds to pause between symbols (default: {DEFAULT_SLEEP_SECONDS}).",
    )
    parser.add_argument(
        "--symbols",
        type=str,
        default=None,
        help="Comma-separated symbols to scan instead of the built-in universe.",
    )
    parser.add_argument(
        "--earnings-failure-policy",
        choices=("exclude", "include"),
        default=EARNINGS_LOOKUP_FAILURE_POLICY,
        help="Behavior when earnings lookup fails (default: exclude).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print configuration and exit.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the scan, write output CSVs, and print the VRP screen."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    output_dir = Path.cwd() if args.output_dir is None else Path(args.output_dir).expanduser()
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()] if args.symbols else list(ALL_SYMBOLS)
    today = utils.market_today()
    if args.dry_run:
        print(
            f"Dry run: {len(symbols)} symbols, output_dir={output_dir}, "
            f"earnings_failure_policy={args.earnings_failure_policy}, sleep={args.sleep}"
        )
        print("Symbols: " + ", ".join(symbols))
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    sleep_seconds = max(0.0, float(args.sleep))
    scan_timestamp = datetime.now(MARKET_TZ).isoformat(timespec="seconds")
    scan_results = screening.run_scan(
        symbols,
        sleep_seconds=sleep_seconds,
        earnings_failure_policy=args.earnings_failure_policy,
        today=today,
        scan_timestamp=scan_timestamp,
    )
    reporting.write_scan_outputs(
        output_dir,
        scan_results.results,
        scan_results.excluded,
        scan_results.skip_counts,
    )


if __name__ == "__main__":
    main()
