"""CSV output and console summaries for scan results."""

from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from .config import EARNINGS_WINDOW_DAYS, EXCLUDED_COLUMNS, RESULT_COLUMNS, VRP_THRESHOLD


def get_output_paths(output_dir: Path | str) -> tuple[Path, Path]:
    """Return (earnings_excluded_csv, scan_results_csv) for an output directory."""
    directory = Path(output_dir).expanduser()
    return directory / "earnings_excluded.csv", directory / "vrp_scan_results.csv"


def write_excluded_csv(output_dir: Path, excluded: list[dict[str, Any]]) -> Path:
    """Write excluded symbols and announce the output when non-empty."""
    excluded_path, _ = get_output_paths(output_dir)
    excluded_df = pd.DataFrame(excluded, columns=EXCLUDED_COLUMNS)
    excluded_df.to_csv(excluded_path, index=False)
    if excluded:
        print(f"\nExcluded {len(excluded)} symbols -> {excluded_path}")
    return excluded_path


def print_skip_summary(skip_counts: Counter[str]) -> None:
    """Print sorted skip counts when any symbols were skipped or failed."""
    if skip_counts:
        summary = ", ".join(f"{key}={value}" for key, value in sorted(skip_counts.items()))
        print(f"Skipped summary: {summary}")


def write_results_csv(output_dir: Path, results: list[dict[str, Any]]) -> Path:
    """Write scan results and print the VRP screen table."""
    _, results_path = get_output_paths(output_dir)
    if not results:
        pd.DataFrame(columns=RESULT_COLUMNS).to_csv(results_path, index=False)
        print("No data")
        return results_path
    df = pd.DataFrame(results, columns=RESULT_COLUMNS)
    df.to_csv(results_path, index=False)
    print(f"\nSaved {len(df)} scanned symbols -> {results_path}")
    df_vrp = df[df["VRP_30"] > VRP_THRESHOLD].sort_values("VRP_30", ascending=False)
    print(f"\n=== VRP_30 > {VRP_THRESHOLD} (Schwab matched, no earnings in next {EARNINGS_WINDOW_DAYS} days) ===")
    print(df_vrp.to_string(index=False))
    return results_path


def write_scan_outputs(
    output_dir: Path,
    results: list[dict[str, Any]],
    excluded: list[dict[str, Any]],
    skip_counts: Counter[str],
) -> None:
    """Persist and print all scan outputs in the established order."""
    write_excluded_csv(output_dir, excluded)
    print_skip_summary(skip_counts)
    write_results_csv(output_dir, results)
