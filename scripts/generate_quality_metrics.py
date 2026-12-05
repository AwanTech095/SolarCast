"""Generate Prometheus metrics from the historical hourly quality flags."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def quality_metrics(data: pd.DataFrame) -> str:
    """Render recorded flag counts for one site without changing missing values."""
    required = {"site_id", "interval_start_utc", "quality_flag"}
    if not required.issubset(data.columns) or data.empty:
        raise ValueError("Hourly file is empty or missing required columns")
    sites = data["site_id"].dropna().astype(str).unique()
    times = pd.to_datetime(data["interval_start_utc"], utc=True, errors="raise")
    if len(sites) != 1 or not sites[0].isdigit() or data["site_id"].isna().any():
        raise ValueError("Expected one numeric site identifier")
    if times.isna().any() or times.duplicated().any() or data["quality_flag"].isna().any():
        raise ValueError("Invalid or duplicated timestamps or missing quality flags")
    counts = data["quality_flag"].astype(str).value_counts().sort_index()
    if not all(flag.replace("_", "").isalpha() and flag.isupper() for flag in counts.index):
        raise ValueError("Unexpected quality flag")
    lines = [
        "# HELP solarcast_historical_quality_hours Recorded historical hours by quality flag.",
        "# TYPE solarcast_historical_quality_hours gauge",
    ]
    lines.extend(
        f'solarcast_historical_quality_hours{{site_id="{sites[0]}",flag="{flag}"}} {count}'
        for flag, count in counts.items()
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Write metrics for a local Prometheus scrape from a historical artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path("data/processed/hourly.parquet")
    )
    parser.add_argument("--output", type=Path, default=Path("tmp/historical-quality/metrics"))
    args = parser.parse_args()
    result = quality_metrics(pd.read_parquet(args.source))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_name(args.output.name + ".tmp")
    temp.write_bytes(result.encode("utf-8"))
    temp.replace(args.output)
    print(f"Wrote historical quality metrics to {args.output}")


if __name__ == "__main__":
    main()
