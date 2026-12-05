"""Populate a Grafana text panel with a reproducible historical validation sample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def build_panel(records: pd.DataFrame, date: str) -> dict:
    """Return a labeled table of valid daylight validation-fold records for a UTC date."""
    data = records.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True, errors="raise")
    data = data[(data["quality_flag"] == "VALID") & data["is_daylight"].eq(True)]  # noqa: E712
    sample = data[data["timestamp"].dt.strftime("%Y-%m-%d").eq(date)].sort_values("timestamp")
    if sample.empty or sample["timestamp"].duplicated().any():
        raise ValueError("Date has no valid daylight records or contains duplicate hours")
    if sample[["forecast", "actual"]].isna().any().any():
        raise ValueError("Historical forecast or actual values are missing")
    lines = [
        "Historical validation folds for site 2107; UTC hours. These are not live forecasts "
        "or predictions from the currently deployed model. Weather availability uses an "
        "unverified two-hour assumption. Values are kWh.",
        "",
        "| Hour (UTC) | Forecast | Actual | Actual − forecast |",
        "|:--|--:|--:|--:|",
    ]
    for row in sample.itertuples():
        lines.append(
            f"| {row.timestamp:%Y-%m-%d %H:%M} | {row.forecast:.2f} | "
            f"{row.actual:.2f} | {row.actual - row.forecast:.2f} |"
        )
    mae = (sample["actual"] - sample["forecast"]).abs().mean()
    lines.extend(["", f"Sample daylight MAE: **{mae:.2f} kWh** ({len(sample)} hours)."])
    return {
        "id": 6,
        "title": f"Historical validation: forecast vs actual · {date} UTC",
        "description": "Development-fold evaluation; not live or deployed-model performance.",
        "type": "text",
        "gridPos": {"h": 18, "w": 24, "x": 0, "y": 24},
        "options": {"mode": "markdown", "content": "\n".join(lines)},
    }


def main() -> None:
    """Update the checked-in dashboard using the supplied local validation artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path("data/processed/validation_residuals.parquet")
    )
    parser.add_argument(
        "--dashboard", type=Path, default=Path("monitoring/grafana/dashboards/solarcast.json")
    )
    parser.add_argument("--date", default="2021-06-15", help="Historical UTC date, YYYY-MM-DD")
    args = parser.parse_args()
    panel = build_panel(pd.read_parquet(args.source), args.date)
    dashboard = json.loads(args.dashboard.read_text(encoding="utf-8"))
    dashboard["panels"] = [item for item in dashboard["panels"] if item["id"] != panel["id"]]
    dashboard["panels"].append(panel)
    args.dashboard.write_text(
        json.dumps(dashboard, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Updated historical validation panel for {args.date} UTC")


if __name__ == "__main__":
    main()
