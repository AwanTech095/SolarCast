"""Create labeled model and historical data-quality snapshots for Grafana."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import pandas as pd


def build_quality_panel(data: pd.DataFrame, source_hash: str) -> dict:
    """Summarize the recorded flags and missing targets for one UTC-keyed site."""
    required = {"site_id", "interval_start_utc", "target_kwh", "quality_flag"}
    if not required.issubset(data.columns) or data.empty:
        raise ValueError("Hourly file is empty or missing required columns")
    sites = data["site_id"].dropna().astype(str).unique()
    times = pd.to_datetime(data["interval_start_utc"], utc=True, errors="raise")
    if len(sites) != 1 or data["site_id"].isna().any() or times.isna().any():
        raise ValueError("Expected one site and non-null hourly timestamps")
    if times.duplicated().any() or data["quality_flag"].isna().any():
        raise ValueError("Duplicate hours or missing quality flags")
    flags = data["quality_flag"].astype(str).value_counts().sort_index()
    lines = [
        "**Historical snapshot, not live data.** Counts are recorded quality flags, "
        "not a new full data-quality audit. Missing production is not zero.",
        "",
        f"Site: **{sites[0]}** · Hours: **{len(data):,}** · "
        f"UTC: {times.min():%Y-%m-%d %H:%M} to {times.max():%Y-%m-%d %H:%M}",
        "",
        "| Recorded flag | Hours |",
        "|:--|--:|",
    ]
    lines.extend(f"| {flag} | {count:,} |" for flag, count in flags.items())
    lines.extend([
        "",
        f"Missing energy targets: **{data['target_kwh'].isna().sum():,}** hours "
        "(may overlap flags above).",
        f"Source SHA-256: `{source_hash}`",
    ])
    return _panel(7, "Historical hourly data quality", "\n".join(lines), 42)


def build_model_panel(model: dict, observed_at: str) -> dict:
    """Render an explicitly time-stamped snapshot of the deployed model metadata."""
    keys = ("model_name", "model_version", "site_id", "mode", "bundle_sha256", "mlflow_run_id")
    if any(not isinstance(model.get(key), str) or not model[key] for key in keys):
        raise ValueError("Model metadata is missing required string fields")
    lines = [
        "**Snapshot from the deployed API**, not a live-updating panel.",
        f"Observed at: {observed_at}",
        f"Model: **{model['model_name']}**, version **{model['model_version']}**",
        f"Site: **{model['site_id']}** · Mode: **{model['mode']}**",
        f"MLflow run: `{model['mlflow_run_id']}`",
        f"Bundle SHA-256: `{model['bundle_sha256']}`",
        "Regenerate this snapshot after a deployment; a prediction response "
        "also reports the model version.",
    ]
    return _panel(8, "Deployed model metadata · snapshot", "\n\n".join(lines), 54)


def _panel(panel_id: int, title: str, content: str, y: int) -> dict:
    return {
        "id": panel_id, "title": title, "type": "text",
        "gridPos": {"h": 12, "w": 24, "x": 0, "y": y},
        "options": {"mode": "markdown", "content": content},
    }


def main() -> None:
    """Read local historical data and current API metadata and update the dashboard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/processed/hourly.parquet"))
    parser.add_argument(
        "--dashboard", type=Path, default=Path("monitoring/grafana/dashboards/solarcast.json")
    )
    parser.add_argument("--model-info-url", required=True, help="Current API /model-info URL")
    args = parser.parse_args()
    with urlopen(args.model_info_url, timeout=20) as response:  # noqa: S310
        model = json.load(response)
    observed = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    digest = hashlib.sha256(args.source.read_bytes()).hexdigest()
    panels = [build_quality_panel(pd.read_parquet(args.source), digest)]
    panels.append(build_model_panel(model, observed))
    dashboard = json.loads(args.dashboard.read_text(encoding="utf-8"))
    dashboard["panels"] = [item for item in dashboard["panels"] if item["id"] not in (7, 8)]
    dashboard["panels"].extend(panels)
    args.dashboard.write_text(
        json.dumps(dashboard, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Updated historical data quality and model metadata snapshots at {observed}")


if __name__ == "__main__":
    main()
