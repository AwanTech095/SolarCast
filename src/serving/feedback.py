"""Join persisted forecasts to delayed actuals for bounded monitoring."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from src.models.deviation_workflow import monitor_records


def evaluate_ledger(
    ledger: Path,
    actuals: pd.DataFrame,
    context: pd.DataFrame | None,
    config: dict[str, Any],
    bundle: Path,
    start: str,
    end: str,
    as_of: str,
) -> dict[str, Any]:
    """Evaluate explicit, time-bounded records with model-bound calibration.

    Context must contain the original forecast cloud bin and its availability time;
    never substitute observed or later weather for forecast-time data.
    """
    actuals = actuals.copy()
    if context is not None:
        context = context.copy()
    with sqlite3.connect(f"{ledger.resolve().as_uri()}?mode=ro", uri=True) as db:
        values = db.execute("SELECT record_json FROM forecasts").fetchall()
    forecasts = pd.DataFrame([json.loads(row[0]) for row in values])
    if forecasts.empty:
        raise ValueError("No forecasts are available in the ledger")
    if context is None:
        if "forecast_context" not in forecasts:
            raise ValueError("Ledger has no captured forecast context")
        rows = []
        for _, forecast in forecasts.iterrows():
            item = forecast["forecast_context"]
            if isinstance(item, dict):
                rows.append(
                    {
                        "site_id": forecast["site_id"],
                        "interval_start_utc": forecast["interval_start_utc"],
                        **item,
                    }
                )
        context = pd.DataFrame(rows)
    required_context = {
        "site_id",
        "interval_start_utc",
        "forecast_cloud_bin",
        "forecast_available_at_utc",
    }
    required_actual = {
        "site_id",
        "interval_start_utc",
        "interval_end_utc",
        "target_kwh",
        "quality_flag",
        "solar_elevation_deg",
        "is_daylight",
    }
    if not required_context.issubset(context) or not required_actual.issubset(actuals):
        raise ValueError("Missing required actual or forecast context columns")
    keys = ["site_id", "interval_start_utc"]
    for frame in (forecasts, actuals, context):
        frame["site_id"] = frame["site_id"].astype(str)
        frame["interval_start_utc"] = pd.to_datetime(frame["interval_start_utc"], utc=True)
    if actuals.duplicated(keys).any() or context.duplicated(keys).any():
        raise ValueError("Duplicate site/hour actual or context")
    forecast_start = pd.to_datetime(start, utc=True)
    forecast_end = pd.to_datetime(end, utc=True)
    forecasts = forecasts[
        (forecasts.interval_start_utc >= forecast_start)
        & (forecasts.interval_start_utc < forecast_end)
    ]
    combined = forecasts.merge(context, on=keys, how="left", validate="many_to_one")
    if (
        combined["forecast_cloud_bin"].isna().any()
        or combined["forecast_available_at_utc"].isna().any()
    ):
        raise ValueError("Missing forecast-time weather context")
    available = pd.to_datetime(combined["forecast_available_at_utc"], utc=True)
    if (available > combined["interval_start_utc"]).any():
        raise ValueError("Forecast context became available after issue time")
    joined = combined.merge(
        actuals, on=keys, how="left", validate="many_to_one", suffixes=("", "_actual")
    )
    ends = pd.to_datetime(joined["interval_end_utc_actual"], utc=True)
    if ((ends.notna()) & (ends != joined["interval_start_utc"] + pd.Timedelta(hours=1))).any():
        raise ValueError("Actual interval does not match forecast hour")
    delay = config["provenance"]["production_delay_minutes"]
    if not isinstance(delay, int) or delay < 0:
        raise ValueError("Invalid label delay")
    joined["actual_available_at_utc"] = pd.to_datetime(
        joined["interval_end_utc_actual"], utc=True
    ) + pd.Timedelta(minutes=delay)
    joined = joined.rename(
        columns={
            "interval_start_utc": "timestamp",
            "bundle_sha256": "model_bundle_sha256",
            "predicted_energy_kwh": "forecast",
            "target_kwh": "actual",
        }
    )
    return monitor_records(joined, config, bundle, start, end, as_of)
