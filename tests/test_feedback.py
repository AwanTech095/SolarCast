"""Test the ledger to monitoring adapter with synthetic records."""

from pathlib import Path

import pandas as pd
import pytest

from src.serving import feedback
from src.serving.forecast_store import save_forecast


def test_join_and_reject_late_context(tmp_path, monkeypatch):
    ledger = tmp_path / "f.sqlite"
    time = "2024-01-01T12:00:00Z"
    save_forecast(
        ledger,
        {
            "site_id": "2107",
            "interval_start_utc": time,
            "interval_end_utc": "2024-01-01T13:00:00Z",
            "issue_time_utc": time,
            "bundle_sha256": "abc",
            "predicted_energy_kwh": 12,
        },
    )
    actuals = pd.DataFrame(
        [
            {
                "site_id": "2107",
                "interval_start_utc": time,
                "interval_end_utc": "2024-01-01T13:00:00Z",
                "target_kwh": 8,
                "quality_flag": "VALID",
                "solar_elevation_deg": 30,
                "is_daylight": True,
            }
        ]
    )
    context = pd.DataFrame(
        [
            {
                "site_id": "2107",
                "interval_start_utc": time,
                "forecast_cloud_bin": "clear",
                "forecast_available_at_utc": "2024-01-01T11:00:00Z",
            }
        ]
    )
    captured = {}

    def fake_monitor(records, *args):
        captured["records"] = records
        return {"status": "ok"}

    monkeypatch.setattr(feedback, "monitor_records", fake_monitor)
    args = (
        ledger,
        actuals,
        context,
        {"provenance": {"production_delay_minutes": 15}},
        Path("bundle"),
        time,
        "2024-01-01T13:00:00Z",
        "2024-01-01T13:15:00Z",
    )
    assert feedback.evaluate_ledger(*args)["status"] == "ok"
    row = captured["records"].iloc[0]
    assert row.actual == 8 and row.forecast == 12
    assert row.actual_available_at_utc == pd.Timestamp("2024-01-01T13:15:00Z")
    context.loc[0, "forecast_available_at_utc"] = "2024-01-01T12:01:00Z"
    with pytest.raises(ValueError, match="after issue"):
        feedback.evaluate_ledger(*args)


def test_ledger_context_used_without_external_context(tmp_path, monkeypatch):
    """Read context bound to the forecast record and preserve model safeguards."""
    time = "2024-01-01T12:00:00Z"
    ledger = tmp_path / "ledger.sqlite"
    save_forecast(
        ledger,
        {
            "site_id": "2107",
            "interval_start_utc": time,
            "interval_end_utc": "2024-01-01T13:00:00Z",
            "issue_time_utc": time,
            "bundle_sha256": "abc",
            "predicted_energy_kwh": 12,
            "forecast_context": {
                "forecast_cloud_bin": "mixed",
                "forecast_available_at_utc": "2024-01-01T10:00:00Z",
            },
        },
    )
    actuals = pd.DataFrame(
        [
            {
                "site_id": "2107",
                "interval_start_utc": time,
                "interval_end_utc": "2024-01-01T13:00:00Z",
                "target_kwh": 8,
                "quality_flag": "VALID",
                "solar_elevation_deg": 30,
                "is_daylight": True,
            }
        ]
    )
    monkeypatch.setattr(
        feedback,
        "monitor_records",
        lambda records, *args: {"cloud": records.iloc[0].forecast_cloud_bin},
    )
    result = feedback.evaluate_ledger(
        ledger,
        actuals,
        None,
        {"provenance": {"production_delay_minutes": 15}},
        Path("bundle"),
        time,
        "2024-01-01T13:00:00Z",
        "2024-01-01T13:15:00Z",
    )
    assert result["cloud"] == "mixed"
