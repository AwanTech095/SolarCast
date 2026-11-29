"""Forecast persistence rejects silent overwrites."""

import sqlite3

import pytest

from src.serving.forecast_store import save_forecast


def test_forecast_is_idempotent_and_conflicts_fail(tmp_path):
    path = tmp_path / "forecasts.sqlite"
    record = {
        "site_id": "2107",
        "interval_start_utc": "2020-06-15T15:00:00+00:00",
        "bundle_sha256": "abc",
        "predicted_energy_kwh": 12.0,
    }
    save_forecast(path, record)
    save_forecast(path, record)
    with pytest.raises(ValueError, match="different forecast"):
        save_forecast(path, {**record, "predicted_energy_kwh": 13.0})
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0] == 1
