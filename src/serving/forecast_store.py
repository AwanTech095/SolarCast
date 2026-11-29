"""Persist immutable historical replay forecasts in a local SQLite database."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


def save_forecast(path: Path, record: dict[str, Any]) -> None:
    """Save one forecast idempotently; reject changes to an existing model/hour."""
    key = (record["site_id"], record["interval_start_utc"], record["bundle_sha256"])
    if not all(key):
        raise ValueError("Forecast requires site, interval and bundle identity")
    serialized = json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":"))
    with sqlite3.connect(path, timeout=10) as connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS forecasts (site_id TEXT NOT NULL, "
            "interval_start_utc TEXT NOT NULL, bundle_sha256 TEXT NOT NULL, "
            "record_json TEXT NOT NULL, recorded_at_utc TEXT NOT NULL "
            "DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), "
            "PRIMARY KEY (site_id, interval_start_utc, bundle_sha256))"
        )
        connection.execute(
            "INSERT OR IGNORE INTO forecasts (site_id, interval_start_utc, bundle_sha256, "
            "record_json) VALUES (?, ?, ?, ?)",
            (*key, serialized),
        )
        existing = connection.execute(
            "SELECT record_json FROM forecasts WHERE site_id=? AND interval_start_utc=? "
            "AND bundle_sha256=?",
            key,
        ).fetchone()
        if existing is None or existing[0] != serialized:
            raise ValueError("A different forecast already exists for this model and hour")
