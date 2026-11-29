"""Retrieve an exact historical Feast row in the isolated Feast environment."""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

import pandas as pd

from src.features.feast_provider import get_feature_store, replay_historical_features


def main() -> None:
    """Check source configuration and return one point-in-time feature row as JSON."""
    query = json.load(sys.stdin)
    repo = Path(query["repo"])
    with contextlib.redirect_stdout(sys.stderr):
        store = get_feature_store(repo)
        source = store.get_feature_view("solarcast_f1_set_b").batch_source
        source_path = Path(source.path)
        if not source_path.is_absolute():
            source_path = Path(store.repo_path) / source_path
        table = pd.read_parquet(source_path)
        if table.attrs.get("feature_config") != query["feature_config"]:
            raise ValueError("Feast source configuration does not match the model")
        rows = replay_historical_features(
            query["site_id"], [query["issue_time_utc"]],
            feature_names=query["feature_names"], repo_path=repo,
        )
    if len(rows) != 1:
        raise ValueError("Feast returned an unexpected number of rows")
    row = rows.iloc[0]
    response = {
        "site_id": str(row["site_id"]),
        "event_timestamp": pd.Timestamp(row["event_timestamp"]).isoformat(),
        "source_feature_time_utc": pd.Timestamp(row["source_feature_time_utc"]).isoformat(),
        "features": {
            name: None if pd.isna(row[name]) else float(row[name])
            for name in query["feature_names"]
        },
    }
    print(json.dumps(response, allow_nan=False))


if __name__ == "__main__":
    main()
