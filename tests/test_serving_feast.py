"""Check the isolated Feast-to-model boundary."""

import io
import json
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from src.serving.app import ReplayPredictor


def predictor() -> ReplayPredictor:
    """Build a minimal predictor with a deterministic model."""
    result = object.__new__(ReplayPredictor)
    result.site_id = "2107"
    result.feature_source = "feast"
    result.feast_python = "feast-python"
    result.feast_repo = "feast-repo"
    result.bundle = SimpleNamespace(
        feature_names=["solar_elevation_target_deg"], feature_config={"site_id": "2107"},
        predict=lambda frame: [float(frame.iloc[0, 0])],
    )
    return result


def test_feast_exact_hour_and_site() -> None:
    issue = pd.Timestamp("2020-06-15T15:00:00Z")
    row = {"site_id": "2107", "event_timestamp": issue.isoformat(),
           "source_feature_time_utc": issue.isoformat(),
           "features": {"solar_elevation_target_deg": 30.0}}
    response = SimpleNamespace(stdout=json.dumps(row))
    with patch("src.serving.app.subprocess.run", return_value=response):
        assert predictor().predict(issue) == (30.0, [])
        row["source_feature_time_utc"] = "2020-06-15T14:00:00+00:00"
        response.stdout = json.dumps(row)
        with pytest.raises(ValueError, match="requested site and hour"):
            predictor().predict(issue)


def test_bridge_rejects_mismatched_configuration(tmp_path, monkeypatch) -> None:
    """A table built with another model configuration must not be used."""
    from src.serving import feast_bridge

    source = tmp_path / "features.parquet"
    table = pd.DataFrame({"x": [1]})
    table.attrs["feature_config"] = {"site_id": "different"}
    table.to_parquet(source)
    store = SimpleNamespace(
        repo_path=str(tmp_path),
        get_feature_view=lambda _: SimpleNamespace(batch_source=SimpleNamespace(path=str(source))),
    )
    monkeypatch.setattr(feast_bridge, "get_feature_store", lambda _: store)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({
        "repo": str(tmp_path), "feature_config": {"site_id": "2107"},
    })))
    with pytest.raises(ValueError, match="configuration does not match"):
        feast_bridge.main()
