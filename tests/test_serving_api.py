"""Exercise replay API requests and the saved-model prediction path."""

from pathlib import Path

import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from src.models.bundle import ModelBundle, save_bundle
from src.serving.app import ReplayPredictor, create_app


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create a small site-specific model and deterministic replay sources."""
    estimator = DummyRegressor(strategy="constant", constant=12.0)
    estimator.fit([[1.0], [2.0]], [12.0, 12.0])
    bundle = ModelBundle(
        estimator=estimator,
        feature_names=["solar_elevation_target_deg"],
        training_window={},
        data_hashes={},
        mlflow_run_id="fixture-run",
        feature_config={"site_id": "2107"},
    )
    bundle_path = save_bundle(bundle, tmp_path / "bundle.joblib")
    hour = pd.Timestamp("2021-06-01T12:00:00Z")
    for name in ("hourly.parquet", "quarter_hourly.parquet", "hrrr_forecast_features.parquet"):
        pd.DataFrame({"site_id": ["2107"], "interval_start_utc": [hour]}).to_parquet(
            tmp_path / name,
            index=False,
        )

    def build_features(self, issue_times, **sources):
        assert self.feature_config == {"site_id": "2107"}
        assert issue_times == [hour]
        assert set(sources) == {"hourly_df", "quarter_hourly_df", "weather_df"}
        return pd.DataFrame({"solar_elevation_target_deg": [30.0], "weather_missing": [1]})

    monkeypatch.setattr(ModelBundle, "build_features", build_features)
    app = create_app(ReplayPredictor(bundle_path, tmp_path, "fixture-version"))
    return app.test_client()


def test_endpoints_use_saved_model_and_interval(client) -> None:
    """A valid request builds features and returns the saved model's prediction."""
    assert client.get("/health").status_code == 200
    info = client.get("/model-info").get_json()
    assert info["model_version"] == "fixture-version"
    assert info["mlflow_run_id"] == "fixture-run"
    response = client.post(
        "/predict",
        json={
            "site_id": "2107",
            "issue_time_utc": "2021-06-01T12:00:00Z",
        },
    )
    assert response.status_code == 200
    assert response.json["predicted_energy_kwh"] == 12.0
    assert response.json["interval_end_utc"] == "2021-06-01T13:00:00+00:00"
    assert response.json["warnings"] == ["weather_missing"]


def test_home_serves_replay_interface(client) -> None:
    """The user interface is available from the same service as the API."""
    response = client.get("/")
    assert response.status_code == 200
    assert b"Historical forecasting demo" in response.data
    assert b"/predict" in response.data


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"site_id": "other", "issue_time_utc": "2021-06-01T12:00:00Z"},
        {"site_id": "2107", "issue_time_utc": "2021-06-01T12:00:00"},
        {"site_id": "2107", "issue_time_utc": "2021-06-01T12:15:00Z"},
        {"site_id": "2107", "issue_time_utc": "invalid"},
        {"site_id": "2107", "issue_time_utc": "2021-06-01T12:00:00+05:00"},
    ],
)
def test_bad_request_returns_400(client, payload) -> None:
    assert client.post("/predict", json=payload).status_code == 400


def test_missing_hour_and_model_return_503(client, monkeypatch) -> None:
    assert (
        client.post(
            "/predict",
            json={
                "site_id": "2107",
                "issue_time_utc": "2021-06-01T13:00:00Z",
            },
        ).status_code
        == 503
    )
    monkeypatch.delenv("SOLARCAST_BUNDLE_PATH", raising=False)
    unavailable = create_app().test_client()
    assert unavailable.get("/health").status_code == 503
    assert unavailable.get("/model-info").status_code == 503


def test_malformed_json_and_nonfinite_prediction(client, monkeypatch) -> None:
    assert client.post("/predict", data="{", content_type="application/json").status_code == 400
    monkeypatch.setattr(ModelBundle, "predict", lambda *_: [float("nan")])
    assert (
        client.post(
            "/predict",
            json={
                "site_id": "2107",
                "issue_time_utc": "2021-06-01T12:00:00Z",
            },
        ).status_code
        == 503
    )


def test_mismatched_site_sources_rejected(tmp_path: Path) -> None:
    estimator = DummyRegressor(strategy="constant", constant=1.0).fit([[1]], [1])
    bundle = ModelBundle(estimator, ["x"], {}, {}, "test", feature_config={"site_id": "2107"})
    model = save_bundle(bundle, tmp_path / "bundle.joblib")
    for name in ("hourly.parquet", "quarter_hourly.parquet", "hrrr_forecast_features.parquet"):
        pd.DataFrame({"site_id": ["different"], "interval_start_utc": ["2021-01-01Z"]}).to_parquet(
            tmp_path / name,
            index=False,
        )
    with pytest.raises(ValueError, match="model site"):
        ReplayPredictor(model, tmp_path, None)


def test_registry_source_uses_registry_predictor(monkeypatch) -> None:
    """Registry mode must not silently select the local bundle path."""
    from unittest.mock import patch

    monkeypatch.setenv("SOLARCAST_MODEL_SOURCE", "registry")
    monkeypatch.setenv("SOLARCAST_BUNDLE_PATH", "stale-local.joblib")
    with patch("src.serving.app.ReplayPredictor") as predictor:
        predictor.return_value.model_info.return_value = {"model_version": "7"}
        response = create_app().test_client().get("/model-info")
    assert response.json["model_version"] == "7"
    assert predictor.call_args.args[0] is None


def test_metrics_counts_requests_without_scrapes(client) -> None:
    """Metrics use bounded labels and exclude Prometheus scrapes."""
    client.get("/health")
    metrics = client.get("/metrics").get_data(as_text=True)
    assert 'solarcast_http_requests_total{endpoint="health",status="200"} 1.0' in metrics
    assert 'endpoint="metrics"' not in metrics


def test_prediction_recorded_and_failed_write_rejected(client, monkeypatch, tmp_path) -> None:
    """Successful prediction is saved, and a configured storage failure is visible."""
    import sqlite3

    path = tmp_path / "records.sqlite"
    monkeypatch.setenv("SOLARCAST_FORECAST_DB", str(path))
    request = {"site_id": "2107", "issue_time_utc": "2021-06-01T12:00:00Z"}
    assert client.post("/predict", json=request).status_code == 200
    assert client.post("/predict", json=request).status_code == 200
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0] == 1
    monkeypatch.setenv("SOLARCAST_FORECAST_DB", str(tmp_path / "missing" / "file.sqlite"))
    assert client.post("/predict", json=request).status_code == 503


def test_forecast_context_is_saved_with_matching_weather(client, monkeypatch, tmp_path) -> None:
    """Save the same forecast cloud bin and simulated availability as the features."""
    import json
    import sqlite3

    hour = pd.Timestamp("2021-06-01T12:00:00Z")
    predictor = client.application.view_functions["predict"].__closure__
    predictor = next(
        c.cell_contents for c in predictor if isinstance(c.cell_contents, ReplayPredictor)
    )
    predictor.weather = pd.DataFrame(
        {"issue_time_utc": [hour], "weather_available_at_utc": [hour - pd.Timedelta(hours=2)]}
    )
    monkeypatch.setattr(
        ModelBundle,
        "build_features",
        lambda *args, **kwargs: pd.DataFrame(
            {"solar_elevation_target_deg": [30.0], "weather_missing": [0], "tcdc_pct": [50.0]}
        ),
    )
    path = tmp_path / "ledger.sqlite"
    monkeypatch.setenv("SOLARCAST_FORECAST_DB", str(path))
    response = client.post("/predict", json={"site_id": "2107", "issue_time_utc": hour.isoformat()})
    assert response.status_code == 200
    with sqlite3.connect(path) as db:
        record = json.loads(db.execute("SELECT record_json FROM forecasts").fetchone()[0])
    assert record["forecast_context"] == {
        "forecast_cloud_bin": "mixed",
        "forecast_available_at_utc": "2021-06-01T10:00:00+00:00",
        "availability_basis": "simulated_hrrr_replay",
    }
