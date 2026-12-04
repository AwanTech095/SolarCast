"""Flask API for one-site historical solar forecasting replay."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import subprocess
from datetime import timedelta
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from flask import Flask, Response, g, jsonify, request, send_from_directory
from mlflow.exceptions import MlflowException
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)

from src.models.bundle import load_bundle
from src.models.deviation import assign_operating_cloud_bin
from src.serving.forecast_store import save_forecast

LOGGER = logging.getLogger(__name__)


class ReplayPredictor:
    """Load a model and its site-specific historical sources for replay."""

    def __init__(
        self,
        bundle_path: Path | None,
        data_dir: Path,
        version: str | None,
        feature_source: str = "replay",
        feast_python: str | None = None,
        feast_repo: str | None = None,
    ) -> None:
        if bundle_path is None:
            from src.serving.registry import load_registry_champion

            (
                self.bundle,
                self.version,
                self.bundle_sha256,
                self.calibration,
                self.calibration_sha256,
            ) = load_registry_champion()
        else:
            self.bundle = load_bundle(bundle_path)
            self.version = version
            self.calibration = None
            self.calibration_sha256 = None
            with bundle_path.open("rb") as stream:
                self.bundle_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        if not self.bundle.feature_config or not self.bundle.feature_config.get("site_id"):
            raise ValueError("The model bundle must contain its frozen site configuration")
        self.site_id = str(self.bundle.feature_config["site_id"])
        if feature_source not in {"replay", "feast"}:
            raise ValueError("Feature source must be replay or feast")
        if feature_source == "feast" and (not feast_python or not feast_repo):
            raise ValueError("Feast Python and repository paths are required")
        self.feature_source = feature_source
        self.feast_python = feast_python
        self.feast_repo = feast_repo
        if feature_source == "feast":
            return
        self.hourly = pd.read_parquet(data_dir / "hourly.parquet")
        self.quarter_hourly = pd.read_parquet(data_dir / "quarter_hourly.parquet")
        self.weather = pd.read_parquet(data_dir / "hrrr_forecast_features.parquet")
        for source in (self.hourly, self.quarter_hourly, self.weather):
            if "site_id" not in source or not source["site_id"].astype(str).eq(self.site_id).all():
                raise ValueError("Replay data does not match the model site")
        self.hours = pd.DatetimeIndex(pd.to_datetime(self.hourly["interval_start_utc"], utc=True))
        if self.hours.has_duplicates:
            raise ValueError("Replay source has duplicate site/hour keys")

    def model_info(self) -> dict[str, Any]:
        """Describe the loaded bundle and its provenance."""
        return {
            "model_name": self.bundle.model_name,
            "model_version": self.version,
            "mlflow_run_id": self.bundle.mlflow_run_id,
            "bundle_sha256": self.bundle_sha256,
            "calibration_sha256": self.calibration_sha256,
            "feature_schema_version": self.bundle.feature_schema_version,
            "site_id": self.site_id,
            "mode": "historical_replay",
        }

    def predict(self, issue_time: pd.Timestamp) -> tuple[float, list[str]]:
        """Return the saved model prediction and warnings."""
        energy, warnings, _ = self.predict_with_context(issue_time)
        return energy, warnings

    def predict_with_context(
        self, issue_time: pd.Timestamp
    ) -> tuple[float, list[str], dict[str, Any] | None]:
        """Capture eligible replay weather context alongside the model prediction."""
        if self.feature_source == "feast":
            query = {
                "site_id": self.site_id,
                "issue_time_utc": issue_time.isoformat(),
                "feature_names": self.bundle.feature_names,
                "feature_config": self.bundle.feature_config,
                "repo": self.feast_repo,
            }
            result = subprocess.run(
                [self.feast_python, "-m", "src.serving.feast_bridge"],
                input=json.dumps(query),
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            )
            row = json.loads(result.stdout)
            if (
                row["site_id"] != self.site_id
                or pd.Timestamp(row["event_timestamp"]) != issue_time
                or pd.Timestamp(row["source_feature_time_utc"]) != issue_time
                or set(row["features"]) != set(self.bundle.feature_names)
            ):
                raise ValueError("Feast response does not match the requested site and hour")
            features = pd.DataFrame([row["features"]], dtype=float)
        else:
            if issue_time not in self.hours:
                raise LookupError("No historical replay interval exists for this hour")
            features = self.bundle.build_features(
                [issue_time],
                hourly_df=self.hourly,
                quarter_hourly_df=self.quarter_hourly,
                weather_df=self.weather,
            )
        prediction = float(self.bundle.predict(features)[0])
        if not np.isfinite(prediction):
            raise ValueError("Model produced a non-finite prediction")
        row = features.iloc[0]
        warnings = []
        if row.get("weather_missing", 0) == 1:
            warnings.append("weather_missing")
        if row.get("weather_fallback_used", 0) == 1:
            warnings.append("weather_fallback_used")
        if row.get("solar_elevation_target_deg", 1) <= 0:
            warnings.append("night_forced_zero")
        context = None
        if self.feature_source == "replay" and row.get("weather_missing", 1) == 0:
            weather = self.weather
            if "issue_time_utc" in weather.columns:
                matching = weather[
                    pd.to_datetime(weather["issue_time_utc"], utc=True) == issue_time
                ]
            else:
                matching = weather.loc[weather.index == issue_time]
            if len(matching) == 1 and "weather_available_at_utc" in matching.columns:
                available = pd.to_datetime(matching.iloc[0]["weather_available_at_utc"], utc=True)
                if (
                    pd.notna(available)
                    and available <= issue_time
                    and pd.notna(row.get("tcdc_pct"))
                ):
                    context = {
                        "forecast_cloud_bin": assign_operating_cloud_bin(row["tcdc_pct"], 0),
                        "forecast_available_at_utc": available.isoformat(),
                        "availability_basis": "simulated_hrrr_replay",
                    }
        return prediction, warnings, context


def create_app(predictor: ReplayPredictor | None = None) -> Flask:
    """Create the API, reporting unavailable dependencies through health checks."""
    app = Flask(__name__)

    @app.get("/")
    def home() -> Response:
        """Serve the historical replay interface."""
        return send_from_directory(Path(__file__).parent / "static", "index.html")

    registry = CollectorRegistry()
    requests_total = Counter(
        "solarcast_http_requests_total", "API requests", ["endpoint", "status"], registry=registry
    )
    duration = Histogram(
        "solarcast_http_request_duration_seconds",
        "API request duration",
        ["endpoint"],
        registry=registry,
    )

    @app.before_request
    def start_metrics():
        g.request_started = perf_counter()

    @app.after_request
    def record_metrics(response):
        if request.endpoint and request.endpoint != "metrics":
            requests_total.labels(request.endpoint, str(response.status_code)).inc()
            duration.labels(request.endpoint).observe(perf_counter() - g.request_started)
        return response

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(registry), content_type=CONTENT_TYPE_LATEST)

    if predictor is None:
        bundle_path = os.environ.get("SOLARCAST_BUNDLE_PATH")
        try:
            source = os.environ.get("SOLARCAST_MODEL_SOURCE", "local")
            if source not in {"local", "registry"}:
                raise ValueError("SOLARCAST_MODEL_SOURCE must be local or registry")
            if source == "local" and not bundle_path:
                raise ValueError("SOLARCAST_BUNDLE_PATH is not configured")
            predictor = ReplayPredictor(
                Path(bundle_path) if source == "local" and bundle_path else None,
                Path(os.environ.get("SOLARCAST_DATA_DIR", "data/processed")),
                os.environ.get("SOLARCAST_MODEL_VERSION"),
                os.environ.get("SOLARCAST_FEATURE_SOURCE", "replay"),
                os.environ.get("SOLARCAST_FEAST_PYTHON"),
                os.environ.get("SOLARCAST_FEAST_REPO"),
            )
        except (OSError, ValueError, TypeError, KeyError, MlflowException):
            LOGGER.exception("Could not initialize replay predictor")

    @app.get("/health")
    def health() -> Any:
        return (
            (jsonify({"status": "ok"}), 200)
            if predictor
            else (jsonify({"status": "unavailable"}), 503)
        )

    @app.get("/model-info")
    def model_info() -> Any:
        if predictor is None:
            return jsonify({"error": "Model is unavailable"}), 503
        return jsonify(predictor.model_info())

    @app.post("/predict")
    def predict() -> Any:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or set(payload) != {"site_id", "issue_time_utc"}:
            return jsonify({"error": "Provide site_id and issue_time_utc"}), 400
        if not isinstance(payload["site_id"], str) or not isinstance(
            payload["issue_time_utc"], str
        ):
            return jsonify({"error": "site_id and issue_time_utc must be strings"}), 400
        try:
            issue = pd.Timestamp(payload["issue_time_utc"])
            if pd.isna(issue) or issue.tzinfo is None or issue.utcoffset() != timedelta(0):
                raise ValueError("UTC timezone required")
            if issue != issue.floor("h"):
                raise ValueError("Exact hour required")
        except (ValueError, TypeError, OverflowError):
            return jsonify({"error": "issue_time_utc must be an exact UTC hour"}), 400
        if predictor is None:
            return jsonify({"error": "Model is unavailable"}), 503
        if payload["site_id"] != predictor.site_id:
            return jsonify({"error": "Unknown site_id"}), 400
        try:
            energy, warnings, context = predictor.predict_with_context(issue)
        except LookupError:
            return jsonify({"error": "Replay features unavailable for this hour"}), 503
        except (ValueError, KeyError, OSError, subprocess.SubprocessError):
            LOGGER.exception("Replay prediction failed")
            return jsonify({"error": "Prediction unavailable"}), 503
        record = {
            **predictor.model_info(),
            "issue_time_utc": issue.isoformat(),
            "interval_start_utc": issue.isoformat(),
            "interval_end_utc": (issue + pd.Timedelta(hours=1)).isoformat(),
            "predicted_energy_kwh": energy,
            "warnings": warnings,
            "forecast_context": context,
        }
        store_path = os.environ.get("SOLARCAST_FORECAST_DB")
        if store_path:
            try:
                save_forecast(Path(store_path), record)
            except (OSError, sqlite3.Error, ValueError):
                LOGGER.exception("Could not persist forecast")
                return jsonify({"error": "Forecast could not be recorded"}), 503
        return jsonify(record)

    return app
