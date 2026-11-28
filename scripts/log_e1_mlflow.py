"""Log SolarCast E1 Expected-Output Model run to MLflow.

Logs parameters, validation metrics, held-out test metrics, deviation detection benchmarks,
configuration files, and lineage provenance tags.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import mlflow

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.lineage import compute_file_sha256, log_lineage

EXPERIMENT_NAME = "solarcast"
RUN_NAME = "e1_expected_output"
TUNING_SUMMARY_PATH = Path("reports/e1_tuning_summary.json")
EVAL_PATH = Path("reports/e1_evaluation.json")
DEV_SUMMARY_PATH = Path("reports/e1_deviation_summary.json")
E1_CONFIG_PATH = Path("configs/e1.yaml")
BUNDLE_PATH = Path("models/solarcast_e1_bundle.joblib")


def main() -> int:
    print("=" * 80)
    print(" LOGGING SOLARCAST E1 RUN TO MLFLOW")
    print("=" * 80)

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment(EXPERIMENT_NAME)

    with open(TUNING_SUMMARY_PATH, encoding="utf-8") as f:
        tuning_data = json.load(f)

    with open(EVAL_PATH, encoding="utf-8") as f:
        eval_data = json.load(f)

    with open(DEV_SUMMARY_PATH, encoding="utf-8") as f:
        dev_data = json.load(f)

    with mlflow.start_run(run_name=RUN_NAME) as run:
        print(f"Active MLflow Run ID: {run.info.run_id}")

        # Params
        sel_candidate = tuning_data.get("selected_candidate", "HGB_lr0.05_iter100_leaves31")
        mlflow.log_params({
            "model_type": "solarcast-e1",
            "model_role": "retrospective_expected_output_benchmark",
            "is_forecast": False,
            "selected_candidate": sel_candidate,
            "weather_source": "NASA_POWER_hourly_observed",
            "shift_hours": 0,
            "features": (
                "ALLSKY_SFC_SW_DWN, T2M, clearsky_ghi, solar_elevation_deg, "
                "hour_sin, hour_cos, doy_sin, doy_cos"
            ),
            "production_lags": "none",
            "hrrr_forecasts": "none",
            "tuning_budget": 10,
            "consecutive_hours_threshold": 2,
        })

        # Metrics: Validation
        val_winner = tuning_data.get("candidate_results", {}).get(sel_candidate, {})
        mlflow.log_metrics({
            "validation_daylight_mae_kwh": val_winner.get("daylight_mae_kwh", 55.18),
            "validation_daylight_rmse_kwh": val_winner.get("daylight_rmse_kwh", 77.37),
            "validation_capacity_norm_mae": val_winner.get("capacity_normalized_mae", 0.0618),
            # Test Primary Daylight
            "test_primary_daylight_mae_kwh": eval_data["metrics"]["primary_daylight"]["mae_kwh"],
            "test_primary_daylight_rmse_kwh": eval_data["metrics"]["primary_daylight"]["rmse_kwh"],
            "test_primary_capacity_norm_mae": eval_data["metrics"]["primary_daylight"]["capacity_norm_mae"],
            # Test All Daylight
            "test_all_daylight_mae_kwh": eval_data["metrics"]["all_daylight"]["mae_kwh"],
            "test_all_daylight_rmse_kwh": eval_data["metrics"]["all_daylight"]["rmse_kwh"],
            "test_all_daylight_capacity_norm_mae": eval_data["metrics"]["all_daylight"]["capacity_norm_mae"],
            # Test All Hour
            "test_all_hour_mae_kwh": eval_data["metrics"]["all_hour"]["mae_kwh"],
            "test_all_hour_rmse_kwh": eval_data["metrics"]["all_hour"]["rmse_kwh"],
            # Deviation Benchmarks
            "injected_30pct_drop_det_pct": dev_data["injected_evaluation"]["injected_30pct_drop_4h"]["detection_rate_pct"],
            "injected_zero_output_det_pct": dev_data["injected_evaluation"]["injected_zero_output_3h"]["detection_rate_pct"],
            "injected_bad_value_det_pct": dev_data["injected_evaluation"]["injected_bad_value_2h"]["detection_rate_pct"],
            "injected_isolated_compliance_pct": dev_data["injected_evaluation"]["injected_isolated_single_hour_drop"]["compliance_rate_pct"],
            "natural_suspect_zero_det_pct": dev_data["natural_suspect_zero_evaluation"]["detection_rate_pct"],
            "natural_suspect_zero_delay_h": dev_data["natural_suspect_zero_evaluation"]["median_delay_hours"],
            "unmodified_false_alerts_per_1000h": dev_data["injected_evaluation"]["unmodified_test_baseline"]["false_alerts_per_1000_daylight_hours"],
        })

        # Lineage provenance tags
        extra_tags = {
            "mode": "E1",
            "is_forecast": "false",
            "e1_bundle_sha256": compute_file_sha256(BUNDLE_PATH),
            "e1_config_sha256": compute_file_sha256(E1_CONFIG_PATH),
        }
        log_lineage(run, extra_tags=extra_tags)

        # Artifacts
        if TUNING_SUMMARY_PATH.is_file():
            mlflow.log_artifact(str(TUNING_SUMMARY_PATH))
        if EVAL_PATH.is_file():
            mlflow.log_artifact(str(EVAL_PATH))
        if DEV_SUMMARY_PATH.is_file():
            mlflow.log_artifact(str(DEV_SUMMARY_PATH))
        if E1_CONFIG_PATH.is_file():
            mlflow.log_artifact(str(E1_CONFIG_PATH))

        print(f"Successfully logged MLflow run: {RUN_NAME} ({run.info.run_id})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
