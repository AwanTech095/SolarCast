"""Evaluate SolarCast E1 Expected-Output Model on the held-out test partition.

E1 is evaluated ONCE on the final test partition (2022-10-17 01:00:00+00:00 to 2023-11-09 23:00:00+00:00 UTC)
as a separate, disclosed secondary retrospective analysis.
Residual convention: residual = actual - expected (target_kwh - expected_kwh).
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.e1 import (
    DEFAULT_HOURLY_PATH,
    DEFAULT_WEATHER_DIR,
    PLANT_CAPACITY_KW,
    assign_e1_irradiance_bin,
    build_e1_features,
    load_e1_bundle,
    load_nasa_power_data,
)

EVAL_OUTPUT_PATH = Path("reports/e1_evaluation.json")
FEATURES_B_PATH = Path("data/processed/feast/features_set_b.parquet")
F1_EVAL_PATH = Path("reports/evaluation.json")


def main() -> int:
    print("=" * 80)
    print(" SOLARCAST E1 EXPECTED-OUTPUT TEST EVALUATION (SECONDARY ANALYSIS)")
    print("=" * 80)
    print("Note: E1 is a retrospective, weather-adjusted expected-output benchmark")
    print("using NASA POWER observed weather of the target hour. It is NOT a forecast.")

    # 1. Load data
    print("\n1. Loading NASA POWER observed weather and hourly data...")
    df_nasa = load_nasa_power_data(DEFAULT_WEATHER_DIR)
    df_h = pd.read_parquet(DEFAULT_HOURLY_PATH)
    df_h["interval_start_utc"] = pd.to_datetime(df_h["interval_start_utc"], utc=True)

    win_start = pd.Timestamp("2018-07-12 00:00:00", tz="UTC")
    win_end = pd.Timestamp("2023-11-09 23:00:00", tz="UTC")

    df_all = build_e1_features(df_h, df_nasa, shift_hours=0)
    mask_win = (df_all["interval_start_utc"] >= win_start) & (
        df_all["interval_start_utc"] <= win_end
    )
    valid_mask = mask_win & (df_all["quality_flag"] == "VALID")
    valid_df = df_all[valid_mask].copy().reset_index(drop=True)

    # 80/20 chronological split
    split_idx = int(np.floor(len(valid_df) * 0.80))
    test_df = valid_df.iloc[split_idx:].copy().reset_index(drop=True)

    t_start = test_df["interval_start_utc"].min()
    t_end = test_df["interval_start_utc"].max()
    print(f"   Held-out test partition: {len(test_df):,} hours ({t_start} to {t_end})")

    # 2. Predict using E1 bundle
    print("\n2. Generating expected-output predictions using models/solarcast_e1_bundle.joblib...")
    bundle = load_e1_bundle()
    preds = bundle.predict(test_df)
    test_df["expected_kwh"] = preds
    test_df["residual_kwh"] = test_df["target_kwh"] - test_df["expected_kwh"]
    test_df["abs_err"] = (test_df["target_kwh"] - test_df["expected_kwh"]).abs()

    # Load HRRR weather_missing from Feature Set B for exact matching with F1 primary daylight
    test_df["weather_missing"] = 0
    if FEATURES_B_PATH.is_file():
        fb = pd.read_parquet(FEATURES_B_PATH, columns=["event_timestamp", "weather_missing"])
        fb["event_timestamp"] = pd.to_datetime(fb["event_timestamp"], utc=True)
        m = pd.merge(
            test_df[["interval_start_utc"]],
            fb,
            left_on="interval_start_utc",
            right_on="event_timestamp",
            how="left",
        )
        test_df["weather_missing"] = m["weather_missing"].fillna(0).astype(int).values

    # Evaluation subsets
    all_hours_mask = np.ones(len(test_df), dtype=bool)
    all_daylight_mask = (test_df["solar_elevation_deg"] > 0).values
    primary_daylight_mask = all_daylight_mask & (test_df["weather_missing"].values == 0)

    # 3. Compute Metrics
    print("\n3. Computing performance metrics across masks...")

    def compute_stats(mask: np.ndarray) -> dict[str, Any]:
        sub = test_df[mask]
        mae = float(sub["abs_err"].mean())
        rmse = float(np.sqrt((sub["residual_kwh"] ** 2).mean()))
        mean_res = float(sub["residual_kwh"].mean())
        return {
            "sample_count": int(mask.sum()),
            "mae_kwh": round(mae, 4),
            "rmse_kwh": round(rmse, 4),
            "capacity_norm_mae": round(mae / PLANT_CAPACITY_KW, 4),
            "capacity_norm_mae_pct": round(mae / PLANT_CAPACITY_KW * 100.0, 2),
            "mean_residual_kwh": round(mean_res, 4),
        }

    stats_primary = compute_stats(primary_daylight_mask)
    stats_all_day = compute_stats(all_daylight_mask)
    stats_all_hour = compute_stats(all_hours_mask)

    print(
        f"   - Primary Daylight ({stats_primary['sample_count']:,} hrs): "
        f"MAE = {stats_primary['mae_kwh']:.2f} kWh ({stats_primary['capacity_norm_mae_pct']}%), "
        f"RMSE = {stats_primary['rmse_kwh']:.2f} kWh"
    )
    print(
        f"   - All Daylight     ({stats_all_day['sample_count']:,} hrs): "
        f"MAE = {stats_all_day['mae_kwh']:.2f} kWh ({stats_all_day['capacity_norm_mae_pct']}%), "
        f"RMSE = {stats_all_day['rmse_kwh']:.2f} kWh"
    )
    print(
        f"   - All Hours        ({stats_all_hour['sample_count']:,} hrs): "
        f"MAE = {stats_all_hour['mae_kwh']:.2f} kWh, RMSE = {stats_all_hour['rmse_kwh']:.2f} kWh"
    )

    # 4. Irradiance bin breakdown
    print("\n4. Breakdown by observed NASA irradiance tercile...")
    test_df["irradiance_bin"] = [
        assign_e1_irradiance_bin(x) for x in test_df["ALLSKY_SFC_SW_DWN"]
    ]
    day_df = test_df[all_daylight_mask].copy()

    by_irradiance: dict[str, Any] = {}
    for b in ["low_irradiance", "medium_irradiance", "high_irradiance"]:
        sub = day_df[day_df["irradiance_bin"] == b]
        m_mae = float(sub["abs_err"].mean())
        m_rmse = float(np.sqrt((sub["residual_kwh"] ** 2).mean()))
        m_res = float(sub["residual_kwh"].mean())
        by_irradiance[b] = {
            "sample_count": len(sub),
            "mae_kwh": round(m_mae, 2),
            "capacity_norm_mae_pct": round(m_mae / PLANT_CAPACITY_KW * 100.0, 2),
            "rmse_kwh": round(m_rmse, 2),
            "mean_residual_kwh": round(m_res, 2),
        }
        print(
            f"   - {b:18s}: N={len(sub):,}, MAE={m_mae:5.2f} kWh "
            f"({m_mae / PLANT_CAPACITY_KW * 100.0:4.2f}%), "
            f"RMSE={m_rmse:5.2f} kWh, Mean Res={m_res:5.2f} kWh"
        )

    # 5. Monthly breakdown
    print("\n5. Breakdown by month (daylight hours)...")
    day_df["month"] = day_df["interval_start_utc"].dt.strftime("%Y-%m")
    by_month: dict[str, Any] = {}
    for m_str, sub in day_df.groupby("month"):
        m_mae = float(sub["abs_err"].mean())
        m_rmse = float(np.sqrt((sub["residual_kwh"] ** 2).mean()))
        by_month[str(m_str)] = {
            "daylight_hours": len(sub),
            "daylight_mae_kwh": round(m_mae, 2),
            "daylight_rmse_kwh": round(m_rmse, 2),
            "capacity_norm_mae_pct": round(m_mae / PLANT_CAPACITY_KW * 100.0, 2),
        }
        print(
            f"   - {m_str}: {len(sub):3d} hrs, MAE = {m_mae:5.2f} kWh "
            f"({m_mae / PLANT_CAPACITY_KW * 100.0:4.2f}%)"
        )

    # 6. Comparison with F1 Champion and Baseline
    f1_comparison = {
        "primary_daylight": {
            "sample_count": stats_primary["sample_count"],
            "e1_expected_output_mae_kwh": stats_primary["mae_kwh"],
            "f1_hgb_forecast_mae_kwh": 32.6863,
            "baseline_clear_sky_15m_mae_kwh": 43.4825,
            "caveat": (
                "E1 is a weather-adjusted expected-output benchmark using observed NASA weather "
                "with zero plant telemetry lags. F1 is an operational advance forecast using HRRR "
                "NWP forecasts + 15-minute plant telemetry lags (which provide short-term "
                "persistence). They serve fundamentally different operational functions and "
                "must NOT be ranked as competing forecasters."
            ),
        },
        "all_daylight": {
            "sample_count": stats_all_day["sample_count"],
            "e1_expected_output_mae_kwh": stats_all_day["mae_kwh"],
            "f1_hgb_forecast_mae_kwh": 33.4762,
            "baseline_clear_sky_15m_mae_kwh": 44.2369,
        },
        "all_hour": {
            "sample_count": stats_all_hour["sample_count"],
            "e1_expected_output_mae_kwh": stats_all_hour["mae_kwh"],
            "f1_hgb_forecast_mae_kwh": 16.6741,
            "baseline_clear_sky_15m_mae_kwh": 22.0133,
        },
    }

    eval_results = {
        "evaluation_timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "model_type": "solarcast-e1",
        "model_role": "retrospective_expected_output_benchmark",
        "is_forecast": False,
        "disclosure": (
            "Separate, secondary retrospective analysis on the held-out test partition. "
            "Evaluated strictly once without tuning or reselection."
        ),
        "test_window": {
            "start_utc": str(t_start),
            "end_utc": str(t_end),
            "total_hours": len(test_df),
        },
        "metrics": {
            "primary_daylight": stats_primary,
            "all_daylight": stats_all_day,
            "all_hour": stats_all_hour,
        },
        "by_irradiance_bin": by_irradiance,
        "by_month": by_month,
        "comparison_with_f1_and_baseline": f1_comparison,
    }

    EVAL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EVAL_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(eval_results, f, indent=2)

    print(f"\n6. E1 evaluation report saved to: {EVAL_OUTPUT_PATH}")
    print("\nStep 4 completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
