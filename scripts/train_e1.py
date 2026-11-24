"""E1 Model Training and Bundling Pipeline.

Tunes 10 fixed candidate models across 3-fold expanding-window cross-validation
on the 80% Train/Dev partition, selects the best candidate on validation daylight MAE,
fits the champion model on all valid daylight training hours, and saves the standalone
bundle to models/solarcast_e1_bundle.joblib.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.models.e1 import (
    DEFAULT_BUNDLE_PATH,
    DEFAULT_HOURLY_PATH,
    DEFAULT_WEATHER_DIR,
    build_e1_features,
    load_e1_bundle,
    load_nasa_power_data,
    save_e1_bundle,
    train_e1_bundle,
    tune_e1_models,
)


def main() -> int:
    print("=" * 80)
    print(" SOLARCAST E1 EXPECTED-OUTPUT MODEL TRAINING & BUNDLING")
    print("=" * 80)

    # 1. Load data
    print("\n1. Loading NASA POWER observed weather and plant hourly records...")
    df_nasa = load_nasa_power_data(DEFAULT_WEATHER_DIR)
    df_h = pd.read_parquet(DEFAULT_HOURLY_PATH)
    df_h["interval_start_utc"] = pd.to_datetime(df_h["interval_start_utc"], utc=True)

    win_start = pd.Timestamp("2018-07-12 00:00:00", tz="UTC")
    win_end = pd.Timestamp("2023-11-09 23:00:00", tz="UTC")

    # 2. Build feature matrix
    print("2. Building E1 feature matrix (NASA observed weather + astronomical features)...")
    df_all = build_e1_features(df_h, df_nasa, shift_hours=0)

    # Filter to evaluation window and VALID quality
    mask_win = (df_all["interval_start_utc"] >= win_start) & (
        df_all["interval_start_utc"] <= win_end
    )
    valid_mask = mask_win & (df_all["quality_flag"] == "VALID")
    valid_df = df_all[valid_mask].copy().reset_index(drop=True)

    # Strict 80/20 chronological partition
    split_idx = int(np.floor(len(valid_df) * 0.80))
    dev_df = valid_df.iloc[:split_idx].copy().reset_index(drop=True)
    test_df = valid_df.iloc[split_idx:].copy().reset_index(drop=True)

    t_dev_start = dev_df["interval_start_utc"].min()
    t_dev_end = dev_df["interval_start_utc"].max()
    t_test_start = test_df["interval_start_utc"].min()
    t_test_end = test_df["interval_start_utc"].max()

    print(f"   Train/Dev Partition (80%): {len(dev_df):,} hours ({t_dev_start} to {t_dev_end})")
    print(f"   Held-out Test (20%):       {len(test_df):,} hours ({t_test_start} to {t_test_end})")

    # Filter to daylight hours with valid NASA weather
    dev_day = (
        dev_df[dev_df["is_daylight"] & dev_df["ALLSKY_SFC_SW_DWN"].notna()]
        .copy()
        .reset_index(drop=True)
    )
    print(f"   Train/Dev daylight hours:  {len(dev_day):,} hours")

    # 3. Tune 10 candidate models
    print("\n3. Evaluating 10 fixed candidate models across 3-fold expanding CV...")
    best_name, cv_summary, oof_df = tune_e1_models(dev_day)

    print("\n   Candidate Cross-Validation Leaderboard:")
    print(f"   {'Model Candidate':<32} | {'Daylight MAE':<14} | {'Cap-MAE':<10} | {'RMSE':<12}")
    print("   " + "-" * 75)
    for name, res in sorted(cv_summary.items(), key=lambda x: x[1]["daylight_mae_kwh"]):
        print(
            f"   {name:<32} | {res['daylight_mae_kwh']:<10.2f} kWh | "
            f"{res['capacity_normalized_mae']*100:<7.2f} % | {res['daylight_rmse_kwh']:<8.2f} kWh"
        )

    win_mae = cv_summary[best_name]['daylight_mae_kwh']
    print(f"\n   >>> Selected Winner: {best_name} (MAE = {win_mae:.2f} kWh)")

    # 4. Fit final model on full Train/Dev partition
    print(
        f"\n4. Fitting final {best_name} model on all {len(dev_day):,} Train/Dev daylight hours..."
    )
    bundle = train_e1_bundle(dev_day, best_name, validation_metrics=cv_summary)

    # 5. Save bundle
    save_e1_bundle(bundle, DEFAULT_BUNDLE_PATH)
    print(f"5. Saved standalone E1 model bundle to: {DEFAULT_BUNDLE_PATH}")

    # Verify bundle load and prediction
    loaded = load_e1_bundle(DEFAULT_BUNDLE_PATH)
    test_preds = loaded.predict(dev_day.head(5))
    print(f"   Verification predict check on 5 samples: {test_preds}")

    # Save validation tuning report
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    cv_report_path = reports_dir / "e1_tuning_summary.json"
    cv_report_data = {
        "selected_candidate": best_name,
        "train_dev_daylight_samples": len(dev_day),
        "split_ratio": "80/20",
        "cv_folds": 3,
        "candidate_results": cv_summary,
    }
    cv_report_path.write_text(json.dumps(cv_report_data, indent=2), encoding="utf-8")
    print(f"6. Tuning summary saved to: {cv_report_path}")

    # Save out-of-fold validation residuals for Step 3
    oof_path = Path("data/processed/e1_validation_residuals.parquet")
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    oof_df.to_parquet(oof_path, index=False)
    print(f"7. Out-of-fold validation residuals saved to: {oof_path} ({len(oof_df):,} rows)")

    print("\nStep 2 completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
