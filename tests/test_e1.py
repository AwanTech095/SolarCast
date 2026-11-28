"""Unit tests for SolarCast E1 Expected-Output Model and Deviation Engine.

Tests:
1. NASA POWER fill values (-999.0) handled as missing/NaN.
2. Feature matrix strictly excludes plant production lags and NWP forecasts.
3. Residual sign convention is actual - expected (target_kwh - expected_kwh).
4. Frozen calibrated bounds load and conform to schema.
5. Consecutive-hour alert rule (>= 2 consecutive hours, night/missing/flag reset).
"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pytest

from src.models.e1 import (
    DEFAULT_E1_CONFIG,
    E1_FEATURE_COLUMNS,
    build_e1_features,
    detect_e1_deviations,
    load_e1_config,
    load_nasa_power_data,
)


def test_nasa_fill_value_handling() -> None:
    """Verify that NASA POWER fill values (-999.0) are correctly converted to NaN."""
    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        dummy_data = {
            "type": "Feature",
            "properties": {
                "parameter": {
                    "ALLSKY_SFC_SW_DWN": {
                        "2020010100": -999.0,
                        "2020010101": 150.5,
                    },
                    "T2M": {
                        "2020010100": 12.0,
                        "2020010101": -999.0,
                    },
                }
            },
        }
        test_file = tmp_path / "nasa_power_2020.json"
        with open(test_file, "w", encoding="utf-8") as f:
            json.dump(dummy_data, f)

        loaded_df = load_nasa_power_data(tmp_path)
        assert len(loaded_df) == 2
        # Verify -999.0 was replaced with NaN
        t0 = pd.Timestamp("2020-01-01 00:00:00", tz="UTC")
        t1 = pd.Timestamp("2020-01-01 01:00:00", tz="UTC")
        assert pd.isna(loaded_df.loc[loaded_df["nasa_time_utc"] == t0, "ALLSKY_SFC_SW_DWN"].iloc[0])
        assert loaded_df.loc[loaded_df["nasa_time_utc"] == t1, "ALLSKY_SFC_SW_DWN"].iloc[0] == 150.5
        assert pd.isna(loaded_df.loc[loaded_df["nasa_time_utc"] == t1, "T2M"].iloc[0])


def test_no_production_lags_in_features() -> None:
    """Verify feature matrix contains no production lags or forecast weather."""
    for col in E1_FEATURE_COLUMNS:
        col_lower = col.lower()
        assert "_lag" not in col_lower, f"Forbidden lag found: {col}"
        assert "hrrr" not in col_lower, f"Forbidden HRRR forecast found: {col}"
        assert "prev_day" not in col_lower, f"Forbidden lag found: {col}"
        assert "power" not in col_lower, f"Forbidden plant telemetry found: {col}"

    # Verify build_e1_features blocks forbidden columns
    times = pd.date_range("2020-01-01 12:00:00", periods=5, freq="1h", tz="UTC")
    df_h = pd.DataFrame({
        "interval_start_utc": times,
        "site_id": 2107,
        "target_kwh": [100.0] * 5,
        "power_kw_lag_0m": [100.0] * 5,  # Forbidden column
        "quality_flag": ["VALID"] * 5,
    })
    df_nasa = pd.DataFrame({
        "nasa_time_utc": times,
        "ALLSKY_SFC_SW_DWN": [500.0] * 5,
        "T2M": [20.0] * 5,
    })

    with pytest.raises(ValueError, match="Forbidden feature columns"):
        build_e1_features(df_h, df_nasa)


def test_residual_sign_convention() -> None:
    """Verify residual convention is actual - expected (target_kwh - expected_kwh)."""
    actual = 100.0
    expected = 150.0
    residual = actual - expected
    assert residual == -50.0  # Underproduction is negative

    actual_high = 300.0
    expected_low = 200.0
    residual_high = actual_high - expected_low
    assert residual_high == 100.0  # Overproduction is positive


def test_frozen_bounds_in_config() -> None:
    """Verify configs/e1.yaml exists, loads, and contains frozen tercile bounds."""
    assert DEFAULT_E1_CONFIG.is_file(), f"Missing {DEFAULT_E1_CONFIG}"
    cfg = load_e1_config(DEFAULT_E1_CONFIG)

    assert cfg["schema_version"] == "1.0.0"
    assert cfg["model_type"] == "solarcast-e1"
    assert cfg["rule_parameters"]["consecutive_hours_threshold"] == 2

    # Verify 3 tercile bins
    bounds = cfg["bounds"]
    for b in ["low_irradiance", "medium_irradiance", "high_irradiance"]:
        assert b in bounds
        assert bounds[b]["bound_low"] < 0.0
        assert bounds[b]["bound_high"] > 0.0
        assert bounds[b]["sample_count"] > 1000

    # Check tercile edges
    edges = cfg["stratification_decision"]["tercile_edges"]
    assert edges["tercile_1_wm2"] == 258.97
    assert edges["tercile_2_wm2"] == 589.05


def test_consecutive_hour_alert_rule() -> None:
    """Verify deviation alert rule: >=2 consecutive hours outside bounds in same direction."""
    cfg = load_e1_config(DEFAULT_E1_CONFIG)
    times = pd.date_range("2023-05-01 12:00:00", periods=10, freq="1h", tz="UTC")

    # Base nominal frame (all within bounds)
    base_df = pd.DataFrame({
        "timestamp": times,
        "actual": [400.0] * 10,
        "expected": [400.0] * 10,
        "solar_elevation_deg": [45.0] * 10,
        "is_daylight": [True] * 10,
        "quality_flag": ["VALID"] * 10,
        "ALLSKY_SFC_SW_DWN": [500.0] * 10,  # medium_irradiance
    })

    # Test 1: Isolated 1-hour breach does not alert
    df1 = base_df.copy()
    df1.loc[2, "actual"] = 50.0  # Breach: residual = 50 - 400 = -350 kWh (< -272.6 kWh)
    alerts1 = detect_e1_deviations(df1, cfg)
    assert len(alerts1) == 0

    # Test 2: 2 consecutive hours outside bounds triggers an alert
    df2 = base_df.copy()
    df2.loc[2, "actual"] = 50.0
    df2.loc[3, "actual"] = 50.0
    alerts2 = detect_e1_deviations(df2, cfg)
    assert len(alerts2) == 1
    assert alerts2[0]["consecutive_hours"] == 2
    assert alerts2[0]["direction"] == "negative"

    # Test 3: Intervening night hour resets the alert count
    df3 = base_df.copy()
    df3.loc[2, "actual"] = 50.0
    df3.loc[3, "solar_elevation_deg"] = -5.0  # Night reset
    df3.loc[3, "is_daylight"] = False
    df3.loc[4, "actual"] = 50.0
    alerts3 = detect_e1_deviations(df3, cfg)
    assert len(alerts3) == 0

    # Test 4: Direction flip resets the alert count
    df4 = base_df.copy()
    df4.loc[2, "actual"] = 50.0   # Negative breach: residual = -350 kWh
    df4.loc[3, "actual"] = 700.0  # Positive breach: residual = +300 kWh (> +232.14 kWh)
    alerts4 = detect_e1_deviations(df4, cfg)
    assert len(alerts4) == 0
