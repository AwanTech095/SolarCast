"""SolarCast E1 Expected-Output Model and Deviation Engine.

E1 is a retrospective, weather-adjusted expected-output benchmark that uses NASA POWER
observed weather of the target hour.
IMPORTANT: E1 is NOT a forecast and must never be described as one.
It is evaluated retrospectively after historical observations are published.
Residual convention: residual = actual - expected (target_kwh - expected_kwh).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pvlib

DEFAULT_WEATHER_DIR = Path("data/raw/weather")
DEFAULT_HOURLY_PATH = Path("data/processed/hourly.parquet")
DEFAULT_EVAL_CONFIG = Path("configs/evaluation.yaml")
DEFAULT_E1_CONFIG = Path("configs/e1.yaml")
DEFAULT_BUNDLE_PATH = Path("models/solarcast_e1_bundle.joblib")

SITE_LATITUDE = 38.9963
SITE_LONGITUDE = -122.1341
SITE_ALTITUDE = 10.0
PLANT_CAPACITY_KW = 893.0


def load_nasa_power_data(
    weather_dir: Path | str = DEFAULT_WEATHER_DIR,
) -> pd.DataFrame:
    """Load all NASA POWER hourly JSON files into a continuous UTC DataFrame.

    Replaces fill values (-999.0) with NaN and parses timestamps as UTC.

    Args:
        weather_dir: Path to directory containing nasa_power_*.json files.

    Returns:
        DataFrame with columns: ['nasa_time_utc', 'ALLSKY_SFC_SW_DWN', 'T2M', 'RH2M', 'WS10M'].
    """
    p_dir = Path(weather_dir)
    files = sorted(p_dir.glob("nasa_power_*.json"))
    if not files:
        raise FileNotFoundError(f"No NASA POWER JSON files found in {p_dir}")

    records: list[dict[str, Any]] = []
    for f in files:
        with open(f, encoding="utf-8") as fp:
            data = json.load(fp)

        param = data.get("properties", {}).get("parameter", {})
        sw = param.get("ALLSKY_SFC_SW_DWN", {})
        t2m = param.get("T2M", {})
        rh = param.get("RH2M", {})
        ws = param.get("WS10M", {})
        fill = data.get("header", {}).get("fill_value", -999.0)

        for ts_str, sw_val in sw.items():
            t_val = t2m.get(ts_str)
            rh_val = rh.get(ts_str)
            ws_val = ws.get(ts_str)

            records.append({
                "nasa_timestamp_str": ts_str,
                "ALLSKY_SFC_SW_DWN": (
                    np.nan if sw_val is None or sw_val == fill else float(sw_val)
                ),
                "T2M": (
                    np.nan if t_val is None or t_val == fill else float(t_val)
                ),
                "RH2M": (
                    np.nan if rh_val is None or rh_val == fill else float(rh_val)
                ),
                "WS10M": (
                    np.nan if ws_val is None or ws_val == fill else float(ws_val)
                ),
            })

    df = pd.DataFrame(records).drop_duplicates(subset=["nasa_timestamp_str"])
    df = df.sort_values("nasa_timestamp_str").reset_index(drop=True)
    df["nasa_time_utc"] = pd.to_datetime(df["nasa_timestamp_str"], format="%Y%m%d%H", utc=True)
    return df[
        ["nasa_time_utc", "ALLSKY_SFC_SW_DWN", "T2M", "RH2M", "WS10M"]
    ].copy()


def check_nasa_alignment(
    df_nasa: pd.DataFrame,
    dev_hourly_df: pd.DataFrame,
    lat: float = SITE_LATITUDE,
    lon: float = SITE_LONGITUDE,
    alt: float = SITE_ALTITUDE,
    shifts: list[int] | None = None,
) -> pd.DataFrame:
    """Evaluate empirical time alignment between NASA hourly timestamps and plant intervals.

    Evaluated on TRAINING DATA ONLY (Train/Dev partition) on daylight hours.
    Tests shifts of -2, -1, 0, +1, +2 hours.

    Args:
        df_nasa: Loaded NASA POWER DataFrame.
        dev_hourly_df: Training partition hourly DataFrame.
        lat: Site latitude.
        lon: Site longitude.
        alt: Site altitude.
        shifts: List of integer shifts in hours (defaults to [-2, -1, 0, 1, 2]).

    Returns:
        DataFrame with correlation results for each tested shift.
    """
    if shifts is None:
        shifts = [-2, -1, 0, 1, 2]

    # Compute midpoint clear-sky GHI
    loc = pvlib.location.Location(lat, lon, altitude=alt)
    dt_index = pd.DatetimeIndex(dev_hourly_df["interval_start_utc"])
    midpoints = dt_index + pd.Timedelta(minutes=30)
    cs = loc.get_clearsky(midpoints)

    df_eval = dev_hourly_df.copy()
    df_eval["clearsky_ghi"] = cs["ghi"].values

    # Filter to daylight hours
    mask_day = df_eval["is_daylight"] & (df_eval["solar_elevation_deg"] > 0)
    daylight_df = df_eval[mask_day].copy().reset_index(drop=True)

    results: list[dict[str, Any]] = []
    for shift in shifts:
        shifted = df_nasa.copy()
        # shift s: shifted join_time = nasa_time_utc - s hours
        shifted["join_time"] = shifted["nasa_time_utc"] - pd.Timedelta(hours=shift)

        merged = pd.merge(
            daylight_df,
            shifted[["join_time", "ALLSKY_SFC_SW_DWN", "T2M"]],
            left_on="interval_start_utc",
            right_on="join_time",
            how="inner",
        )

        valid = merged.dropna(subset=["ALLSKY_SFC_SW_DWN", "clearsky_ghi", "target_kwh"])
        corr_cs = float(valid["ALLSKY_SFC_SW_DWN"].corr(valid["clearsky_ghi"]))
        corr_target = float(valid["ALLSKY_SFC_SW_DWN"].corr(valid["target_kwh"]))

        results.append({
            "shift_hours": shift,
            "corr_clearsky_ghi": corr_cs,
            "corr_target_kwh": corr_target,
            "sample_count": len(valid),
        })

    return pd.DataFrame(results)


def compute_nasa_coverage(
    df_nasa: pd.DataFrame,
    start_utc: str | pd.Timestamp = "2018-07-12 00:00:00",
    end_utc: str | pd.Timestamp = "2023-11-09 23:00:00",
) -> dict[str, Any]:
    """Compute NASA POWER weather coverage and missing hours in the evaluation window.

    Args:
        df_nasa: NASA POWER DataFrame.
        start_utc: Start of evaluation window (UTC).
        end_utc: End of evaluation window (UTC).

    Returns:
        Dictionary of coverage metrics.
    """
    t_start = pd.Timestamp(start_utc, tz="UTC")
    t_end = pd.Timestamp(end_utc, tz="UTC")

    total_hours = int((t_end - t_start).total_seconds() / 3600) + 1
    nasa_win = df_nasa[
        (df_nasa["nasa_time_utc"] >= t_start) & (df_nasa["nasa_time_utc"] <= t_end)
    ].copy()

    valid_sw = nasa_win["ALLSKY_SFC_SW_DWN"].dropna()
    valid_t2m = nasa_win["T2M"].dropna()

    missing_sw = total_hours - len(valid_sw)
    missing_t2m = total_hours - len(valid_t2m)

    return {
        "start_utc": str(t_start),
        "end_utc": str(t_end),
        "total_window_hours": total_hours,
        "nasa_records_in_window": len(nasa_win),
        "valid_allsky_sw_hours": len(valid_sw),
        "missing_allsky_sw_hours": missing_sw,
        "allsky_sw_coverage_pct": round(len(valid_sw) / total_hours * 100.0, 4),
        "valid_t2m_hours": len(valid_t2m),
        "missing_t2m_hours": missing_t2m,
        "t2m_coverage_pct": round(len(valid_t2m) / total_hours * 100.0, 4),
        "publication_timing_assumption": (
            "Exact historical publication and release timestamps of NASA POWER hourly data "
            "are not recorded in the source files. NASA POWER updates with a multi-day lag "
            "(~2-3 days for meteorological and ~5-7 days for solar irradiance). This data is "
            "retrospective and must NOT be used as advance forecast inputs."
        ),
    }
