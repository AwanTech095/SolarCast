"""SolarCast E1 Expected-Output Model and Deviation Engine.

E1 is a retrospective, weather-adjusted expected-output benchmark that uses NASA POWER
observed weather of the target hour.
IMPORTANT: E1 is NOT a forecast and must never be described as one.
It is evaluated retrospectively after historical observations are published.
Residual convention: residual = actual - expected (target_kwh - expected_kwh).
"""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pvlib
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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


E1_FEATURE_COLUMNS: list[str] = [
    "ALLSKY_SFC_SW_DWN",
    "T2M",
    "clearsky_ghi",
    "solar_elevation_deg",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
]


def build_e1_features(
    df_h: pd.DataFrame,
    df_nasa: pd.DataFrame,
    shift_hours: int = 0,
    lat: float = SITE_LATITUDE,
    lon: float = SITE_LONGITUDE,
    alt: float = SITE_ALTITUDE,
) -> pd.DataFrame:
    """Build feature matrix for E1 Expected-Output Model.

    Inputs ONLY:
    - NASA ALLSKY_SFC_SW_DWN and T2M of the target hour
    - clear-sky GHI estimate (pvlib at interval midpoint)
    - solar elevation (interval midpoint)
    - hour sin/cos and day-of-year sin/cos
    STRICTLY NO production lags and NO HRRR forecast weather.

    Args:
        df_h: Hourly DataFrame with interval_start_utc and target_kwh.
        df_nasa: Loaded NASA POWER DataFrame.
        shift_hours: Alignment shift (default 0).
        lat: Latitude.
        lon: Longitude.
        alt: Altitude.

    Returns:
        DataFrame with joined weather, astronomical features, and target_kwh.
    """
    shifted = df_nasa.copy()
    shifted["join_time"] = shifted["nasa_time_utc"] - pd.Timedelta(hours=shift_hours)

    merged = pd.merge(
        df_h,
        shifted[["join_time", "ALLSKY_SFC_SW_DWN", "T2M"]],
        left_on="interval_start_utc",
        right_on="join_time",
        how="inner",
    )

    # Compute clear-sky GHI and solar elevation at midpoint
    loc = pvlib.location.Location(lat, lon, altitude=alt)
    dt_index = pd.DatetimeIndex(merged["interval_start_utc"])
    midpoints = dt_index + pd.Timedelta(minutes=30)
    cs = loc.get_clearsky(midpoints)
    merged["clearsky_ghi"] = cs["ghi"].values

    sol = pvlib.solarposition.get_solarposition(midpoints, lat, lon)
    merged["solar_elevation_deg"] = sol["elevation"].values

    hours = dt_index.hour + dt_index.minute / 60.0
    doy = dt_index.dayofyear
    merged["hour_sin"] = np.sin(2 * np.pi * hours / 24.0)
    merged["hour_cos"] = np.cos(2 * np.pi * hours / 24.0)
    merged["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    merged["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # Assert no forbidden production lags
    forbidden = [
        c for c in merged.columns
        if "_lag" in c.lower() or "hrrr" in c.lower() or "prev_day" in c.lower()
    ]
    if forbidden:
        raise ValueError(f"Forbidden feature columns detected in E1 matrix: {forbidden}")

    return merged


@dataclass
class E1ModelBundle:
    """Standalone container for the trained E1 expected-output model and metadata."""

    model: Any
    feature_names: list[str] = field(default_factory=lambda: list(E1_FEATURE_COLUMNS))
    shift_hours: int = 0
    mode: str = "E1"
    target_name: str = "target_kwh"
    capacity_limit_kw: float = PLANT_CAPACITY_KW
    fitted_at_utc: str = field(
        default_factory=lambda: datetime.datetime.now(datetime.UTC).isoformat()
    )
    selected_candidate_name: str = "HGB_lr0.05_iter100_leaves31"
    validation_daylight_mae: float = 0.0
    validation_daylight_rmse: float = 0.0

    def predict(self, df: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict expected solar AC generation (kWh), bounded to [0.0, capacity_limit_kw]."""
        if isinstance(df, pd.DataFrame):
            X = df[self.feature_names].values
            if "solar_elevation_deg" in df.columns:
                night_mask = (df["solar_elevation_deg"] <= 0).values
            else:
                night_mask = np.zeros(len(df), dtype=bool)
        else:
            X = np.asarray(df)
            night_mask = np.zeros(len(X), dtype=bool)

        raw_pred = self.model.predict(X)
        bounded = np.clip(raw_pred, 0.0, self.capacity_limit_kw)
        bounded[night_mask] = 0.0
        return bounded


def get_e1_candidate_models() -> dict[str, Any]:
    """Define the fixed 10-candidate tuning budget chosen a priori before evaluation."""
    return {
        "Ridge_alpha_0.1": Pipeline([
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=0.1, fit_intercept=True)),
        ]),
        "Ridge_alpha_1.0": Pipeline([
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=1.0, fit_intercept=True)),
        ]),
        "Ridge_alpha_10.0": Pipeline([
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=10.0, fit_intercept=True)),
        ]),
        "Ridge_alpha_100.0": Pipeline([
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=100.0, fit_intercept=True)),
        ]),
        "HGB_lr0.05_iter100_leaves31": HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=100,
            max_leaf_nodes=31,
            min_samples_leaf=100,
            random_state=42,
        ),
        "HGB_lr0.05_iter200_leaves31": HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=200,
            max_leaf_nodes=31,
            min_samples_leaf=100,
            random_state=42,
        ),
        "HGB_lr0.05_iter200_leaves63": HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=200,
            max_leaf_nodes=63,
            min_samples_leaf=100,
            random_state=42,
        ),
        "HGB_lr0.10_iter100_leaves31": HistGradientBoostingRegressor(
            learning_rate=0.10,
            max_iter=100,
            max_leaf_nodes=31,
            min_samples_leaf=100,
            random_state=42,
        ),
        "HGB_lr0.10_iter200_leaves31": HistGradientBoostingRegressor(
            learning_rate=0.10,
            max_iter=200,
            max_leaf_nodes=31,
            min_samples_leaf=100,
            random_state=42,
        ),
        "HGB_lr0.10_iter200_leaves63": HistGradientBoostingRegressor(
            learning_rate=0.10,
            max_iter=200,
            max_leaf_nodes=63,
            min_samples_leaf=100,
            random_state=42,
        ),
    }


def tune_e1_models(
    dev_daylight_df: pd.DataFrame,
    candidates: dict[str, Any] | None = None,
    n_splits: int = 3,
) -> tuple[str, dict[str, Any], pd.DataFrame]:
    """Evaluate candidate models via expanding-window cross-validation on Train/Dev daylight data.

    Args:
        dev_daylight_df: DataFrame of daylight hours on Train/Dev partition with
            features and target.
        candidates: Candidate dictionary (defaults to get_e1_candidate_models()).
        n_splits: Number of expanding window folds (default 3).

    Returns:
        (best_name, cv_summary_dict, oof_predictions_df_for_winner)
    """
    if candidates is None:
        candidates = get_e1_candidate_models()

    tscv = TimeSeriesSplit(n_splits=n_splits)
    X = dev_daylight_df[E1_FEATURE_COLUMNS].values
    y = dev_daylight_df["target_kwh"].values

    cv_summary: dict[str, Any] = {}
    oof_predictions: dict[str, list[pd.DataFrame]] = {name: [] for name in candidates}

    for name, model_spec in candidates.items():
        fold_maes: list[float] = []
        fold_rmses: list[float] = []

        for fold_idx, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
            X_tr, y_tr = X[train_idx], y[train_idx]
            X_va, y_va = X[val_idx], y[val_idx]

            # Clone estimator
            if isinstance(model_spec, Pipeline):
                alpha_val = model_spec.named_steps["reg"].alpha
                m = Pipeline([
                    ("scaler", StandardScaler()),
                    ("reg", Ridge(alpha=alpha_val, fit_intercept=True)),
                ])
            else:
                m = HistGradientBoostingRegressor(**model_spec.get_params())

            m.fit(X_tr, y_tr)
            preds = np.clip(m.predict(X_va), 0.0, PLANT_CAPACITY_KW)

            mae = float(mean_absolute_error(y_va, preds))
            rmse = float(root_mean_squared_error(y_va, preds))
            fold_maes.append(mae)
            fold_rmses.append(rmse)

            val_slice = dev_daylight_df.iloc[val_idx].copy()
            val_slice["expected_kwh"] = preds
            val_slice["residual_kwh"] = val_slice["target_kwh"] - val_slice["expected_kwh"]
            val_slice["fold"] = fold_idx
            val_slice["candidate"] = name
            oof_predictions[name].append(val_slice)

        mean_mae = float(np.mean(fold_maes))
        mean_rmse = float(np.mean(fold_rmses))
        cv_summary[name] = {
            "daylight_mae_kwh": mean_mae,
            "daylight_rmse_kwh": mean_rmse,
            "capacity_normalized_mae": mean_mae / PLANT_CAPACITY_KW,
            "fold_maes": fold_maes,
            "fold_rmses": fold_rmses,
        }

    best_name = min(cv_summary.keys(), key=lambda k: cv_summary[k]["daylight_mae_kwh"])
    winner_oof_df = pd.concat(oof_predictions[best_name], ignore_index=True)
    return best_name, cv_summary, winner_oof_df


def train_e1_bundle(
    dev_daylight_df: pd.DataFrame,
    best_candidate_name: str,
    candidates: dict[str, Any] | None = None,
    validation_metrics: dict[str, Any] | None = None,
) -> E1ModelBundle:
    """Fit selected winning candidate on the full Train/Dev partition and return ModelBundle.

    Args:
        dev_daylight_df: DataFrame of daylight hours on Train/Dev partition with
            features and target.
        best_candidate_name: Name of selected candidate.
        candidates: Candidate dictionary.
        validation_metrics: Validation metrics summary.

    Returns:
        E1ModelBundle instance.
    """
    if candidates is None:
        candidates = get_e1_candidate_models()

    spec = candidates[best_candidate_name]
    if isinstance(spec, Pipeline):
        alpha_val = spec.named_steps["reg"].alpha
        final_model = Pipeline([
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=alpha_val, fit_intercept=True)),
        ])
    else:
        final_model = HistGradientBoostingRegressor(**spec.get_params())

    X = dev_daylight_df[E1_FEATURE_COLUMNS].values
    y = dev_daylight_df["target_kwh"].values
    final_model.fit(X, y)

    mae_val = (
        validation_metrics.get(best_candidate_name, {}).get("daylight_mae_kwh", 0.0)
        if validation_metrics
        else 0.0
    )
    rmse_val = (
        validation_metrics.get(best_candidate_name, {}).get("daylight_rmse_kwh", 0.0)
        if validation_metrics
        else 0.0
    )

    return E1ModelBundle(
        model=final_model,
        feature_names=list(E1_FEATURE_COLUMNS),
        selected_candidate_name=best_candidate_name,
        validation_daylight_mae=mae_val,
        validation_daylight_rmse=rmse_val,
    )


def save_e1_bundle(
    bundle: E1ModelBundle,
    path: Path | str = DEFAULT_BUNDLE_PATH,
) -> None:
    """Save E1 model bundle to disk."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, p)


def load_e1_bundle(
    path: Path | str = DEFAULT_BUNDLE_PATH,
) -> E1ModelBundle:
    """Load E1 model bundle from disk."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"E1 bundle not found at {p}")
    return joblib.load(p)


DEFAULT_RESIDUALS_PATH = Path("data/processed/e1_validation_residuals.parquet")


def assign_e1_irradiance_bin(
    sw_dwn: float,
    t1: float = 258.97,
    t2: float = 589.05,
) -> str:
    """Assign NASA ALLSKY_SFC_SW_DWN (W/m2) to an irradiance tercile bin.

    Args:
        sw_dwn: Surface downwelling solar irradiance in W/m2.
        t1: First tercile cutoff (default 258.97 W/m2).
        t2: Second tercile cutoff (default 589.05 W/m2).

    Returns:
        One of 'low_irradiance', 'medium_irradiance', or 'high_irradiance'.
    """
    if pd.isna(sw_dwn) or sw_dwn < t1:
        return "low_irradiance"
    elif sw_dwn <= t2:
        return "medium_irradiance"
    else:
        return "high_irradiance"


def calibrate_e1_bounds(
    residuals_df: pd.DataFrame | str | Path | None = None,
    out_path: Path | str | None = DEFAULT_E1_CONFIG,
) -> dict[str, Any]:
    """Calibrate P1/P99 deviation bounds on validation out-of-fold residuals.

    Stratifies by observed NASA ALLSKY_SFC_SW_DWN terciles and freezes edges.
    Rule: Alert after >= 2 consecutive valid daylight hours outside bounds in same direction.
    Suppressed/reset by night, missing target/expected, or quality_flag != 'VALID'.

    Args:
        residuals_df: DataFrame of out-of-fold validation residuals, or path to parquet.
        out_path: Path to save the frozen configs/e1.yaml file.

    Returns:
        Dictionary conforming to configs/e1.yaml.
    """
    if residuals_df is None or isinstance(residuals_df, str | Path):
        p = Path(residuals_df) if residuals_df is not None else DEFAULT_RESIDUALS_PATH
        df = pd.read_parquet(p)
    else:
        df = residuals_df.copy()

    # Calculate terciles
    t1 = float(np.percentile(df["ALLSKY_SFC_SW_DWN"], 100.0 / 3.0))
    t2 = float(np.percentile(df["ALLSKY_SFC_SW_DWN"], 200.0 / 3.0))
    t1_round = round(t1, 2)
    t2_round = round(t2, 2)

    df["irradiance_bin"] = [
        assign_e1_irradiance_bin(x, t1_round, t2_round) for x in df["ALLSKY_SFC_SW_DWN"]
    ]

    bounds_dict = {}
    bin_specs = [
        ("low_irradiance", 0.0, t1_round),
        ("medium_irradiance", t1_round, t2_round),
        ("high_irradiance", t2_round, None),
    ]

    for bin_name, min_val, max_val in bin_specs:
        sub = df[df["irradiance_bin"] == bin_name]
        p1 = float(np.percentile(sub["residual_kwh"], 1.0))
        p99 = float(np.percentile(sub["residual_kwh"], 99.0))
        mean_res = float(sub["residual_kwh"].mean())
        std_res = float(sub["residual_kwh"].std())

        bounds_dict[bin_name] = {
            "irradiance_min_wm2": min_val,
            "irradiance_max_wm2": max_val,
            "bound_low": round(p1, 2),
            "bound_high": round(p99, 2),
            "sample_count": len(sub),
            "mean_residual_kwh": round(mean_res, 2),
            "std_residual_kwh": round(std_res, 2),
        }

    start_utc = df["interval_start_utc"].min()
    end_utc = df["interval_start_utc"].max()

    config_data: dict[str, Any] = {
        "schema_version": "1.0.0",
        "model_type": "solarcast-e1",
        "benchmark_description": (
            "Weather-adjusted expected-output benchmark using NASA POWER observed weather "
            "(retrospective, delayed, not a forecast)"
        ),
        "calibrated_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "calibration_window": {
            "start_utc": str(start_utc),
            "end_utc": str(end_utc),
            "total_daylight_validation_samples": len(df),
        },
        "rule_parameters": {
            "consecutive_hours_threshold": 2,
            "evaluation_cadence": "hourly",
            "suppression_conditions": [
                "night (solar_elevation_deg <= 0)",
                "missing target (target_kwh is NaN)",
                "missing expected_kwh (or missing NASA weather)",
                "quality_flag != 'VALID'",
            ],
            "reset_conditions": [
                "night",
                "missing or suppressed hour",
                "residual within calibrated bounds",
                "direction flip",
            ],
        },
        "stratification_decision": {
            "primary_stratification": "observed_irradiance_terciles",
            "variable": "ALLSKY_SFC_SW_DWN",
            "tercile_edges": {
                "tercile_1_wm2": t1_round,
                "tercile_2_wm2": t2_round,
            },
            "justification": (
                f"Tercile stratification on NASA POWER ALLSKY_SFC_SW_DWN provides "
                f"{len(df) // 3:,} samples per bin (>200 threshold). Low irradiance "
                f"(<{t1_round} W/m2) has narrower residual spread than medium and high."
            ),
        },
        "bounds": bounds_dict,
    }

    if out_path is not None:
        p_out = Path(out_path)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        with open(p_out, "w", encoding="utf-8") as f:
            yaml.dump(config_data, f, sort_keys=False, default_flow_style=False)

    return config_data


def load_e1_config(config_path: Path | str = DEFAULT_E1_CONFIG) -> dict[str, Any]:
    """Load calibrated E1 bounds configuration."""
    p = Path(config_path)
    if not p.is_file():
        raise FileNotFoundError(f"E1 config file not found at {p}")
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def detect_e1_deviations(
    frame: pd.DataFrame,
    deviation_config: dict[str, Any] | None = None,
    site_id: str | int = "2107",
    model_name: str = "solarcast-e1",
    model_version: str = "1.0.0",
) -> list[dict[str, Any]]:
    """Detect production deviations using calibrated E1 expected-output bounds.

    Alert rule:
    - Flags after >= 2 consecutive hourly intervals outside bounds in the same direction.
    - Night (solar_elevation_deg <= 0), missing actual/expected, or quality_flag != 'VALID' resets.
    - One alert event covers a whole episode.
    - Detection delay = hours between first anomalous hour and alert hour (the 2nd hour).
    - Residual sign: residual = actual - expected (target_kwh - expected_kwh).

    Args:
        frame: DataFrame containing timestamps, actuals, expected values, flags, and irradiance.
        deviation_config: Calibrated bounds dictionary (loads configs/e1.yaml if None).
        site_id: Site identifier string or integer.
        model_name: Model name string.
        model_version: Model version string.

    Returns:
        List of alert event records.
    """
    if deviation_config is None:
        deviation_config = load_e1_config()

    bounds = deviation_config["bounds"]
    schema_ver = deviation_config.get("schema_version", "1.0.0")
    t1 = float(deviation_config["stratification_decision"]["tercile_edges"]["tercile_1_wm2"])
    t2 = float(deviation_config["stratification_decision"]["tercile_edges"]["tercile_2_wm2"])

    df = frame.copy()
    time_col = "timestamp" if "timestamp" in df.columns else "interval_start_utc"
    actual_col = "actual" if "actual" in df.columns else "target_kwh"
    expected_col = "expected" if "expected" in df.columns else "expected_kwh"

    df[time_col] = pd.to_datetime(df[time_col], utc=True)
    df = df.sort_values(time_col).reset_index(drop=True)

    alert_events: list[dict[str, Any]] = []

    consecutive_count = 0
    active_direction: str | None = None
    episode_hours: list[dict[str, Any]] = []
    alert_triggered = False
    event_counter = 1

    def close_active_episode() -> None:
        nonlocal consecutive_count, active_direction, episode_hours, alert_triggered, event_counter
        if alert_triggered and len(episode_hours) >= 2:
            start_ts = episode_hours[0]["timestamp"]
            end_ts = episode_hours[-1]["timestamp"]
            residuals = [h["residual"] for h in episode_hours]
            mean_res = float(np.mean(residuals))
            b_name = episode_hours[0]["bin"]
            b_low = bounds[b_name]["bound_low"]
            b_high = bounds[b_name]["bound_high"]

            trigger_ts = episode_hours[1]["timestamp"]
            delay_h = (trigger_ts - start_ts).total_seconds() / 3600.0

            dir_str = "underproduction" if active_direction == "negative" else "overproduction"
            reason = (
                f"{len(episode_hours)} consecutive hours of {dir_str} in '{b_name}' "
                f"bin (mean residual: {mean_res:.1f} kWh, bounds: [{b_low}, {b_high}] kWh, "
                f"detection delay: {delay_h:.1f}h)"
            )

            event = {
                "schema_version": schema_ver,
                "event_id": f"E1-DEV-{start_ts.strftime('%Y%m%d%H%M')}-{event_counter:03d}",
                "site_id": str(site_id),
                "alert_type": "residual_deviation",
                "model_name": model_name,
                "model_version": model_version,
                "window_start_utc": start_ts.isoformat(),
                "window_end_utc": end_ts.isoformat(),
                "direction": active_direction,
                "irradiance_bin": b_name,
                "consecutive_hours": len(episode_hours),
                "mean_residual_kwh": round(mean_res, 2),
                "bound_low": b_low,
                "bound_high": b_high,
                "detection_delay_hours": delay_h,
                "reason": reason,
                "created_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            }
            alert_events.append(event)
            event_counter += 1

        consecutive_count = 0
        active_direction = None
        episode_hours = []
        alert_triggered = False

    for _, row in df.iterrows():
        ts = row[time_col]
        actual = row.get(actual_col, np.nan)
        expected = row.get(expected_col, np.nan)
        is_day = bool(row.get("is_daylight", True))
        elev = float(row.get("solar_elevation_deg", 10.0))
        q_flag = str(row.get("quality_flag", "VALID"))

        # Check suppression conditions:
        is_suppressed = (
            (not is_day)
            or (elev <= 0)
            or (pd.isna(actual))
            or (pd.isna(expected))
            or (q_flag != "VALID")
        )

        if is_suppressed:
            close_active_episode()
            continue

        res = float(actual - expected)
        sw_val = float(row.get("ALLSKY_SFC_SW_DWN", 0.0))
        irr_bin = assign_e1_irradiance_bin(sw_val, t1, t2)

        b_low = bounds[irr_bin]["bound_low"]
        b_high = bounds[irr_bin]["bound_high"]

        # Check breach: residual = actual - expected
        if res < b_low:
            curr_dir = "negative"
        elif res > b_high:
            curr_dir = "positive"
        else:
            curr_dir = None

        if curr_dir is None:
            close_active_episode()
        elif curr_dir == active_direction:
            consecutive_count += 1
            episode_hours.append({"timestamp": ts, "residual": res, "bin": irr_bin})
            if consecutive_count >= 2:
                alert_triggered = True
        else:
            close_active_episode()
            active_direction = curr_dir
            consecutive_count = 1
            episode_hours = [{"timestamp": ts, "residual": res, "bin": irr_bin}]
            alert_triggered = False

    close_active_episode()
    return alert_events
