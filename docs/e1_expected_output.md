# SolarCast E1 Weather-Adjusted Expected-Output Benchmark

## 1. Executive Summary and Purpose

**SolarCast Mode E1** provides a retrospective, weather-adjusted expected-output baseline for PV Site 2107 (893 kW DC capacity). While **Mode F1** delivers operational day-ahead and next-hour forecasts using numerical weather prediction (HRRR) and high-frequency inverter telemetry lags, **Mode E1** answers a fundamentally different engineering question:

> *"Given the actual observed solar irradiance and ambient temperature that occurred during this target hour, how much AC energy (kWh) should the plant have produced under nominal operating conditions?"*

### Critical Architectural Boundary: Retrospective Framing
- **E1 is strictly retrospective and delayed**: It uses post-hoc observational weather data from the NASA POWER satellite-derived meteorological archive.
- **E1 is NOT a forecast**: It cannot run ahead of the target hour. In production, NASA POWER hourly products update with a 2 to 7-day latency.
- **Residual Convention**: Residuals are calculated as:
  $$\text{Residual} = \text{Actual} - \text{Expected} = y - \hat{y}_{E1}$$
  - $\text{Residual} < 0$: Underproduction (hypothesis, not tested: potential equipment fault, inverter trip, or soiling).
  - $\text{Residual} > 0$: Overproduction (hypothesis, not tested: sensor anomaly or unmodeled reflection).

---

## 2. Data Source, Coverage, and Time-Alignment Verification

### 2.1 NASA POWER Meteorological Archive
The meteorological inputs comprise hourly satellite and reanalysis observations from NASA POWER (Prediction Of Worldwide Energy Resources) covering 2017-01-01 through 2023-11-09:
- `ALLSKY_SFC_SW_DWN`: All-sky surface shortwave downward irradiance ($\text{W/m}^2$).
- `T2M`: Temperature at 2 meters above ground ($^\circ\text{C}$).

**Data Availability & Latency Assumption**: In an operational setting, historical publication and release timestamps for individual hourly records are not archived by NASA. We explicitly assume a retrospective analysis mode where E1 is evaluated only after satellite reprocessing is completed.

### 2.2 Coverage and Missing Data Handling
- **Raw Record Audit**: 60,096 hourly records from 2017 to 2023. Missing fill values (`-999.0`) were checked and replaced with `NaN`. Zero fill values were present in the site JSON files.
- **Evaluation Window Coverage (2018-07-12 to 2023-11-09)**:
  - Total hourly intervals: 46,728 hours.
  - NASA weather coverage: 46,728 / 46,728 hours (**100.00% complete**, 0 missing hours).

### 2.3 Time-Shift Alignment Analysis
Because data providers define hourly timestamps variously as interval start, interval midpoint, or interval end, time-alignment was rigorously audited on training data only (Train/Dev daylight hours, $N=18,603$) across shifts of $-2$ to $+2$ hours:

| Hour Shift | Correlation with Clear-Sky GHI | Correlation with Plant Target (kWh) | Alignment Decision |
| :--- | :---: | :---: | :--- |
| **$-2$ Hours** | 0.6079 | 0.5079 | Severe lead mismatch |
| **$-1$ Hour**  | 0.8361 | 0.7487 | Substantial lead mismatch |
| **$0$ Hours**  | **0.9399** | **0.8714** | **Optimal Alignment (Peak Correlation)** |
| **$+1$ Hour**  | 0.8531 | 0.8066 | Substantial lag mismatch |
| **$+2$ Hours** | 0.6335 | 0.6038 | Severe lag mismatch |

**Conclusion**: Correlation peaks decisively at **shift 0**, establishing that NASA POWER hourly timestamps `YYYYMMDDHH` correspond directly to the interval start in UTC (`interval_start_utc`).

---

## 3. Feature Matrix and Model Tuning

### 3.1 Feature Specification
To ensure E1 functions purely as a physical weather-to-power benchmark without autoregressive leakage:
- **Included Features**: `ALLSKY_SFC_SW_DWN`, `T2M`, `clearsky_ghi` (pvlib Ineichen clear-sky model at interval midpoint), `solar_elevation_deg`, `hour_sin`, `hour_cos`, `doy_sin`, `doy_cos`.
- **Strictly Excluded Features**: **Zero plant production lags** (`power_kw_lag_*`, `rolling_mean_*`), zero HRRR forecast features. The feature pipeline enforces an automated assertion blocking any forbidden lag or forecast column.

### 3.2 Fixed Tuning Budget (10 Candidates)
In accordance with course rules, a fixed budget of 10 candidate architectures (4 Ridge, 6 HistGradientBoosting) was declared and logged before cross-validation. Evaluation used 3-fold expanding-window cross-validation on the 80% Train/Dev partition ($N=18,603$ daylight hours):

| Rank | Candidate Architecture | Parameters | Daylight MAE (kWh) | Capacity-Norm MAE | Daylight RMSE (kWh) |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **1** | **HistGradientBoosting** | `lr=0.05, max_iter=100, leaves=31` | **55.18** | **6.18%** | **77.37** |
| 2 | HistGradientBoosting | `lr=0.05, max_iter=200, leaves=31` | 56.08 | 6.28% | 78.80 |
| 3 | HistGradientBoosting | `lr=0.10, max_iter=100, leaves=31` | 56.27 | 6.30% | 79.05 |
| 4 | HistGradientBoosting | `lr=0.05, max_iter=200, leaves=63` | 56.38 | 6.31% | 79.36 |
| 5 | HistGradientBoosting | `lr=0.10, max_iter=200, leaves=63` | 57.29 | 6.41% | 80.55 |
| 6 | HistGradientBoosting | `lr=0.10, max_iter=200, leaves=31` | 57.35 | 6.42% | 80.44 |
| 7 | Ridge Regression | `alpha=0.1` | 63.02 | 7.06% | 84.73 |
| 8 | Ridge Regression | `alpha=1.0` | 63.06 | 7.06% | 84.76 |
| 9 | Ridge Regression | `alpha=10.0` | 63.48 | 7.11% | 85.06 |
| 10 | Ridge Regression | `alpha=100.0` | 65.94 | 7.38% | 87.28 |

**Winner**: `HGB_lr0.05_iter100_leaves31` achieved the lowest daylight MAE (55.18 kWh) and was fitted on the entire Train/Dev daylight partition to create `models/solarcast_e1_bundle.joblib`.

---

## 4. Stratified Deviation Calibration (Validation Data Only)

Out-of-fold validation residuals ($N=13,950$ daylight hours across folds 1, 2, and 3) were stratified by observed irradiance terciles to account for heteroskedasticity. All edges and percentiles were computed on validation data and frozen into `configs/e1.yaml` **before** opening the test partition:

- **Tercile 1 Cutoff ($T_1$)**: $258.97\text{ W/m}^2$
- **Tercile 2 Cutoff ($T_2$)**: $589.05\text{ W/m}^2$

### Calibrated Deviation Bounds Table

| Irradiance Tercile | Irradiance Range ($\text{W/m}^2$) | Sample Count ($N$) | Mean Residual (kWh) | Std Residual (kWh) | Bound Low ($P_1$, kWh) | Bound High ($P_{99}$, kWh) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Low Irradiance** | $[0.0, 258.97)$ | 4,650 | $-2.15$ | 47.79 | **$-135.84$** | **$+163.03$** |
| **Medium Irradiance** | $[258.97, 589.05]$ | 4,650 | $+9.99$ | 91.81 | **$-272.60$** | **$+232.14$** |
| **High Irradiance** | $(589.05, \infty)$ | 4,650 | $+19.59$ | 82.78 | **$-254.42$** | **$+190.92$** |

### Operational Alert Rule
- **Alert Trigger**: Triggered when residual ($y - \hat{y}_{E1}$) falls outside calibrated bounds for **$\ge 2$ consecutive valid daylight hours in the same direction**.
- **Suppression and Reset Conditions**:
  - Night hours ($\text{solar\_elevation\_deg} \le 0$).
  - Missing actuals or missing NASA weather.
  - Non-`VALID` plant quality flag.
  - Residual returning within normal bounds.
  - Direction flip (e.g., negative to positive).

---

## 5. Held-Out Test Evaluation (Secondary Retrospective Analysis)

E1 was evaluated **strictly once** on the held-out test partition (2022-10-17 01:00:00 to 2023-11-09 23:00:00 UTC, $N=9,273$ total hours, $N=4,601$ daylight hours).

> **Final Test Partition Disclosure**: The final test partition (2022-10-17..2023-11-09) was read a second time for E1 as a separately disclosed secondary analysis of a different model, after F1's selection. No F1 decision depends on it, and E1 results must not be used to change F1.

### 5.1 Test Performance Metrics

| Evaluation Subset | Sample Count ($N$) | Daylight MAE (kWh) | Capacity-Norm MAE | Daylight RMSE (kWh) | Mean Residual (kWh) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Primary Daylight (Weather Avail)** | 4,387 | **54.86** | **6.14%** | **74.79** | $+15.22$ |
| **All Daylight Hours** | 4,601 | **56.00** | **6.27%** | **76.26** | $+15.29$ |
| **All Hours (Day + Night)** | 9,273 | **27.85** | $3.12\%$ | **53.72** | $+7.58$ |

*Generalization Check*: Train/Dev validation daylight MAE was 55.18 kWh; test primary daylight MAE was 54.86 kWh. The generalization gap is virtually zero ($-0.32$ kWh), indicating robust out-of-sample stability.

### 5.2 Performance by Irradiance Bin and Month (Test Partition)

```
Irradiance Bin Breakdown:
- Low Irradiance (< 258.97 W/m2)   : N=1,681, MAE=31.91 kWh (3.57%), RMSE=51.98 kWh, Mean Res= +6.69 kWh
- Medium Irradiance [258.97, 589.05]: N=1,583, MAE=70.49 kWh (7.89%), RMSE=90.26 kWh, Mean Res=+22.18 kWh
- High Irradiance (> 589.05 W/m2)  : N=1,337, MAE=69.13 kWh (7.74%), RMSE=83.48 kWh, Mean Res=+17.95 kWh

Monthly Daylight MAE Breakdown:
- 2022-10: 155 hrs, MAE = 47.48 kWh (5.32%)    - 2023-05: 420 hrs, MAE = 48.76 kWh (5.46%)
- 2022-11: 297 hrs, MAE = 59.07 kWh (6.61%)    - 2023-06: 437 hrs, MAE = 54.81 kWh (6.14%)
- 2022-12: 294 hrs, MAE = 54.86 kWh (6.14%)    - 2023-07: 447 hrs, MAE = 65.44 kWh (7.33%)
- 2023-01: 294 hrs, MAE = 46.16 kWh (5.17%)    - 2023-08: 421 hrs, MAE = 63.87 kWh (7.15%)
- 2023-02: 302 hrs, MAE = 53.90 kWh (6.04%)    - 2023-09: 365 hrs, MAE = 54.29 kWh (6.08%)
- 2023-03: 339 hrs, MAE = 74.70 kWh (8.36%)    - 2023-10: 345 hrs, MAE = 42.60 kWh (4.77%)
- 2023-04: 395 hrs, MAE = 53.44 kWh (5.98%)    - 2023-11:  90 hrs, MAE = 58.34 kWh (6.53%)
```

---

## 6. Comparison with F1 Champion and Operational Caveat

The table below contrasts E1 with the F1 Champion (HistGradientBoosting Set B) and the Champion Baseline (Clear-Sky Scaled 15m Persistence) on the **exact same hours**:

| Metric | E1 Expected-Output Baseline | F1 HGB Set B (Advance Forecast) | Baseline Persistence | Operational Context |
| :--- | :---: | :---: | :---: | :--- |
| **Model Type** | Retrospective Benchmark | Operational Advance Forecast | Operational Benchmark | E1 is delayed; F1 runs advance |
| **Weather Input** | NASA POWER Observed ($t$) | NOAA HRRR Forecast ($t-1$) | None (Clear-Sky Index) | E1 sees ground truth atmosphere |
| **Plant Telemetry Lags** | **None (Zero Lags)** | **15m Lag (`power_kw_lag_0m`)** | **15m Lag (`power_kw_lag_0m`)** | Telemetry persistence |
| **Primary Daylight MAE** | 54.86 kWh (6.14%) | **32.69 kWh (3.66%)** | 43.48 kWh (4.87%) | Evaluated on 4,387 identical hours |
| **All Daylight MAE** | 56.00 kWh (6.27%) | **33.48 kWh (3.75%)** | 44.24 kWh (4.95%) | Evaluated on 4,601 identical hours |
| **All Hours MAE** | 27.85 kWh | **16.67 kWh** | 22.01 kWh | Evaluated on 9,273 identical hours |

### Crucial Scientific Caveat: Why Does F1 Have Lower MAE Than E1?
In meteorological modeling, observed weather models typically outperform forecast models. Here, however, **F1 achieves substantially lower daylight MAE (32.69 kWh vs 54.86 kWh)**. 

The physical reason is **plant telemetry autoregression**:
1. F1 utilizes high-frequency inverter telemetry from 15 minutes prior to the target hour (`power_kw_lag_0m`, feature importance $+144.1\text{ kWh}$). This persistence feature reflects recent plant output, which may capture the current operating state (hypothesis, not tested: e.g., inverter availability, panel soiling, or local shading).
2. E1 uses **zero plant production history**. It models purely the weather-to-power transfer function from NASA POWER satellite-derived observations without local ground telemetry (which may miss localized ground cloud dynamics; hypothesis, not tested).
3. Therefore, **E1 and F1 must never be ranked as competing forecasters**. E1 is an expected-output baseline (what the plant *should* produce), while F1 is an operational dispatch forecast.

---

## 7. Deviation Detection Benchmark: E1 vs F1

Both detectors were evaluated under identical synthetic injection scenarios (seed 42, 20 episodes each, $\ge 12\text{h}$ separation) and natural historical outage episodes:

| Benchmark Scenario | E1 Expected-Output Detector | F1 Forecast Deviation Detector | Side-by-Side Comparison & Mechanism Notes |
| :--- | :---: | :---: | :--- |
| **Injected Bad Value (1,500 kWh for 2h)** | **100.0%** (delay 1.0h) | 90.0% (delay 1.0h) | **E1 100% vs F1 90%**: 1,500 kWh exceeds E1 bounds across all irradiance bins. |
| **Natural `SUSPECT_ZERO` Outages (43 episodes)** | **60.5%** (60.47%, delay 2.0h) | 14.0% (13.95%, delay 3.0h) | **E1 60.5% vs F1 14.0%**: Plausible mechanism (hypothesis, not tested): F1 persistence bias masks outages when `lag_0m` drops to 0 and pulls the forecast toward 0; this could be tested by evaluating F1 without lag features on the natural cases. |
| **Injected Zero Output (3h)** | 80.0% (delay 1.0h) | **95.0%** (delay 1.0h) | **E1 80% vs F1 95%**: F1 has tighter bounds in lower-sun conditions. |
| **Injected 30% Power Drop (4h)** | 0.0% (delay 0.0h) | **60.0%** (delay 1.5h) | **E1 0% vs F1 60%**: E1 bounds in medium sun are wide ($-272.6\text{ kWh}$), so a 30% drop falls inside normal bounds. |
| **Isolated Single-Hour Drop (1h)** | **100.0% compliance** (0 alerts) | **100.0% compliance** (0 alerts) | **Tied**: Both detectors strictly enforce the 2-hour persistence rule without transient false alarms. |
| **Unmodified Test False Alert Rate** | 3.69 per 1,000h (17 alerts) | **0.43 per 1,000h** (2 alerts) | **E1 3.69 vs F1 0.43 per 1,000 valid daylight hours**: E1 has an ~8.6x higher false alert rate on unmodified test hours. |

### Side-by-Side Trade-Offs (Both Costs)
Neither detector dominates across all scenarios; each carries distinct operational costs:
- **False alerts per 1,000 valid daylight hours**: E1 `3.69` vs F1 `0.43` (E1 triggers ~8.6x more false alerts).
- **Injected 30% drop detection**: E1 `0%` vs F1 `60%` (E1 misses partial 30% underproduction due to wide irradiance-bin bounds).
- **Natural `SUSPECT_ZERO` detection**: E1 `60.5%` vs F1 `14.0%` (plausible mechanism, hypothesis not tested: F1 persistence bias masks outages; testable by evaluating F1 without lag features on the natural cases).
- **Injected bad value (1,500 kWh)**: E1 `100%` vs F1 `90%`.
- **Injected zero output (3h)**: E1 `80%` vs F1 `95%`.
- **Complementary Engineering Role**: **F1** is suited for operational 1-hour ahead forecasting and detecting partial drops with low false-alert cost, while **E1** provides a retrospective, lag-free expected-output reference with higher false-alert cost.

### Natural `SUSPECT_ZERO` Methodology & Comparability
- **Episode & Window Definition**: Both `scripts/benchmark_e1_deviations.py` and `src/models/deviation.py` (`run_natural_suspect_zero_evaluation`) evaluated the same **43 contiguous `SUSPECT_ZERO` episodes** (286 hours total) across `2018-07-12..2023-11-09` (38 episodes in Train/Dev `2018-07-13..2022-06-05`; 5 episodes in Test `2022-11-01..2023-04-07`), treating `SUSPECT_ZERO` hours as `VALID` with `actual = 0.0 kWh`.
- **Bounds Used**:
  - **E1**: Frozen P1/P99 bounds from `configs/e1.yaml`, calibrated on out-of-fold validation residuals ($N=13,950$ daylight hours across expanding Folds 1–3) stratified by NASA POWER irradiance terciles.
  - **F1**: Frozen P1/P99 bounds from `configs/deviation.yaml`, calibrated on out-of-fold validation residuals ($N=13,914$ VALID daylight hours across expanding Folds 1–3) stratified by HRRR forecast cloud-cover bins.
- **Predictions (In-Sample vs Out-of-Fold)**:
  - **E1 (`60.47%`, 26/43, median delay 2.0h)**: Used `models/solarcast_e1_bundle.joblib`, which was trained on all `VALID` daylight hours of Train/Dev (`2018-07-12..2022-10-17`, excluding `SUSPECT_ZERO` rows). Thus, the 38 Train/Dev episodes (2018–2022) used **in-sample** predictions on years E1 was trained on; only the 5 Test episodes (2022–2023) were out-of-sample.
  - **F1 (`13.95%`, 6/43, median delay 3.0h)**: Although the docstring of `run_natural_suspect_zero_evaluation` in `src/models/deviation.py` mentions out-of-fold models for earlier years, the implementation calls `load_bundle(bundle_path).predict(merged)` using `models/solarcast_f1_bundle.joblib` (trained on all `VALID` daylight hours of Train/Dev `2018-07-12..2022-10-17`, excluding `SUSPECT_ZERO` rows). Thus, F1 **also** used in-sample predictions on the 38 Train/Dev episodes (2018–2022) and out-of-sample predictions only on the 5 Test episodes (2022–2023).
- **Recomputed E1 Out-of-Fold Natural-Case Result**: Recomputing E1 on the Train/Dev expanding validation folds (`TimeSeriesSplit(n_splits=3)` on `VALID` daylight hours, Folds 1–3 covering `2019-07-31..2022-10-17`, without re-reading the final test partition) yields **23 / 32 episodes detected (71.88%, 223 hours, median delay 2.0h)**; 6 earlier episodes (`2018-07..2019-07`) fall in the initial training-only window before Fold 1 validation, and 5 episodes fall in the Test partition.
- **Comparability**: The reported full-window numbers (`E1 60.47%` vs `F1 13.95%`) both mix 38 in-sample Train/Dev episodes with 5 out-of-sample Test episodes. E1's recomputed OOF number (`71.88%` on 32 validation-fold episodes, `2019-07..2022-10`) and F1's reported number (`13.95%` on 43 full-window episodes, `2018-07..2023-11`, using the full Train/Dev bundle) are **not directly comparable** because they evaluate different episode subsets and F1 was not recomputed out-of-fold.

---

## 8. Provenance and Cryptographic Lineage

- **MLflow Tracking**: Experiment `solarcast`, Run Name `e1_expected_output` (clean re-log `Run ID: 5317a7268b7944a4ad054ff5dcdcde14` on commit `30aaec2` with `git_dirty = false` and identical bundle SHA-256; original `Run ID: 6fea764103da41fea47216462954721e` on commit `9d1e062` was logged with `Working Tree Dirty = true`).
- **Git Commit**: `9d1e062` (tracked on branch `m1/e1`).
- **Feature Schema Version**: `1.1.0` (`configs/feature_schema.json`).
- **Model Bundle**: `models/solarcast_e1_bundle.joblib` (SHA-256 logged in MLflow run tags).
- **Calibrated Config**: `configs/e1.yaml` (SHA-256 logged in MLflow run tags).
