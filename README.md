# SolarCast: Automated Solar Energy Forecasting & Monitoring

A three-member MLOps course project for building a reproducible, tested, and monitored solar-energy forecasting and deviation-detection system for PVDAQ Site 2107 (Farm Solar Array, Arbuckle, CA; 893 kW DC).

**Current Repository Status (`main` @ `de265a9`, PR #17):**
- **Implemented & Verified (Member 1):** Data ingestion and validation (`src/data/`), zero-leakage feature engineering and Feast feature store integration (`src/features/`, `feature_store/`), Mode F1 baselines and HistGradientBoosting Set B champion (`src/models/train.py`, `src/models/evaluate.py`, `src/models/bundle.py`), Mode E1 retrospective expected-output benchmark (`src/models/e1.py`), residual deviation detection (`src/models/deviation.py`), monitoring signals and chronological replay (`src/models/drift.py`, `src/models/performance_monitor.py`, `scripts/replay_monitoring.py`), and cryptographic MLflow lineage (`src/models/lineage.py`).
- **Not Yet Implemented in Repository (Members 2 & 3):** Flask serving API (`src/serving/`), Docker/Compose (`docker/`), Kubernetes manifests (`k8s/`), AWS infrastructure (`infra/`), Airflow/Kubeflow pipelines (`pipelines/`), Prometheus/Grafana dashboards (`monitoring/`), GitHub Actions CI/CD (`.github/`), DVC remote, and shared MLflow tracking server. None of these are operational yet.

## System Architecture & Modes

The project strictly separates advance forecasting, retrospective expected-output benchmarking, deviation alerting, and operational monitoring:

- **Mode F1 (Core Next-Hour Forecast):** Predicts next-hour AC active energy (kWh) over `[H, H+1h)` UTC using NOAA HRRR archived forecast weather (`tmp_c`, `tcdc_pct` with a 2-hour operational availability lag), `pvlib` clear-sky geometry/irradiance, and past-only 15-minute/hourly plant production history (`H - 15m` telemetry cutoff). **HistGradientBoosting Feature Set B** (29 features, Schema `1.1.0`) is the selected champion (`31.43 kWh` validation CV daylight MAE; `32.69 kWh` primary daylight MAE on the one-time held-out test partition). See [docs/model_card.md](docs/model_card.md) and [docs/final_test_report.md](docs/final_test_report.md).
- **Mode E1 (Retrospective Expected-Output Benchmark):** A separate retrospective benchmark (`src/models/e1.py`) using NASA POWER **observed** weather (`ALLSKY_SFC_SW_DWN`, `T2M`) and zero plant production lags. **E1 is not an advance forecast and must not replace the F1 champion or influence F1 model selection.** See [docs/e1_expected_output.md](docs/e1_expected_output.md).
- **Deviation Detection:** Compares actual production against expected output (`actual - expected`) using P1/P99 residual bounds calibrated on chronological validation folds (`configs/deviation.yaml` for F1, `configs/e1.yaml` for E1) and a 2-consecutive-hour persistence rule emitting events conforming to `configs/alert_event_schema.json` (`v1.1.0`). See [docs/deviation_detector.md](docs/deviation_detector.md).
- **Operational Monitoring:** Implemented in `src/models/drift.py` and `src/models/performance_monitor.py` (`configs/monitoring.yaml`), providing 8-feature 10-quantile PSI input drift against season-matched daylight references, delayed-label 7-day daylight MAE tracking with `label_data_outage` distinction, weather freshness monitoring, and 375-day chronological replay (`scripts/replay_monitoring.py`). See [docs/monitoring_signals.md](docs/monitoring_signals.md).

### Prediction Timing & Information-Availability Rule

At **14:00 UTC**, Mode F1 predicts the plant's energy for **[14:00, 15:00) UTC** using only HRRR forecast runs released by 14:00 UTC (`init <= H - 2h`) and plant readings available by `13:45 UTC` (`H - 15m`):

```text
forecast_available_at_utc <= prediction_issue_time_utc
weather forecast interval matches the target production interval
production_feature_available_at_utc <= prediction_issue_time_utc - 15m
```

## Data Sources (Verified for Site 2107)

| Data | Source | Status & Role |
| --- | --- | --- |
| Measured production | PVDAQ / OEDI System 2107 (`s3://oedi-data-lake/pvdaq/2023-solar-data-prize/2107_OEDI/`) | Verified target & telemetry (`2017–2023`, 893 kW DC, Arbuckle, CA, 15-min left-aligned average kW, `America/Los_Angeles` localized to UTC). See [docs/data_card.md](docs/data_card.md). |
| Forecast weather | NOAA HRRR MesoWest Zarr (`s3://hrrrzarr/`) | Verified Mode F1 input (`2018-07-12` to `2023-11-09`, 2m `TMP` and `TCDC` with 2-h lag; `DSWRF` omitted upstream, paired with `pvlib` clear-sky GHI). See [docs/data_feasibility.md](docs/data_feasibility.md). |
| Observed weather | NASA POWER Hourly Point API (`UTC`) | Verified Mode E1 retrospective benchmark & analysis (`ALLSKY_SFC_SW_DWN`, `T2M`). Not used as advance forecast input. |
| Feature store | Feast `0.68.0` (`feature_store/`) | Implemented in isolated `.venv-feast` (`features_set_b.parquet` offline, SQLite online store, zero-skew retrieval in `src/features/feast_provider.py`). See [docs/feature_store.md](docs/feature_store.md). |

## Implemented Models & Evaluation Summary

- **Chronological Split:** 80% Train/Dev (`2018-07-12` to `2022-10-17 UTC`, 37,090 valid hours, 3 expanding folds) and 20% held-out Final Test (`2022-10-17` to `2023-11-09 UTC`, 9,273 valid hours). The F1 final test partition has already been opened once under audit (`reports/final_test_audit.json`); **do not rerun `--final-test` for tuning or model selection.**
- **Mode F1 Champion (`HistGradientBoosting_Set_B`):** `31.43 kWh` validation CV daylight MAE (`+25.33%` vs. Clear-Sky Scaled 15m Persistence baseline `42.09 kWh`, `+2.52%` vs. Set A `32.24 kWh`); `32.69 kWh` primary daylight MAE (`3.66%` capacity-normalized) on final test (`+24.83%` vs. baseline `43.48 kWh`).
- **Mode E1 Benchmark (`HGB_lr0.05_iter100_leaves31`, zero lags):** `55.18 kWh` validation CV daylight MAE; `54.86 kWh` primary daylight MAE (`6.14%` capacity-normalized) on the separately disclosed secondary test evaluation.

## Planned MLOps Stack & Integration Status

| Area | Tools & Responsibility | Repository Status |
| --- | --- | --- |
| Collaboration | GitHub branches, issues, reviewed PRs | Active (`main` @ `de265a9`) |
| Data & Feature Store | Ingestion, Pandera, Feast, preprocessing | Implemented (Member 1) |
| Experiments & Lineage | MLflow tracking, registry, cryptographic hashes | Implemented locally (`mlruns/`, `src/models/lineage.py`); shared server pending (Member 2) |
| Data Versioning & CI/CD | DVC remote, Airflow/Kubeflow, GitHub Actions | Not configured / Pending (Member 2 — see [docs/handoff_member2.md](docs/handoff_member2.md)) |
| Serving & Cloud Infra | Flask API, Docker, K8s, AWS, Prometheus/Grafana | Not implemented / Pending (Member 3 — see [docs/handoff_member3.md](docs/handoff_member3.md)) |

## Team Responsibilities

| Member | Primary Responsibilities | Integration Handoff |
| --- | --- | --- |
| Emad / Member 1 — Data & ML Engineering | Data extraction, HRRR extraction and validation, features, Feast, baselines, F1/E1 training & evaluation, deviation/monitoring engines, MLflow lineage | [docs/HANDOFF.md](docs/HANDOFF.md) |
| Member 2 — MLOps & Automation | DVC remote, shared MLflow server, Airflow/Kubeflow orchestration, CI/CD (`pytest -m "not network"`, `ruff check .`) | [docs/handoff_member2.md](docs/handoff_member2.md) |
| Member 3 — Deployment & Reliability | Flask serving API, Docker/Compose, Kubernetes, AWS, Prometheus metrics & Grafana dashboards | [docs/handoff_member3.md](docs/handoff_member3.md) |

## Repository Structure

```text
SolarCast/
  configs/              # Versioned YAML/JSON configs, schemas, and data manifest
  data/                 # Raw and processed datasets (gitignored; DVC-tracked by Member 2)
  docs/                 # Data/model cards, evaluation reports, handoffs, and samples
  evidence/             # Execution records for course demonstration
  feature_store/        # Feast repo (feature_repo/) and SQLite materialization script
  models/               # Exported joblib bundles (gitignored; solarcast_f1/e1_bundle.joblib)
  notebooks/            # Exploration and Colab HRRR extraction notebook
  reports/              # JSON evaluation summaries, audit logs, and plots
  scripts/              # CLI utilities for HRRR, Feast, E1, monitoring replay, MLflow lineage
  src/
    data/               # ingestion.py, validation.py, aggregation.py, hrrr.py
    features/           # preprocessing.py, build_feature_table.py, feast_provider.py
    models/             # baselines.py, tune.py, train.py, evaluate.py, bundle.py,
                        # deviation.py, drift.py, performance_monitor.py, e1.py, lineage.py
  tests/                # Pytest suite and deterministic fixtures
```

*Planned directories not yet created in the repository:* `src/serving/`, `src/monitoring/` (standalone serving/monitoring wrappers), `pipelines/`, `docker/`, `k8s/`, `monitoring/`, `infra/`, `.github/workflows/`.

## Setup & Verification (Windows PowerShell)

**Main modeling environment (Python 3.11):**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Isolated Feast environment (avoids `numpy>=2.0` conflict with `requirements.txt`):**
```powershell
py -3.11 -m venv .venv-feast
.\.venv-feast\Scripts\pip install -r requirements-feast.txt
```

**Configuration & Credentials:**
- Copy `.env.example` to `.env` and configure tracking credentials (`MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`) when connecting to a shared MLflow server (local runs default to `file:./mlruns`).
- Non-secret pipeline and model configurations reside in `configs/`.

**Verification:**
```powershell
.\.venv\Scripts\pytest -m "not network" -q
.\.venv\Scripts\ruff check .
.\.venv-feast\Scripts\pytest tests/test_feature_store.py -q
```

## Quick Start / Running the Project

All commands below assume the repository root and raw/processed datasets obtained from Member 1's external artifact packet (transferred outside Git, SHA-256 `c7304fc10e0043c7a786da9e89e8d6245772f97d400aa17f5223346b2a576e48`, verified with `scripts/verify_artifact_packet.py`) or via DVC once Member 2 configures the remote.

**1. Data preparation and feature generation:**
```powershell
.\.venv\Scripts\python.exe -m src.data.ingestion --config configs/data.yaml
.\.venv\Scripts\python.exe -m src.data.aggregation --config configs/data.yaml
.\.venv\Scripts\python.exe scripts/hrrr_extract.py --merge
.\.venv\Scripts\python.exe -m src.features.build_feature_table
```
*(Use `scripts/hrrr_extract.py --merge` to combine pre-extracted monthly parts; full archive extraction is heavy and should not run in CI.)*

**2. Mode F1 training, dry-run evaluation, and deviation detection:**
```powershell
.\.venv\Scripts\python.exe -m src.models.train
.\.venv\Scripts\python.exe -m src.models.evaluate --dry-run
.\.venv\Scripts\python.exe -m src.models.deviation --calibrate --evaluate --log-mlflow
```
*(Always use `--dry-run` for validation checks; do not rerun `--final-test` for model selection or tuning.)*

**3. Mode E1 execution (retrospective benchmark):**
```powershell
.\.venv\Scripts\python.exe scripts/train_e1.py
.\.venv\Scripts\python.exe scripts/log_e1_mlflow.py
```
*(Secondary test-partition analysis scripts: `scripts/evaluate_e1.py` and `scripts/benchmark_e1_deviations.py`.)*

**4. Monitoring replay:**
```powershell
.\.venv\Scripts\python.exe -m scripts.replay_monitoring --log-mlflow
```

**5. Feast feature-store verification (in `.venv-feast`):**
```powershell
cd feature_store/feature_repo
..\..\.venv-feast\Scripts\feast apply
cd ..\..
.\.venv-feast\Scripts\python.exe feature_store/materialize.py --start 2023-06-01T00:00:00+00:00 --end 2023-06-15T15:00:00+00:00 --log-mlflow
.\.venv-feast\Scripts\python.exe scripts/demo_feast.py
.\.venv-feast\Scripts\pytest tests/test_feature_store.py -q
```

## Collaboration Rules & Project Documents

- Use task branches and reviewed pull requests into `main`. Keep credentials, `.env`, `.venv/`, `mlruns/`, and raw/processed `data/` out of Git commits.
- Track datasets and model bundles with DVC; commit reusable scripts, tests, and `configs/` metadata.
- **Project Plans:** [SolarCast_Project_Plan.md](SolarCast_Project_Plan.md) and [SolarCast_Project_and_Team_Plan.pdf](output/pdf/SolarCast_Project_and_Team_Plan.pdf) (this README and `docs/HANDOFF.md` supersede older NASA-lag assumptions in those plans).

## Planned API Contract (Not Yet Implemented)

Member 3 will implement the Flask serving API following the specification and sample payloads in [docs/handoff_member3.md](docs/handoff_member3.md) and `docs/samples/`:

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Service and model readiness |
| `GET /model-info` | Approved model version and schema metadata |
| `POST /predict` | Next-hour energy in kWh (`site_id`, `issue_time_utc`) with staleness/future checks |

## References & Attribution

- **PVDAQ / OEDI Dataset:** DOI `10.25984/1846021` (DOE Solar Data Prize 2023 / NREL) — [PVDAQ documentation](https://github.com/openEDI/documentation/blob/main/pvdaq.md)
- **NASA POWER Hourly API:** CC BY 4.0 — [API documentation](https://power.larc.nasa.gov/docs/services/api/temporal/hourly/)
- **NOAA HRRR Archive:** [AWS Open Data Registry](https://registry.opendata.aws/noaa-hrrr-pds/) and [NOAA HRRR documentation](https://rapidrefresh.noaa.gov/hrrr/)
