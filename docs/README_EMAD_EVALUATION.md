# SolarCast evaluation guide: Emad Rafique

**Primary focus:** data, features, model training, evaluation, Feast and MLflow. The TA can ask any member about the complete system, so start with the full flow below.

## 1. Explain SolarCast in one minute

SolarCast forecasts **next-hour AC solar energy in kWh** for PVDAQ site 2107 in California. It combines previously available plant-generation history, calendar and solar-geometry features with archived HRRR forecast temperature and cloud cover. A cloud-adjusted clear-sky calculation supplies an irradiance proxy. When actual production becomes available, the system can compare it with the forecast stored for that hour and flag substantial differences.

The deployed page runs a **historical replay**, not a live connection to the solar plant. Its archived HRRR availability time assumes a two-hour delay from model initialization; the original release times have not been verified. NASA POWER observations are for retrospective analysis, not future-known forecast inputs.

**Flow:** PVDAQ/HRRR data -> validation and UTC alignment -> DVC data versioning -> shared feature engineering and Feast -> chronological model training and evaluation -> MLflow tracking and registry -> containerized Flask API on AWS -> Prometheus/Grafana monitoring. Local Airflow and Kubeflow orchestrate candidate runs; promotion is a separate decision.

## 2. Dataset and quality: rubric 1

| Topic | What to explain | Where to show it |
| --- | --- | --- |
| Plant data | Site 2107, Arbuckle, CA; 893 kW DC nameplate. Revenue meter reports AC power in kW at 15-minute intervals. | `docs/data_card.md`, `configs/data.yaml`, `src/data/ingestion.py` |
| Target | Four valid 15-minute kW readings are integrated as sum(kW x 0.25 h) to obtain hourly kWh. | `src/data/aggregation.py` |
| Alignment | Source data uses left-aligned intervals and local civil time; normalize to UTC and preserve site and interval boundaries. | `src/data/ingestion.py`, `docs/data_card.md` |
| Quality | Missing intervals are not zero production. Invalid or suspicious records receive quality treatment instead of being silently filled. | `src/data/validation.py`, `docs/data_quality_report.md` |
| Forecast weather | HRRR provides archived temperature and cloud forecasts; model init time is not itself proof of public availability. | `src/data/hrrr.py`, `docs/data_feasibility.md` |
| Supporting weather | NASA POWER is an observational archive used in retrospective analysis, not target-hour weather known in advance. | `README.md` data plan |

**Likely question: Why not simply use NASA POWER as the next-hour input?** Its historical observations describe conditions after they occurred; using them as if they were available at issue time would leak future information. Archived forecasts are conceptually appropriate only if their actual availability time is verified.

## 3. Features and Feast: rubric 3

- `src/features/preprocessing.py`: shared transformations used to keep training and serving feature calculations consistent.
- `src/features/build_feature_table.py`: constructs the feature table from aligned inputs.
- `configs/feature_schema.json`: feature names and schema version.
- `feature_store/feature_repo/entities.py`, `features.py`, `feature_views.py` and `feature_store.yaml`: Feast entity, definitions, views, sources and store configuration.
- `feature_store/materialize.py`: offline-to-online materialization support. `src/features/feast_provider.py` contains retrieval and freshness checks.
- `tests/test_features.py` and `tests/test_feature_store.py`: feature and store checks; use the actual available tests in `tests/` if filenames differ.

**Explain:** Offline retrieval supplies historical features for training; materialization copies features to the online store for low-latency lookup. The handoff records an offline/online materialization and query demonstration. The AWS Flask deployment has not been demonstrated querying online Feast, so explain that distinction.

**Why timestamps matter:** production lags must be strictly earlier than issue time, and weather must be eligible by issue time under the stated replay assumption. The feature provider rejects future or stale values rather than silently borrowing future rows.

## 4. Training and selection: rubric 5 and 6

- `src/models/baselines.py`: persistence comparisons.
- `src/models/tune.py`, `train.py` and `evaluate.py`: tuning, fitting and evaluation; `configs/model_params.yaml` and `configs/evaluation.yaml` hold settings.
- `src/models/bundle.py`: model bundle serialization/loading. `src/models/lineage.py` records lineage.
- Development uses chronological expanding-window folds; the latest 20% of valid time was designated for the final test. Daylight MAE is the main metric; RMSE and capacity-normalized MAE add context.
- `docs/model_report.md` and `docs/final_test_report.md` record comparison results. The historical report records 32.69 kWh daylight MAE for histogram gradient boosting set B, versus 43.48 kWh for the clear-sky 15-minute persistence baseline on 4,387 weather-present daylight test hours.

**Important qualification:** `docs/model_card.md` records that the historical clear-sky scale used the full available window, including the later test period, and feasibility work inspected that period. The effect on historical scores was not measured. Do not call these results a fully untouched holdout. Later candidate code fits the scale on an earlier training prefix. The historical results also rely on the assumed HRRR availability delay.

**MLflow:** https://dagshub.com/AwanTech095/SolarCast. Explain experiments, parameters, metrics, artifacts, data/Git lineage and model registry version/approval. Shared run `cf85d30ae5ce4de3913ce7fd36c7e033` is recorded in `docs/HANDOFF.md`. The last verified AWS prediction reported model version 2; do not assume every historical score belongs to that exact deployed bundle.

## 5. Deviation and monitoring: rubric 11

`src/models/deviation.py` and `src/models/deviation_workflow.py` handle deviations; compare a **previously stored forecast** against measured output after the label arrives. A large residual is an investigation signal, not proof of plant failure. `src/models/drift.py` implements input-drift checks; `src/models/performance_monitor.py` handles later-label performance. Dashboard drift and validation examples are historical/controlled, not live plant signals. Monitoring configuration is in `configs/monitoring.yaml`.

## 6. What to show and rehearse

1. Open the GitHub repository, `docs/data_card.md`, `configs/feature_schema.json` and the Feast definitions; trace one feature from input to model.
2. Open the DagsHub MLflow experiment/registry and explain one run's parameters, metric, artifacts and version. Verify access before evaluation.
3. Show the forecast page at the current AWS IP and use site `2107`, issue time `2020-06-15T15:00:00Z`. The previously verified version 2 result was about **189.48 kWh**; this is historical replay.
4. Open the report and explain the metric, chronological split, leakage limitation and weather availability assumption.
5. Know the other team members' flows: Rabbi demonstrates orchestration and CI/CD; Ibrahim demonstrates API, AWS, Kubernetes and dashboard.

**Common Q&A:** MAE is average absolute error in kWh; RMSE penalizes large errors more. Daylight is defined using solar elevation, not the measured target, so the evaluation does not select hours by outcome. The system cannot honestly claim current real-time generation predictions without current plant telemetry, available forecast feeds and verified issue times.
