# SolarCast: Automated Energy Forecasting

SolarCast is an MLOps course project that forecasts next-hour AC solar energy in **kWh** for one photovoltaic site and supports checking for deviations when measured production becomes available. Its deployed Flask page demonstrates **historical replay** using archived plant data and weather forecasts; it is not connected to a live solar plant.

**Team:** Emad Rafique (23L-2604), Rabbi Awan (23L-2554), Ibrahim Moeed (23L-2602).

**Repository:** https://github.com/AwanTech095/SolarCast

**DagsHub:** https://dagshub.com/AwanTech095/SolarCast

## What is implemented

PVDAQ site 2107 meter readings and archived HRRR temperature/cloud forecasts are validated and aligned in UTC, then used for feature engineering, model training and evaluation. DVC tracks data and model artifacts; MLflow records experiments and model versions. A Flask API runs in an AWS ECS/Fargate container, and local Prometheus/Grafana monitor the API and historical replay signals. Local Airflow submits a Kubeflow candidate workflow with a separate, explicit promotion decision.

The last recorded AWS API and model check returned **model version 2** and **189.477 kWh** for site `2107`, issue time `2020-06-15T15:00:00Z`. Last observed address: [http://51.20.43.209:8000/](http://51.20.43.209:8000/). This address may change when the task is replaced and access is restricted to the configured network. Check the current AWS task address and security group if it is unreachable.

**Scope and time validity:** target interval is `[issue_time, issue_time + 1 hour)` UTC. Historical HRRR replay uses a **two-hour assumed availability delay** from forecast initialization; original release timestamps have not been established. NASA POWER provides observed weather for retrospective analysis, not future-known inputs to the core forecast. The forecast irradiance feature is a cloud-adjusted clear-sky proxy. See [data feasibility](docs/data_feasibility.md) and [model card](docs/model_card.md).

## Architecture and workflow

```text
PVDAQ plant records + archived HRRR forecasts
  -> validation, UTC alignment, hourly aggregation
  -> DVC-versioned snapshot -> feature engineering and Feast
  -> train / evaluate -> MLflow experiment and model registry
  -> approved Flask container -> ECR -> AWS ECS/Fargate
  -> forecast page + REST API -> Prometheus / Grafana

Local Airflow -> Kubeflow restore -> train -> verify -> candidate registration
                                                     -> explicit promotion decision
```

The Feast offline/online materialization and query were demonstrated locally; online Feast retrieval by the deployed API has not been demonstrated. Candidate retraining can register an eligible model but does not automatically deploy it to AWS. A local Airflow scheduled-type run and a manually supplied controlled drift run were recorded as successful. The scheduled run's logical date and actual start date differ. An always-running monitoring-to-trigger integration has not been demonstrated.

## Data and model evaluation

- **Plant:** PVDAQ System 2107, Arbuckle, California; 893 kW DC nameplate.
- **Target:** hourly AC energy in kWh. Quarter-hourly kW readings are integrated over their durations. Missing intervals are not zero production.
- **Features:** past production, calendar, solar geometry, forecast temperature/cloud cover, derived irradiance and weather availability indicators. Shared transformations are in [`src/features/preprocessing.py`](src/features/preprocessing.py).
- **Comparison:** persistence baselines, Ridge and histogram gradient boosting; three expanding-window validation folds and a later test period. Daylight MAE is the main metric.
- **Recorded historical result:** 32.69 kWh daylight MAE for gradient boosting set B vs 43.48 kWh for the clear-sky 15-minute persistence baseline on 4,387 weather-present daylight test hours. These are historical report figures, not a newly rerun score for every deployed bundle.

**Evaluation qualification:** the historical clear-sky scale used information from the full available window, including the later test period, and feasibility work inspected that period. Its effect on the historical scores is unknown; do not present that evaluation as a completely untouched holdout. Later candidate code fits the scale on an earlier training prefix. See [model card](docs/model_card.md), [model comparison](docs/model_report.md) and [final test report](docs/final_test_report.md).

## Repository map

| Location | Purpose |
| --- | --- |
| `src/data/` | PVDAQ/HRRR ingestion, validation and aggregation |
| `src/features/`, `feature_store/` | Shared transformations and Feast definitions/materialization |
| `src/models/` | Baselines, tuning, training, evaluation, model bundles, drift and deviations |
| `orchestration/` | Airflow DAG, Kubeflow graph, stages and drift-trigger adapter |
| `src/serving/` | Flask, historical forecast page, feedback, model loading and BentoML path |
| `configs/` | Data, schema, evaluation, model, monitoring and cloud settings |
| `.dvc/config`, `data/*.dvc`, `models/*.dvc`, `dvc.yaml`, `dvc.lock` | DagsHub remote, artifact pointers and historical data-quality pipeline |
| `.github/workflows/` | Tests/CI and approved AWS release workflow |
| `docker/`, `docker-compose*.yml`, `k8s/`, `infra/` | Container, local monitoring, Kubernetes and AWS deployment configuration |
| `monitoring/` | Prometheus, Grafana dashboard and alert configuration |
| `tests/`, `docs/` | Automated checks, handoff, model/data cards and evaluation guides |

The DVC pipeline validates the existing historical hourly snapshot and produces a quality summary; `dvc.yaml` and `dvc.lock` record those two stages. The separate Kubeflow graph handles candidate training and evaluation. Raw data, model binaries, credentials, virtual environments and MLflow stores are not ordinary Git commits.

## Getting started on Windows

Install Git, Python 3.11 and Docker Desktop. For the local orchestration demo, install `kubectl` and use the documented local Kubernetes/Kind setup. From PowerShell:

```powershell
git clone https://github.com/AwanTech095/SolarCast.git
Set-Location SolarCast
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-ci.txt
python -m pytest -m "not network and not artifact" -q
```

Artifact-backed workflows require the matching DVC snapshot and approved model bundle from the configured DagsHub remote. Install DVC in its own environment using `requirements-dvc.txt` and authenticate through the team's approved secure channel; do not commit credentials. After selecting the intended Git revision, use the DVC executable in that environment to run `dvc pull`. See [handoff](docs/HANDOFF.md) and [Member 2 handoff](docs/handoff_member2.md) for artifact receipt checks, environment isolation and reproduction details. Feast, Airflow/KFP and BentoML have separate dependency/runtime requirements; do not assume the core environment installs all of them.

The DVC quality pipeline can be reproduced after restoring `data/processed/hourly.parquet`. On this workstation, use the two existing environments:

```powershell
$env:Path = (Resolve-Path tmp/review_env/Scripts).Path + ';' + $env:Path
$env:DVC_SITE_CACHE_DIR = (Resolve-Path tmp/dvc_site_cache).Path
.\tmp\dvc_env\Scripts\dvc.exe repro
.\tmp\dvc_env\Scripts\dvc.exe status
```

These `tmp` environments are local conveniences, not shared artifacts: on a fresh machine install the project's Python dependencies and `requirements-dvc.txt` in separate environments, make the project Python available on `PATH`, and set a writable `DVC_SITE_CACHE_DIR`. The graph is visible in DagsHub for a Git revision containing both pipeline files. It summarizes historical quality flags; it does not train or deploy the model.

## Forecast API and demo

The API provides `GET /health`, `GET /model-info` and `POST /predict`; the root page provides a historical forecast form. Replace the last recorded address below if AWS has issued a new task IP:

```powershell
$apiAddress = '51.20.43.209:8000'
Invoke-RestMethod "http://$apiAddress/health"
Invoke-RestMethod "http://$apiAddress/model-info"
Invoke-RestMethod -Method Post -Uri "http://$apiAddress/predict" -ContentType 'application/json' -Body '{"site_id":"2107","issue_time_utc":"2020-06-15T15:00:00Z"}'
```

The recorded response included `mode: historical_replay`, `model_version: 2` and approximately `189.477` kWh. Availability and output depend on the retained snapshot and deployed model. See [`docs/aws_monitoring.md`](docs/aws_monitoring.md) for monitoring setup and [`docs/HANDOFF.md`](docs/HANDOFF.md) for local API, BentoML and Kubernetes instructions.

## Orchestration and controlled promotion

[`orchestration/dags/solarcast_candidate.py`](orchestration/dags/solarcast_candidate.py) checks runtime settings, submits the compiled pipeline and waits for it. [`orchestration/pipeline.py`](orchestration/pipeline.py) defines restore, train, verify, eligible-candidate registration and optional promotion. The weekly local Airflow schedule is Monday 02:00 UTC, with catchup disabled; it works only while the local cluster is running. Airflow does not currently demonstrate a separate scheduled raw-ingestion and validation task ahead of Kubeflow.

The controlled Airflow run `drift__DRIFT-20261206-CONTROLLED` and corresponding Kubeflow candidate run succeeded with `promote_to_champion=false`; the promotion branch was skipped. The alert was supplied as a controlled test. The adapter in `orchestration/trigger_drift.py` is not connected to a continuously verified monitoring producer. A scheduled-type run also succeeded; its logical date is not its actual start time. Check retained local records with:

```powershell
kubectl --kubeconfig tmp/solarcast-kubeconfig -n kubeflow exec deploy/solarcast-airflow -- airflow dags list-runs solarcast_candidate -o json
```

Historical workflow objects may be cleaned up. A candidate run can record artifacts and register an eligible candidate in shared MLflow; it does not by itself update the AWS service. Verify original weather availability and model lineage before approving a candidate.

## CI/CD and deployment

[`ci.yml`](.github/workflows/ci.yml) runs the configured lint, test and snapshot checks on its specified branches and pull requests. [`deploy-aws.yml`](.github/workflows/deploy-aws.yml) checks the approved model, builds an image, publishes to ECR and deploys to ECS using GitHub OIDC/IAM. Successful release run: [47574439832](https://github.com/AwanTech095/SolarCast/actions/runs/47574439832). A [prior quality-gate run](https://github.com/AwanTech095/SolarCast/actions/runs/47571237633) failed during test collection and did not deploy. Rollback logic exists in the release workflow, but a failure-triggered rollback has not been demonstrated.

**Branch safety:** a push to `m1/flask-api` triggers the AWS release workflow and can replace the running task and change its IP. The documentation/orchestration branch is `m1/candidate-orchestration`; publishing to it does not match that deployment trigger. The release workflow deploys an approved frozen version rather than automatically publishing each retrained candidate.

Runtime configuration uses environment variable **names** including `SOLARCAST_BUNDLE_PATH`, `SOLARCAST_DATA_DIR`, `SOLARCAST_KFP_HOST`, `SOLARCAST_KFP_NAMESPACE`, `SOLARCAST_PIPELINE_PACKAGE`, and, in the release workflow, `SOLARCAST_AWS_ROLE_ARN` and `DAGSHUB_USERNAME`. Required secrets/tokens are configured through the environment or GitHub secrets; never place their values in Git. Cloud artifact hashes are defined in `configs/cloud_runtime.yaml` and infrastructure templates are under `infra/`.

## Monitoring and dashboard

With Docker Desktop running, the locally hosted dashboard is [SolarCast Grafana](http://localhost:13000/d/solarcast-api/solarcast-api); [Prometheus targets](http://localhost:19090/targets) should show the AWS API target as UP. For setup and updating a changed ECS IP, follow [`docs/aws_monitoring.md`](docs/aws_monitoring.md). The API count/rate/latency graphs represent actual requests. Validation, quality and controlled-drift panels use labelled historical examples; they do not show a live plant feed.

`monitoring/alerts.yml` includes the API-down alert. The handoff records it firing against an outdated target and resolving after correction. `src/models/drift.py` and `src/models/performance_monitor.py` implement monitoring logic for input drift and delayed labels; AWS feedback persistence and continuous drift-triggered retraining are not established. CloudWatch configuration exists, but current infrastructure metrics/log evidence should be demonstrated separately.

## Evidence, guides and assessment

- [Technical report source](REPORT.md) and [report PDF](output/pdf/SolarCast_Final_Technical_Report.pdf), including architecture diagrams and supplied screenshot evidence.
- [Rubric assessment](docs/RUBRIC_ASSESSMENT.md) lists demonstrated, partial and unverified criteria without assigning speculative marks.
- [Emad's evaluation guide](docs/README_EMAD_EVALUATION.md), [Rabbi's guide](docs/README_RABBI_EVALUATION.md), [Ibrahim's guide](docs/README_IBRAHIM_EVALUATION.md).
- [Project handoff](docs/HANDOFF.md) contains commands, execution records, decisions and caveats. Some older dated entries and the original [submission audit](docs/submission_audit.md) describe earlier states; use newer evidence when they conflict.

For the live defense, show the repository/DVC metadata, DagsHub experiments and registry, the successful and failed Actions logs, Airflow/Kubeflow candidate run, AWS prediction, Grafana and Kubernetes. Explain the difference between controlled demonstrations and automatic/live operation. The local BentoML demo used a mounted Bento store; a standalone Bento-built image and its CI/CD promotion have not been established. A deliberate Kubernetes failed-container replacement and AWS rollback remain unverified.

## Security and cleanup

The demonstration uses restricted inbound access and a GitHub OIDC IAM role. The recorded API uses HTTP without application authentication or TLS; do not treat it as a public production service. An AWS budget alert was configured, but alerts are not spending caps. After evaluation, stop the API compute in AWS CloudShell:

```powershell
aws ecs update-service --region eu-north-1 --cluster solarcast-replay-Cluster-d55afvhMpWmo --service solarcast-replay-Service-lZRqC9lXmGTD --desired-count 0
```

Confirm the resource names and intended account first. S3, ECR, CloudWatch logs and other resources can still incur charges after compute stops. To stop only the local dashboard: `docker compose -f docker-compose.aws-monitoring.yml stop`.
