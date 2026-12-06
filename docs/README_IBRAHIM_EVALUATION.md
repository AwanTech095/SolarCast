# SolarCast evaluation guide: Ibrahim Moeed

**Primary focus:** Flask/BentoML serving, Docker, AWS, Kubernetes, monitoring and reliability. The evaluator can ask each student about every component.

## 1. Explain the end-to-end system

SolarCast predicts the next hour's solar AC energy in kWh for PVDAQ site 2107. The inputs combine prior plant readings, calendar/solar features and archived HRRR temperature/cloud forecasts with a derived clear-sky irradiance proxy. Data is validated and tracked with DVC, features are built and tested, models are trained/evaluated and tracked in MLflow, and an approved model is served by Flask in an AWS container. Prometheus/Grafana show service and historical monitoring signals. Airflow/Kubeflow run a separate candidate pipeline with explicit promotion.

The live website is a **historical-replay interface**, not a live plant connection. Historical HRRR release times are not established: replay assumes a two-hour availability delay. NASA POWER is supporting retrospective data rather than an advance target-hour input. This distinction matters when describing model usefulness and limitations.

## 2. Flask and request flow: rubric 8

| Component | Role | Location |
| --- | --- | --- |
| Forecast page | Lets a user request an available historical site/hour forecast | `src/serving/static/index.html` |
| Flask application | Validates requests, loads the configured model and returns forecasts | `src/serving/app.py` |
| Model loading/lineage | Approved registry or bundle identity and metadata | `src/serving/registry.py`, `src/models/bundle.py` |
| Historical forecast records | Stores forecasts for later feedback | `src/serving/forecast_store.py` |
| Feedback | Joins later actual measurements to forecasts for evaluation/deviations | `src/serving/feedback.py`, `src/models/deviation.py` |
| Cloud startup | Retrieves/configures the cloud runtime's expected artifacts | `src/serving/cloud_bootstrap.py`, `configs/cloud_runtime.yaml` |

Endpoints: `GET /health`, `GET /model-info`, `POST /predict`. The last verified IP was http://51.20.43.209:8000/; an ECS replacement can change it, and network access is restricted to the configured client address.

From PowerShell, with the current address substituted if needed:

```powershell
Invoke-RestMethod 'http://51.20.43.209:8000/health'
Invoke-RestMethod 'http://51.20.43.209:8000/model-info'
Invoke-RestMethod -Method Post -Uri 'http://51.20.43.209:8000/predict' -ContentType 'application/json' -Body '{"site_id":"2107","issue_time_utc":"2020-06-15T15:00:00Z"}'
```

Previously, this request returned approximately **189.48 kWh**, model version **2**, and `historical_replay`. The target interval is 15:00-16:00 UTC on that historical date. A forecast output is energy for that hour, not instantaneous power.

## 3. Docker and BentoML: rubric 8

- `docker/cloud.slim.Dockerfile` describes the cloud API image; `docker/api.Dockerfile` is another API build configuration. The cloud image is stored in ECR and runs on ECS/Fargate.
- `docker-compose.aws-monitoring.yml` runs local Prometheus, Grafana and a historical metrics service. `docker-compose.yml` is for local multi-service integration.
- `src/serving/bento_service.py` and `docker/bento.Dockerfile` contain the additional BentoML serving path. The handoff records a local Bento served using a mounted Bento store. A standalone Bento-built image and its CI/CD promotion were not established; describe the demonstrated scope accurately.
- Flask remains the required API; BentoML is an additional serving demonstration. Hugging Face is not necessary for this tabular regression model.

## 4. AWS and release: rubric 9

ECR stores the container image, S3 holds selected model/data artifacts, and ECS/Fargate hosts the API. CloudFormation templates and IAM configuration are under `infra/`; cloud runtime settings are in `configs/cloud_runtime.yaml`. GitHub Actions release run `47574439832` was recorded as successful with OIDC-based AWS authentication; a subsequent historical prediction was independently checked. `.github/workflows/deploy-aws.yml` deploys the approved frozen model and includes failure rollback logic, but rollback has not been demonstrated.

An AWS budget alert was configured; it is not a spending cap. The recorded service is HTTP without application authentication and is restricted by a network rule. Do not expose credentials or secret values when presenting. CloudWatch configuration exists, but the submission audit did not establish a current metrics/logs demonstration.

## 5. Kubernetes: rubric 10

`k8s/api-demo.yaml` contains the local inference Deployment and Service, including health probes. Kubernetes routes service traffic to ready replicas; probes help keep unavailable containers out of normal routing and support restarts. The handoff records scaling to two ready replicas and service endpoints. A deliberate failed-container replacement was not confirmed in the audit.

```powershell
kubectl --kubeconfig tmp/solarcast-kubeconfig get deployments,services,pods
```

The local cluster and resources must be running for this command to show live results. Scaling a local demo does not prove AWS autoscaling or uninterrupted production operation.

## 6. Grafana, Prometheus and alerts: rubric 11

- Grafana dashboard: http://localhost:13000/d/solarcast-api/solarcast-api
- Prometheus targets: http://localhost:19090/targets
- Configuration: `monitoring/prometheus-aws.yml`, `monitoring/alerts.yml`, `monitoring/grafana/dashboards/solarcast.json`.
- The local monitoring services require Docker Desktop. The Prometheus AWS target is configured through `tmp/aws-monitoring/aws.json`; if ECS replaces the task, update that file with its current IP. Detailed commands: `docs/aws_monitoring.md`.
- API request counts, rates and latency describe requests made to the deployed API. Historical validation, data-quality and drift panels show labelled replay examples, not current plant telemetry. Six replay requests were sent in the last documented dashboard check; all four targets were UP then.
- `SolarCastApiDown` is configured to alert when the API scrape target remains down. The handoff records it firing for an outdated IP and resolving after correction. Check current state and do not intentionally interrupt the evaluation deployment.
- `src/models/drift.py` and `configs/monitoring.yaml` define PSI-based drift conditions; `src/models/performance_monitor.py` handles delayed ground-truth performance. The drift-trigger adapter is not attached to a continuously verified monitoring producer.

## 7. Other components and questions

- Emad can show `src/data/`, `src/features/`, Feast and `src/models/`; learn why 15-minute kW is integrated to hourly kWh, why time is UTC, and why missing production is not zero.
- Rabbi can show `orchestration/dags/solarcast_candidate.py`, `orchestration/pipeline.py`, GitHub Actions, DVC and the controlled successful candidate run. The first weekly scheduled execution has not been observed; explicit promotion was skipped in the controlled test.
- MLflow at https://dagshub.com/AwanTech095/SolarCast records model runs and versions. Historical model results and the test-window scaling qualification appear in `docs/final_test_report.md` and `docs/model_card.md`.
- Forecast and deviation outputs are decision-support signals. A large deviation could come from weather, model error, missing data or plant behavior; it does not prove equipment failure.

## 8. Demo order

1. Open the AWS forecast page, explain historical replay, request the example hour and identify kWh and version.
2. Show `/health` and `/model-info`; explain input validation and response handling.
3. Open Grafana and show the API request count, latency and historical panels; explain what each actually measures.
4. Show the local Kubernetes deployment, service, replicas and probes if the cluster is available.
5. Open the successful CI/CD log, describe ECR/ECS/S3 and demonstrate the separate Airflow/Kubeflow candidate run without changing the production model.
6. Discuss access restrictions, AWS budget/cleanup, no live plant feed, assumed HRRR timing and the model's historical evaluation caveat.
