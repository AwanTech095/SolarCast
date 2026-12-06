# SolarCast: project lead's evaluation playbook

This guide is for understanding and presenting the complete project. Recheck live services before the evaluation: a previous successful run is evidence of that run, not a guarantee that the service is up now. Screenshots are backups, not proof of a live demonstration.

## 1. Opening explanation: learn this first

> SolarCast predicts the next hour of solar energy production in kilowatt-hours for one solar site. We use past generation, calendar and solar-position features, and archived weather forecasts. We validate and version the data, train and compare models, track experiments in MLflow, and serve an approved model through a Flask API on AWS. Airflow and Kubeflow orchestrate candidate training, while Prometheus and Grafana show service and historical monitoring data. Our deployed demo replays historical data; it is not a live plant connection.

**Important weather detail:** In the historical replay we assume a two-hour delay between HRRR model initialization and availability. The original publication time of each file has not been verified. NASA POWER supplies observed weather for retrospective analysis; it is not future-known forecast input.

## 2. Follow one prediction from beginning to end

### Step 1: Identify the problem and target

The site is PVDAQ System 2107, in Arbuckle, California. At an issue hour such as 15:00 UTC, the target is AC energy produced during 15:00-16:00 UTC. Energy is measured in **kWh**, while instantaneous power is measured in **kW**.

The meter readings are 15-minute AC power observations. For four valid quarter-hour readings, hourly energy is `sum(power_kW × 0.25 hours)`. Missing readings must not be treated as zero production. The source uses local civil time and left-aligned intervals; ingestion normalizes timestamps to UTC.

- Show: `docs/data_card.md`, `configs/data.yaml`, `src/data/ingestion.py`, `src/data/aggregation.py`, `src/data/validation.py`.
- Likely question: **Why forecast solar energy?** Production changes with weather and time, so advance estimates help planning; deviation signals can prompt investigation.
- Likely question: **Why not multiple sites?** This prototype uses one site with available public meter metadata and corresponding weather; results cannot be generalized to all sites without further validation.

### Step 2: Add weather and construct usable features

The model uses archived HRRR temperature and cloud-cover forecasts, past production, time-of-day and solar geometry. Cloud cover adjusts a clear-sky irradiance estimate: this is a **derived irradiance proxy**, not direct future observed irradiance. NASA POWER observations can support retrospective analysis but must not be treated as target-hour inputs already known at prediction time.

At each historical issue time, the replay policy admits forecast weather only if its *assumed* availability is no later than the issue time. Lag and rolling features use earlier production observations. This is designed to limit leakage, but the two-hour HRRR release assumption still needs independent verification.

- Show: `src/data/hrrr.py`, `src/features/preprocessing.py`, `src/features/build_feature_table.py`, `configs/feature_schema.json`, `docs/data_feasibility.md`.
- Q: **Why is the HRRR assumption important?** A weather forecast for the target hour is only useful for an advance prediction if it was actually available at issue time. Initialization time is not necessarily publication time.
- Q: **Why not use today's forecast page for 2026?** The deployed interface uses a stored historical data snapshot, not current plant telemetry or a live weather pipeline.

### Step 3: Version data and features

Git tracks code, configs and DVC pointer files. DVC identifies large raw, processed and model artifacts by content and uses a DagsHub remote for shared storage. To recover an earlier dataset, select the matching Git revision and restore the corresponding DVC artifacts; do this in a safe separate checkout, not by switching the demo environment during evaluation.

Feast defines feature entities, feature views, sources and offline/online stores. The offline store supports historical retrieval for training; materialization makes features available to an online store. The handoff records offline and online retrieval demonstrations; the AWS API has not been demonstrated using online Feast retrieval.

- Show: `.dvc/config`, `data/raw.dvc`, `data/processed.dvc`, `models/solarcast_f1_bundle.joblib.dvc`, `feature_store/feature_repo/`, `feature_store/materialize.py`, `src/features/feast_provider.py`.
- `dvc.yaml` and `dvc.lock` now define a real two-stage historical data-quality pipeline: produce validated quality metrics, then summarize them. It does not train the model; candidate training is the separate Kubeflow workflow.
- Q: **What if two branches conflict on a .dvc file?** Resolve which data version is intended, restore or regenerate it, update the pointer and verify the result before committing. Do not claim a particular conflict was demonstrated without evidence.

### Step 4: Train, compare and track models

The project uses time-ordered validation: expanding windows within the earlier development period and a later test period. Past-only production features help prevent future leakage. Baselines include persistence; the team compared Ridge regression and histogram gradient boosting with different feature sets. Daylight MAE is the primary metric; RMSE and capacity-normalized error add context.

The historical report records a **32.69 kWh daylight MAE** for gradient boosting feature set B, against **43.48 kWh** for clear-sky 15-minute persistence, on 4,387 weather-present daylight test hours. These are recorded historical results, not a freshly verified score for every deployed bundle.

**Evaluation qualification:** The model card reports that a historical clear-sky scaling value used the full available window, including the later test period, and feasibility work inspected that period. Its effect on those scores was not measured, so the historical test should not be described as fully untouched. Newer candidate code uses an earlier training prefix for its scale.

MLflow stores experiment runs, parameters, metrics and artifacts, and its registry identifies model versions. The supplied registry screenshot shows versions 1-4, with version 2 marked champion at capture time. The deployed API returned model version 2 in the recorded prediction.

- Show: `src/models/baselines.py`, `tune.py`, `train.py`, `evaluate.py`, `bundle.py`, `configs/model_params.yaml`, `docs/final_test_report.md`, `docs/model_card.md`; DagsHub Experiments and Models screens.
- Q: **What is MAE?** The mean absolute difference between forecasts and actual energy, in kWh. RMSE squares errors before averaging and penalizes larger errors more.
- Q: **Why time split instead of random split?** To evaluate on later data and reduce the risk of using future observations to train a model evaluated on earlier time.
- Q: **Why compare with a baseline?** To check whether the added model complexity improves on a simple practical alternative.

### Step 5: Automate a candidate pipeline

Airflow is the scheduler/coordinator. The local DAG checks runtime settings, submits a compiled Kubeflow pipeline through the SDK and waits for it. Kubeflow executes a component graph: restore snapshot, train, verify, and conditionally register an eligible candidate. Promotion requires an explicit flag; a candidate is not automatically the production model.

The local DAG is configured for Mondays at 02:00 UTC. The retained screenshot shows a successful scheduled-type run, but its logical date and actual start differ. A controlled synthetic alert also launched a successful candidate run with promotion disabled. The current Airflow task graph does not separately demonstrate scheduled raw-data ingestion/quality checks before KFP, and a continuously running monitor that automatically invokes the adapter has not been verified.

- Show: `orchestration/dags/solarcast_candidate.py`, `orchestration/kfp_client.py`, `orchestration/pipeline.py`, `orchestration/stages.py`, `orchestration/trigger_drift.py`.
- Q: **Why use both Airflow and Kubeflow?** Airflow coordinates schedule and submission; Kubeflow represents and executes the containerized ML component graph. Explain the specific task boundaries rather than implying both tools repeat all stages.
- Q: **Does successful retraining change the AWS model?** No. The controlled candidate used promotion false, and the approved AWS release is a separate workflow.

### Step 6: Test, release and serve

The repository has unit, data, feature, model, API and integration checks under `tests/`. GitHub Actions installs dependencies and applies quality checks. The approved-release workflow verifies the frozen approved model, builds an image, pushes it to ECR and updates ECS using GitHub OIDC/IAM. Successful release run: `47574439832`; earlier run `47571237633` failed in quality checks and deployment was skipped. Rollback logic exists but an actual failure-triggered rollback was not demonstrated.

The required Flask API provides `GET /health`, `GET /model-info` and `POST /predict`. The forecast page sends a request for an available historical site and issue hour. The recorded `2020-06-15T15:00:00Z` request returned about 189.477 kWh, version 2. An AWS Fargate task runs the container; ECR stores the image and S3 supplies selected artifacts. The task's public IP can change. The separately demonstrated BentoML service used a mounted Bento store; standalone Bento-built image promotion is not established.

- Show: `tests/`, `.github/workflows/ci.yml`, `.github/workflows/deploy-aws.yml`, `src/serving/app.py`, `src/serving/static/index.html`, `docker/cloud.slim.Dockerfile`, `infra/`.
- Q: **What is a quality gate?** A required test or model criterion that blocks progression when it fails. The CI failure evidence shows the deployment job was skipped.
- Q: **What is the difference between a candidate and champion?** A candidate is evaluated for eligibility; the champion is the approved registry alias used for serving. Updating a candidate does not by itself deploy it.
- Q: **What happens on rollback?** The workflow contains logic to restore the prior ECS task definition if deployment fails; do not claim a live rollback was demonstrated.

### Step 7: Monitor and use feedback

Prometheus scrapes metrics; Grafana visualizes API status, request rates/counts, errors and latency. The dashboard also contains labelled **historical** validation, quality and controlled drift examples. The API-down alert is configured and a prior stale-target firing/resolution was recorded. A stale IP can make the alert fire even when an ECS replacement is healthy.

For model feedback, compare a forecast stored at issue time with actual output after the label is available. Large residuals are investigation signals; they can arise from weather, missing data, model error or plant conditions and do not prove equipment failure. `src/models/drift.py` checks distribution changes; a persistent threshold policy is configured. The continuous trigger/feedback path in the deployed AWS service has not been established.

- Show: `monitoring/prometheus-aws.yml`, `monitoring/alerts.yml`, `monitoring/grafana/dashboards/solarcast.json`, `src/models/drift.py`, `src/models/deviation.py`, `src/serving/feedback.py`.
- Q: **Are the dashboard bars live accuracy?** No. The validation and quality/drift examples are labelled historical or controlled replay; service request/latency series reflect actual API traffic.
- Q: **Is an alert itself automatic retraining?** No. The controlled alert was manually supplied to the adapter; the always-running monitoring-to-trigger integration has not been verified.

## 3. Before joining: open and arrange everything

Prepare on the same computer and network that will be used for screen sharing. Sign in in advance, open every tab below and check it loads. Pin tabs in this order; keep the report and screenshots available locally as backups.

1. **Project README, correct branch:** https://github.com/AwanTech095/SolarCast/tree/m1/candidate-orchestration — open the README and architecture. This is the documentation branch; do not push to `m1/flask-api` during the demo because it triggers an AWS release.
2. **Report PDF:** `output/pdf/SolarCast_Final_Technical_Report.pdf` — open to the architecture diagrams and evidence appendix. `docs/RUBRIC_ASSESSMENT.md` is your private checklist.
3. **Forecast page:** last observed http://51.20.43.209:8000/ — confirm current IP, access, site 2107, an available historical hour, and generate one prediction. Keep the result displayed. The IP may change and ingress is network restricted.
4. **API metadata:** open `/health` and `/model-info` on the same current IP in separate tabs; confirm before joining.
5. **Grafana:** http://localhost:13000/d/solarcast-api/solarcast-api — sign in and check panels. This dashboard runs locally and requires Docker. Open http://localhost:19090/targets and http://localhost:19090/alerts in separate tabs. Historical bars and live request metrics have different meanings.
6. **DagsHub/MLflow:** https://dagshub.com/AwanTech095/SolarCast — open experiment list, an individual run with parameters/metrics/artifacts, and `solarcast-f1` model versions in separate tabs. Do not attribute one run's metrics to a version without verifying its registry link.
7. **Successful CI/CD:** https://github.com/AwanTech095/SolarCast/actions/runs/47574439832 — open the green quality and deployment jobs.
8. **Failed quality check:** https://github.com/AwanTech095/SolarCast/actions/runs/47571237633 — open the failure and show that deployment was skipped.
9. **Kubeflow:** in a PowerShell window run `kubectl --kubeconfig tmp/solarcast-kubeconfig -n kubeflow port-forward svc/ml-pipeline-ui 18080:80`, leave it running, and open http://localhost:18080. Open the SolarCast experiment and successful run or graph. Kubeflow run metadata may remain even when the corresponding Kubernetes workflow object was cleaned up.
10. **Airflow evidence:** keep the successful run output open in a terminal, or open the supplied `ss/airflow_evidence.png`. Use the command below before joining; local cluster state may change.
11. **Kubernetes:** keep the deployment/service/probe YAML and live replica/endpoint output open if available. The supplied `ss/kubeflow_pods_services_deployemnts.png` shows 0/0 replicas, so it is not evidence of active scaling. Earlier two-ready-replica results are recorded in the handoff.
12. **Feast:** open feature definitions and the local online/offline retrieval output or prior evidence. The handoff describes `.\.venv-feast\Scripts\python -m scripts.demo_feast`; run only if the environment and data are ready, and check what it reports before relying on it.
13. **AWS console:** keep ECS service/task, ECR image, S3 artifact location, CloudWatch logs/metrics, IAM role and budget pages open if accessible. Confirm account/region and avoid revealing secrets. Do not restart or redeploy the service to prepare screens.
14. **Code in VS Code:** open a window with `src/data/validation.py`, `src/features/preprocessing.py`, `feature_store/feature_repo/feature_views.py`, `src/models/train.py`, `orchestration/dags/solarcast_candidate.py`, `orchestration/pipeline.py`, `.github/workflows/deploy-aws.yml`, `src/serving/app.py`, `k8s/api-demo.yaml` and `monitoring/alerts.yml` in tabs.
15. **Backups:** keep the `ss/` folder and the report appendix open. The forecast screenshots show an empty result and the Kubernetes screenshot shows 0/0 replicas; they cannot substitute for live prediction and scaling evidence.

Useful read-only PowerShell checks from the project directory:

```powershell
Invoke-RestMethod 'http://51.20.43.209:8000/health'
Invoke-RestMethod 'http://51.20.43.209:8000/model-info'
Invoke-RestMethod -Method Post -Uri 'http://51.20.43.209:8000/predict' -ContentType 'application/json' -Body '{"site_id":"2107","issue_time_utc":"2020-06-15T15:00:00Z"}'
kubectl --kubeconfig tmp/solarcast-kubeconfig -n kubeflow exec deploy/solarcast-airflow -- airflow dags list-runs solarcast_candidate -o json
kubectl --kubeconfig tmp/solarcast-kubeconfig get deployments,services,pods
```

Replace the IP if AWS changed it. The POST generates a real demo request and changes API request metrics; the other checks are read-only. Do not present old output as a fresh live check.

## 4. Rubric-to-screen quick map

| Rubric | Marks | Open first | What the evaluator is looking for |
| --- | ---: | --- | --- |
| Problem, data and modular ML | 6 | README, data card, validation and feature code | Suitable dataset, cleaning, split, reusable code and explanation |
| Git, DVC, DagsHub | 9 | Git history, `.dvc/config`, pointer files, DagsHub | Branches, artifact tracking, recovery and conflict handling |
| Feast | 6 | Feature repo and offline/online query evidence | Entities, timestamps, retrieval, materialization and tests |
| Airflow | 6 | DAG and run history | Dependencies, validation, KFP trigger, schedule, logs and retries |
| Kubeflow | 6 | KFP graph and run | Components, inputs/outputs, training, evaluation and registry handoff |
| MLflow | 9 | Experiment detail and model registry | Parameters, metrics, artifacts, lineage, comparison and version |
| Testing and CI/CD | 12 | Successful and failed Actions runs; `tests/` | Tests, gates, build/push/deploy, secure auth and scanning |
| Docker, Flask, BentoML | 10 | Forecast page, API tabs, Dockerfile, Bento evidence | Working endpoints, validation, containers and Bento demonstration |
| AWS | 12 | Live forecast plus ECS/ECR/S3/CloudWatch/budget tabs | Valid prediction, deployment, storage, secure access and cost controls |
| Kubernetes | 6 | Deployment/Service YAML and replica output | Service, probes, replicas, replacement and routing explanation |
| Monitoring/retraining | 6 | Grafana, Prometheus alerts, candidate run | Requests/errors/latency, drift/feedback, alert and retraining decision |
| Security/ethics | 2 | IAM/security group and risk section of report | Credentials, access, safe data use, limitations and risk mitigations |
| Documentation/demo/defense | 10 | README, report, diagrams, member guides | Reproduction, evidence, smooth demo and each member's understanding |

These marks are the rubric maxima, not predicted scores. Areas such as pre-KFP ingestion validation, vulnerability scanning, failed-container replacement, continuous drift-triggering, CloudWatch evidence and tested rollback have gaps or unverified evidence; see `docs/RUBRIC_ASSESSMENT.md`.

## 5. When the TA asks you to lead

1. Start with the one-minute explanation; open the architecture figure.
2. Give Emad the data/Feast/model section, while staying ready to answer.
3. Take Git/DVC, Airflow/KFP and CI/CD; show the actual run screens and separate manual trigger, schedule and approval.
4. Give Ibrahim the API/AWS, Kubernetes and dashboard section; follow a request to its response and metrics.
5. Return to limitations, security and the report. State what was demonstrated and what is configured or remains unverified; never claim live plant data, verified HRRR publication times, a two-replica screenshot, or a tested rollback if not shown.

If a screen fails during the evaluation, say which prior screenshot or run record you have and its limits. A screenshot can support a prior result; it does not turn into a live demonstration. Avoid rerunning training or changing AWS while the evaluator is waiting unless specifically requested and safe.
