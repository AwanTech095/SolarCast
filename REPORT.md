# SolarCast: Automated Energy Forecasting

## Project summary

SolarCast is an MLOps course project for forecasting the next hour of AC energy production in kWh at one photovoltaic site and identifying substantial departures when measured production becomes available. The deployed Flask interface demonstrates historical replay rather than a live connection to a solar plant. It uses a versioned historical snapshot and archived NOAA HRRR weather inputs; the assumed two-hour delay between HRRR initialization and availability has not been verified against original publication timestamps. Predictions and monitoring results must therefore be presented as retrospective demonstrations, not verified real-time forecasts.

Repository: https://github.com/AwanTech095/SolarCast

## 1 Problem definition and data

The target for issue hour H is the energy produced over [H, H+1) UTC. Site 2107, a fixed ground-mounted solar installation in Arbuckle, California, provides publicly available PVDAQ meter records. Metadata describes 15-minute, left-aligned AC power measurements in kW; four valid quarter-hour readings can be integrated as sum(power x 0.25 hours) to obtain kWh. Missing intervals are not zero production. Local source timestamps are converted to UTC, and site and interval start form the canonical join key.

Archived HRRR forecast temperature and total cloud cover are combined with time, solar-geometry and strictly past generation features. The model uses a cloud-adjusted clear-sky irradiance feature, rather than a verified target-hour observed irradiance value. NASA POWER is a supporting observational archive for retrospective analysis; it is not assumed to be known at forecast issue time. Forecast-release timing remains an explicit limitation. References: docs/data_card.md, docs/data_feasibility.md, README.md.

## 2 System architecture

PVDAQ generation and archived HRRR forecasts -> validation and UTC alignment -> DVC-versioned data -> feature engineering and Feast -> training and evaluation -> MLflow registry -> approved Flask image -> ECR and ECS/Fargate -> replay UI and REST API. Prometheus and Grafana show API and historical monitoring signals. Airflow schedules or triggers the local Kubeflow candidate pipeline; promotion is a separate decision.

Code and configurations are in GitHub; versioned artifacts are stored outside ordinary Git commits. DVC and DagsHub provide data versioning, and MLflow records experiments and registered model versions. The local Feast feature repository defines entities, feature views and offline/online retrieval; the handoff records a materialization and online query demonstration. The deployed API has not been demonstrated using online Feast retrieval.

## 3 Data preparation and model evaluation

The design reserves the latest 20% of valid time for a final test and uses three expanding-window folds on the preceding 80%. Lagged and rolling values are restricted to earlier available observations. The training comparison includes persistence baselines, Ridge regression and histogram gradient boosting, with and without weather-derived features. Daylight MAE is the primary metric; RMSE and capacity-normalized error provide additional context.

The historical evaluation report records 32.69 kWh daylight MAE for HistGradientBoosting feature set B on 4,387 weather-present test hours, versus 43.48 kWh for clear-sky scaled 15-minute persistence; it records 56.85 kWh RMSE and a 24.83% relative MAE reduction. Across all 4,601 valid daylight test hours, including missing-weather cases, the recorded MAE was 33.48 kWh. These are historical report figures, not newly rerun measurements or a guaranteed score for every deployed bundle.

Important integrity qualification: the model card says the historical clear-sky scaling constant used information from the full available window, including the later test period, and feasibility work inspected that period. Its effect on reported scores was not measured. The test therefore cannot be represented as a fully untouched independent holdout. Later candidate code fits the scale on an earlier training prefix. See docs/model_card.md and docs/final_test_report.md.

## 4 Orchestration and retraining

The Airflow DAG validates its runtime settings, submits a Kubeflow Pipeline and waits for its terminal state. The Kubeflow graph restores versioned data, trains a candidate, verifies eligibility, and conditionally registers a candidate; the promotion branch requires an explicit Boolean request. Local Airflow is configured for Mondays at 02:00 UTC, with catchup disabled. A scheduled-type run was recorded as successful; its logical date was November 30, while its actual start was December 5 UTC. The scheduler runs only while the local cluster is available. The current Airflow task graph checks runtime settings; it does not itself demonstrate a separate scheduled raw-data ingestion and data-validation task before Kubeflow.

A controlled synthetic drift alert was submitted to Airflow with promotion false. Airflow run drift__DRIFT-20261206-CONTROLLED and Kubeflow workflow solarcast-historical-candidate-658kn succeeded. The restore, train, verify and release nodes succeeded and the promotion condition was skipped. This shows the controlled candidate path, not a continuously operating drift-triggered retraining service: the monitoring-to-trigger adapter exists but no continuously running producer was verified. Candidate registration may add a model version to shared MLflow; it does not itself change the champion alias.

## 5 Deployment and API

The primary required interface is a Flask REST API, packaged in Docker and hosted on AWS ECS/Fargate. Images are stored in ECR and required artifacts in S3. The service exposes GET /health, GET /model-info and POST /predict, plus a forecast page. The last recorded successful post-release test returned model version 2 and 189.477172333 kWh for site 2107 at issue time 2020-06-15T15:00:00Z. This is a historical replay request, not a current-day live forecast. The task IP can change and access is restricted to the configured client network.

Example POST /predict JSON: {"site_id":"2107","issue_time_utc":"2020-06-15T15:00:00Z"}. The recorded response included the version 2 forecast value above. For a PowerShell invocation and endpoint configuration, see docs/aws_monitoring.md. Deployment needs configuration names such as SOLARCAST_BUNDLE_PATH and SOLARCAST_DATA_DIR; the release workflow also uses SOLARCAST_AWS_ROLE_ARN and DAGSHUB_USERNAME. Secrets are configured separately and must not appear in the report.

GitHub Actions release run 47574439832 reported successful quality gates, image build and ECS deployment; the subsequent historical prediction was independently checked. A previous run, 47571237633, failed during test collection and its deployment job was skipped. The workflow verifies the approved model and contains rollback handling, but an actual rollback was not demonstrated. The release workflow deploys the approved frozen version; the candidate retraining pipeline does not automatically publish new candidates to AWS. See .github/workflows/deploy-aws.yml and docs/HANDOFF.md.

The local Kubernetes demonstration used a Deployment and Service and was recorded with two ready replicas. A deliberate failed-container replacement was not confirmed in the submission audit. BentoML was demonstrated locally with a mounted Bento store; a standalone Bento-built image and its CI/CD promotion were not established. Hugging Face is not needed for the selected tabular regression task.

## 6 Monitoring, feedback and alerting

Prometheus collects service metrics; Grafana visualizes operational and historical replay signals. Recorded dashboards include native graphs for historical validation and controlled drift comparisons. These historical panels use fixed replay data; their scrape time is not the original event time. Input drift uses population stability index (PSI): the configured example requires PSI above 0.20 in at least two features for two consecutive checks, subject to minimum sample requirements. The controlled historical chart alone is not a persistent-drift alert.

The handoff records a SolarCastApiDown alert firing for an outdated monitored IP and resolving after correction. Deviation monitoring compares actual output against a stored forecast after the production label is available. The handoff records a local replay and synthetic alert test, not a live plant feed. CloudWatch log configuration is present, but a current demonstration of infrastructure CPU/memory and application logs was not established in the submission audit. Continuous feedback persistence in the AWS deployment is also not established.

## 7 Testing and quality controls

Automated tests cover data and feature contracts, model logic, APIs and integration. A recorded local run of the non-network, non-artifact suite passed 245 tests, with two skipped and 17 deselected; this is evidence for that earlier run, not a claim that every test on the current branch was rerun. Three focused tests of the drift-trigger adapter passed, including a controlled monitor alert with the Airflow subprocess mocked. A focused Ruff check passed. A later full Ruff attempt was blocked by Windows permission error. The release workflow blocks deployment if required checks fail and verifies an approved model before publishing.

## 8 Security, risks and limitations

The AWS deployment uses GitHub OIDC and an IAM role rather than committing cloud credentials; network access is restricted, and an AWS budget alert was configured. HTTP is not protected by TLS or application authentication in the recorded setup. IP restriction alone is not a substitute for secure production authentication and transport.

Project-specific risks and mitigation:

1. Forecast leakage: HRRR initialization does not prove availability. Verify historical release timestamps or use archived issue-time products; repeat evaluation with a defensible cutoff.
2. Test-window contamination: the historical clear-sky scale used the full window. Retrain using training-only scale and evaluate on a new untouched period.
3. Missing or stale telemetry: do not convert missing production to zero; validate timestamps, label freshness and data quality before prediction or performance assessment.
4. Incorrect operational decisions: treat unusually large residuals as investigation signals rather than proof of equipment failure; keep a human approval gate for deployment.
5. Single-site generalization: do not claim performance at other solar installations without site-specific testing.
6. Cloud cost and access: restrict IAM and inbound traffic, monitor the budget, and stop billable resources after evaluation. Budget alerts do not impose a hard spending cap.

## 9 Evidence index and demonstration

E1. GitHub source and release workflow: https://github.com/AwanTech095/SolarCast . Orchestration changes are on branch m1/candidate-orchestration; a push to m1/flask-api initiates the AWS release workflow.

E2. Shared experiment tracking: https://dagshub.com/AwanTech095/SolarCast . The handoff identifies MLflow run cf85d30ae5ce4de3913ce7fd36c7e033 for the shared model record; other historical evaluation reports identify their own run IDs and environments.

E3. CI/CD: GitHub Actions successful run 47574439832 and failed quality-gate run 47571237633. Open the repository Actions tab to inspect logs; the latter did not deploy.

E4. Candidate pipeline: Airflow run drift__DRIFT-20261206-CONTROLLED and local Kubeflow workflow solarcast-historical-candidate-658kn. The promotion condition was skipped. The Kubernetes workflow object was no longer present at the latest check, but the supplied Airflow and Kubeflow UI screenshots show successful runs. The scheduled-type run's logical and actual start dates differ, as explained in section 4.

E5. API: the last recorded endpoint was http://51.20.43.209:8000/ and the last recorded model was version 2. The IP may change and the endpoint may be reachable only from the allowed network. See docs/HANDOFF.md for the historical prediction receipt.

E6. Forecasting results: docs/model_report.md, docs/final_test_report.md and docs/model_card.md. The historical score caveat in section 3 applies.

E7. Monitoring and scaling: appendix B contains the supplied Grafana and Kubernetes screenshots. The latter shows the local API deployment at zero desired replicas, so it demonstrates the Deployment and Service definitions, not active replicas or scaling. Earlier two-replica evidence is recorded in docs/HANDOFF.md; current alert, CloudWatch and scaling evidence can be shown separately.

Appendix B contains the supplied screenshots, captioned according to what each image actually shows. Forecast page screenshots display the input form before a result; the separately recorded prediction receipt is described in section 5.

For the oral defense: open the forecast page, use the historical site and issue time above, inspect /health and /model-info, show the Grafana panels with their replay labels, show the successful Airflow/Kubeflow run and its skipped promotion, and explain the current gaps. Protect secrets and avoid including credential-bearing screenshots.

## 10 Team contributions

The team organized the work around the following responsibilities and collaborated on integration and the end-to-end demonstration.

- Emad Rafique, 23L-2604 - Member 1: data extraction and validation, feature engineering, model training and evaluation, and MLflow work.
- Rabbi Awan, 23L-2554 - Member 2: Git/DVC and DagsHub integration, orchestration, testing and CI/CD.
- Ibrahim Moeed, 23L-2602 - Member 3: API serving, deployment, Kubernetes, monitoring and reliability.

## 11 Evaluation and demonstration

The live demonstration follows the versioned-data-to-prediction lifecycle: inspect the repository and data versions, review model experiments, show the local candidate pipeline, send a historical prediction to the AWS API, and inspect the monitoring dashboard. The presenter should distinguish the manual controlled trigger, the configured schedule and the separate deployment decision. Confirm the deployed endpoint and AWS budget before the evaluation and stop billable services afterward. Additional runtime evidence and screenshots can be presented alongside the report where available.

The documented post-evaluation compute stop command is `aws ecs update-service --region eu-north-1 --cluster solarcast-replay-Cluster-d55afvhMpWmo --service solarcast-replay-Service-lZRqC9lXmGTD --desired-count 0`. Storage and logs can continue to incur charges; consult docs/HANDOFF.md before cleanup.
