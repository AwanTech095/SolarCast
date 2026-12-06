# SolarCast evaluation guide: Rabbi Awan

**Primary focus:** Git, DVC/DagsHub, Airflow, Kubeflow, automated tests and CI/CD. Every member should also explain the full project.

## 1. SolarCast in one minute

We predict the next hour of AC solar energy for PVDAQ site 2107 in kWh using past production, time and solar geometry, plus archived HRRR forecast temperature/cloud cover and a derived irradiance proxy. Once actual production is available, stored forecasts can be compared with measured output. The deployed interface is **historical replay**, not a live plant feed. HRRR's two-hour availability delay is an assumption, not verified original release timing.

**Flow:** source data -> validate and align in UTC -> DVC versioned snapshot -> shared feature engineering/Feast -> train and evaluate -> MLflow tracking and registry -> approved Docker image -> ECR and AWS ECS Flask API -> Prometheus/Grafana. Airflow submits and tracks local Kubeflow candidate pipelines. Model promotion is separate.

## 2. Git, DVC and DagsHub: rubric 2

| Component | Purpose | Where to find or show it |
| --- | --- | --- |
| Git/GitHub | Code, configuration, history and collaboration | https://github.com/AwanTech095/SolarCast ; `git log --oneline --graph --all` |
| DVC | Version large artifacts and execute the historical quality pipeline | `.dvc/config`, `data/*.dvc`, `models/*.dvc`, `dvc.yaml`, `dvc.lock` |
| DagsHub | Remote data storage and shared MLflow tracking | https://dagshub.com/AwanTech095/SolarCast ; `docs/HANDOFF.md` |
| Reproducibility | Recover a code revision with its matching DVC metadata, then restore its artifacts | `docs/HANDOFF.md`; prior handoff records 30 uploaded objects and a clean restore |

**Conflict question:** Git conflict markers in a `.dvc` file are resolved by deciding which data version is intended, restoring or regenerating the corresponding data, updating the DVC pointer and verifying it matches before committing. Do not claim a specific project conflict demonstration unless its evidence is available.

**Important:** `.github/workflows/deploy-aws.yml` starts an AWS release on pushes to `m1/flask-api`. Orchestration work is on `m1/candidate-orchestration`; avoid pushing or merging into the deployment branch during evaluation unless a redeployment is intended.

`dvc.yaml` and `dvc.lock` define a two-stage historical data-quality pipeline: validation/metric generation followed by a quality summary. It was run locally and reports 60,096 recorded hours. The candidate ML training graph remains in Kubeflow; do not describe the DVC quality graph as model training.

## 3. Airflow and Kubeflow: rubric 4 and 5

| File | Function |
| --- | --- |
| `orchestration/dags/solarcast_candidate.py` | Airflow DAG checks runtime settings, submits the KFP candidate and waits for completion; weekly schedule Monday 02:00 UTC, catchup disabled. |
| `orchestration/kfp_client.py` | Uses the KFP SDK to submit a pipeline package and wait for a terminal state. |
| `orchestration/pipeline.py` | Defines the component graph: restore, train, verify, conditional release and optional promotion. |
| `orchestration/stages.py` | Implements stage operations; eligible candidate registration is separate from champion promotion. |
| `orchestration/trigger_drift.py` | Checks an eligible drift event and submits an Airflow run with promotion explicitly false. |
| `orchestration/local/airflow.yaml` | Local Kubernetes Airflow deployment and ConfigMap mounts. |

**Division of work:** Airflow schedules/co-ordinates the workflow and uses the KFP client; Kubeflow runs containerized components with artifact inputs and outputs. The current Airflow DAG validates runtime settings; it does not separately demonstrate scheduled raw-data ingestion and quality-validation tasks ahead of KFP. Explain the implementation as it exists.

**Recorded controlled run:** Synthetic alert -> Airflow `drift__DRIFT-20261206-CONTROLLED` -> Kubeflow `solarcast-historical-candidate-658kn`. Both were reported successful; restore, train, verify and release succeeded and the promotion condition was skipped. The test alert was manually supplied. No continuous monitor producing automatic triggers was verified; the first scheduled run was not observed. Local Docker/Kubernetes must be running for the local scheduler.

```powershell
kubectl --kubeconfig tmp/solarcast-kubeconfig -n kubeflow get workflow solarcast-historical-candidate-658kn
kubectl --kubeconfig tmp/solarcast-kubeconfig -n kubeflow exec deploy/solarcast-airflow -- airflow dags list-runs solarcast_candidate -o json
```

Run these from the project folder if the local cluster and historical run are still available. Do not claim the commands succeeded at evaluation unless they actually do.

## 4. Tests and release automation: rubric 7

- `tests/`: unit, data, feature, model, serving, integration and regression tests.
- `.github/workflows/ci.yml`: dependency setup, lint/tests and other CI checks on its configured push/PR triggers.
- `.github/workflows/deploy-aws.yml`: quality checks, approved-model verification, image build and push to ECR, ECS update and a rollback step on deployment failure. Uses GitHub OIDC and AWS IAM; no cloud secret values belong in Git.
- Successful hosted release: GitHub Actions run `47574439832`. Failed quality-gate run `47571237633` stopped at missing `prometheus_client`; deployment was skipped. Open the Actions logs as evidence.
- Prior local non-network/non-artifact suite: **245 passed, 2 skipped, 17 deselected**. This is a recorded earlier run, not a fresh claim for every current change. Focused drift adapter tests: **3 passed**. A subsequent full Ruff attempt was blocked by Windows `WinError 5`; the earlier focused Ruff check passed.
- The rollback step exists but a failure-triggered AWS rollback has not been demonstrated. Retrained candidates are not automatically deployed by the approved-frozen-model release workflow.

**Likely question: What stops an unsuitable candidate?** Explain the evaluation gate and explicit promotion condition in the KFP pipeline and the separate release workflow's approved-model verification. Show the code and explain what was actually tested, rather than claiming that all new candidates automatically reach AWS.

## 5. Model, serving and monitoring basics: rubric 1, 3, 6, 8-12

- Site 2107 supplies quarter-hourly AC kW; four valid readings are integrated to hourly kWh. Missing data is not zero.
- `src/features/preprocessing.py` shares feature logic; `feature_store/feature_repo/` holds Feast definitions. Feast offline/online demonstration is recorded, but online Feast in the deployed API has not been demonstrated.
- `src/models/` contains baselines, training, evaluation and bundle handling. Historical evaluation figures in `docs/final_test_report.md` have the test-window scaling qualification documented in `docs/model_card.md`.
- `src/serving/app.py` provides Flask endpoints; `docker/cloud.slim.Dockerfile`, `infra/`, and `k8s/api-demo.yaml` cover deployment. Last verified AWS model was version 2.
- Grafana: http://localhost:13000/d/solarcast-api/solarcast-api ; Prometheus targets: http://localhost:19090/targets. Dashboard needs laptop Docker running. The last verified API IP was `51.20.43.209`, but ECS can change it.

## 6. Evaluation walkthrough

1. Explain problem, data, time-alignment and historical-replay limitation.
2. Show Git branches, DVC metadata and DagsHub/MLflow. Explain the recovery procedure without changing the working deployment.
3. Show the Airflow DAG and Kubeflow graph; open the controlled successful run and the skipped promotion branch if available.
4. Show successful and failed GitHub Actions logs; explain image publication, IAM/OIDC and the untested rollback.
5. Let Ibrahim demonstrate the AWS prediction, Grafana and Kubernetes; let Emad explain the model and Feast. Every member should be able to answer about the entire flow.
6. Use `REPORT.md` and `output/pdf/SolarCast_Final_Technical_Report.pdf` for diagrams, metrics, evidence references and the original role statements. The root README contains stale deployment status, so rely on the more recent handoff and current service checks for status.
