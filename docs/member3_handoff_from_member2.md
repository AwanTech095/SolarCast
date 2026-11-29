# SolarCast handoff to Member 3

Updated 29 November 2026. Start from GitHub branch `m2/orchestration`, commit
`89f7977` or a newer commit on that branch. This document records the verified
Member 2 handoff. The detailed Member 1 interfaces are in
[`handoff_member3.md`](handoff_member3.md). Where that older document names a
different branch, historical model or registry version, use the identities below.
The project status and orchestration recovery steps are in [`HANDOFF.md`](HANDOFF.md).

## What SolarCast does

SolarCast forecasts the next hour's AC energy in kWh for PVDAQ site 2107 and
compares saved forecasts with actual energy after the labels arrive. The demo
uses chronological historical replay. Its HRRR TMP and TCDC inputs use an
assumed two-hour availability delay, and irradiance is derived from cloud cover
and clear-sky irradiance. Original HRRR delivery times remain unverified. NASA
POWER observations support the separate retrospective E1 analysis.

## What is available

- GitHub contains the code, DVC pointers, receipt, CI and orchestration on
  `m2/orchestration`. The branch has not been merged into `main`.
- DagsHub project `AwanTech095/SolarCast` hosts the DVC data snapshot and shared
  MLflow tracking/registry. A clean restore of the historical snapshot and all
  31 receipt hashes was verified in CI.
- The shared registry's verified champion at handoff was `solarcast-f1` version
  `2`, MLflow run `46017e50f06d41b386eaddbafa3e8187`, candidate
  `f0b4ecb15ed34d6b9c3de232d83d93ef`. Resolve `champion` at deployment time
  and record the returned version because the alias can change.
- The champion's `bundle/bundle.joblib` SHA-256 is
  `92be7a3938f0f04ef6a3a1ee62726fcbb89f89837f1d77c7b527354d10aebf03`.
  Its matching threshold artifact is
  `deviation_calibration_f0b4ecb15ed34d6b9c3de232d83d93ef/deviation.yaml`,
  SHA-256 `7a55edd3140066d8829f9169715db8a205457e758f348fe2b77126bbcaf1e8f9`.
  Both were downloaded after promotion and matched their registry tags.
- The registered source is a SolarCast joblib bundle directory. Download the
  bundle and matching thresholds from the registry version's source run and
  verify both hashes in its tags. Load the bundle with
  `src.models.bundle.load_bundle`. The DVC-tracked
  `models/solarcast_f1_bundle.joblib` is the historical snapshot and has its
  own lineage. Do not assume it is the shared registry champion.
- The local Airflow to Kubeflow demo completed restore, training, saved-model
  evaluation, calibration, registration and promotion. Airflow run
  `manual__2026-11-28T15:04:42.901747+00:00` and KFP run
  `49eeec78-0a27-443b-920a-80815465207d` succeeded. The demo cluster and its
  run history are on Member 2's computer. Member 3 can rebuild the setup using
  `HANDOFF.md`. Normal runs register eligible candidates. Promotion requires
  `promote_to_champion: true` in the Airflow run configuration.
- GitHub CI passed graph compilation, fixture/lint checks and the authenticated
  DVC/model contract job on the release implementation. Promotion-enabled
  execution was tested end to end. Separate live KFP runs for a rejected
  candidate and a promotion-disabled candidate remain unverified.

## Access needed from the team

1. GitHub read access to `AwanTech095/SolarCast`, including branch
   `m2/orchestration`, plus permission to create Member 3's working branch.
2. DagsHub access to the SolarCast project and an individual token with the
   required DVC and MLflow permissions. Use a secure channel for any credentials.
   The DVC helper saves the token in Git-ignored `.dvc/config.local`.
3. Agreement with the team on the deployment destination and any cloud account,
   budget, DNS and access required by the course. No cloud service or shared
   Airflow server was provisioned in the local demo.
4. The Member 2 owner for integration questions and the Member 1 owner for
   weather availability, feature and model interpretation. The archived HRRR
   delivery-time assumption still needs operational verification.

## Start on Windows

From a directory where you want your own checkout, use PowerShell:

```powershell
git clone --branch m2/orchestration https://github.com/AwanTech095/SolarCast.git
Set-Location SolarCast
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-ci.txt
py -3.11 -m venv .venv-dvc
.\.venv-dvc\Scripts\python -m pip install -r requirements-dvc.txt
.\.venv-dvc\Scripts\python scripts/configure_dagshub_dvc.py
$env:DVC_SITE_CACHE_DIR = Join-Path (Get-Location) 'tmp/dvc_site_cache'
.\.venv-dvc\Scripts\dvc pull -r team data/raw.dvc data/processed.dvc models/solarcast_f1_bundle.joblib.dvc
.\.venv\Scripts\python scripts/verify_snapshot.py
.\.venv\Scripts\python -m pytest -m "not network and not artifact" -q
.\.venv\Scripts\python -m pytest -m "artifact and not network" -q
```

The helper prompts for the DagsHub token without echo. Keep `.dvc/config.local`,
tokens, downloaded data, models and local run stores out of Git. For MLflow,
set `MLFLOW_TRACKING_URI` to
`https://dagshub.com/AwanTech095/SolarCast.mlflow` and provide the account's
username and token as `MLFLOW_TRACKING_USERNAME` and
`MLFLOW_TRACKING_PASSWORD` through the execution environment or secret store.
The DVC credential helper does not configure MLflow credentials automatically.

Feast has a separate dependency environment. Follow the feature-store and
replay instructions in [`handoff_member3.md`](handoff_member3.md) and install
`requirements-feast.txt` there. Provider contract tests used a fake backend;
the real Feast integration remains to be verified. Build feature tables with the
selected bundle's frozen feature configuration and require exact site and issue
hour matches. The existing snapshot feature table was built for an earlier
configuration and cannot be assumed to match the promoted bundle.

## Member 3 work and integration boundaries

1. Implement the required Flask prediction API and the additional BentoML
   serving demonstration described in the course requirements. Resolve and
   load the same champion bundle and calibration, validate identities and
   hashes, and use the shared feature-building and bundle prediction code.
2. Implement and test the Feast-to-model boundary and historical replay. Reject
   missing or mismatched site/hour records and preserve UTC, interval boundaries
   and the input availability checks. No live plant or weather ingestion bridge
   has been delivered by the local demo.
3. Add the container, deployment, health checks, scaling and cloud setup assigned
   to Member 3. The intended cloud API is still pending and may require team
   credentials or spending decisions.
4. Implement monitoring, persisted prediction/label records, delayed-label
   evaluation, deviation event handling, drift checks and the assigned metrics
   and dashboards. Keep model and calibration identity together and use
   `configs/alert_event_schema.json` as the event contract.
5. Coordinate alert-to-retraining integration with Member 2. The current Airflow
   DAG is manually triggered. An alert consumer/webhook and automatic retraining
   trigger are not implemented or verified in this handoff.
6. Add component and integration tests and share the deployment and demo
   instructions with the team. Do not reopen the protected final-test evaluation
   as part of routine development or retraining.

Read the detailed contracts, example payloads and remaining caveats in
[`handoff_member3.md`](handoff_member3.md), and use the current code and
`HANDOFF.md` when an older status statement conflicts with this handoff.
