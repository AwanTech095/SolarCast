# SolarCast submission audit — 2026-12-05

Scope: course requirements PDF supplied by the user, checked against this checkout,
the handoff's recorded evidence, and current read-only HTTP checks. Historical
run records were not rerun during this audit. A reported prior pass is not proof
that the current branch or a future demo will pass.

## Verified or recorded evidence

| Requirement | Evidence and practical limit | Status |
|---|---|---|
| AWS Flask prediction | On this audit the AWS `/health` returned `ok`. The 2026-12-05 handoff records a redesigned page HTTP 200 and real replay prediction of 189.477 kWh. HTTP-only, restricted to one client IP; task IP may change. | Demonstrated earlier; current prediction not rerun in this audit |
| Prometheus and Grafana | Current Prometheus targets for API, historical validation, quality and drift all reported UP. Handoff records browser verification of Grafana panels. | Demonstrated; historical panels are fixed replay data, not a live plant |
| DVC/DagsHub | Handoff records 30 objects uploaded, clean restore and 31 receipt checks. | Previously demonstrated; rerun only if needed |
| CI | Handoff records successful hosted run 45988516079 and KFP compilation in 46032468645. `.github/workflows/ci.yml` contains lint, tests, DVC restore and compilation. | Prior runs evidenced; current feature branch has not been verified in hosted CI |
| MLflow and model registry | Handoff records shared DagsHub run `cf85d30ae5ce4de3913ce7fd36c7e033` and candidate/champion v2 registration. | Previously demonstrated; access and exact live state not checked now |
| Airflow and KFP | Handoff records successful Airflow-to-KFP run and a gated promotion to registry champion. `orchestration/dags/solarcast_candidate.py` has `schedule=None`. | Manual demonstration recorded; scheduled/condition-triggered retraining not established |
| Feast | Handoff records offline retrieval, online materialization/query, and tests. | Previously demonstrated locally; API online serving is not demonstrated |
| BentoML | Handoff records versioned Bento served locally in Docker; handoff notes it used a mounted Bento store, not a standalone Bento-built image. | Partial evidence; check full course packaging requirement |
| Kubernetes | Handoff records one API replica serving a request, then two ready replicas and Service endpoints after restart. | Scaling demonstrated; intentional failed-container replacement evidence needs confirmation |
| Alert | Handoff records Prometheus `SolarCastApiDown` firing when the monitored IP was stale and resolving after correction. | Prior firing observed; capture clear evidence and demonstrate in a controlled way |
| Model/deviation feedback | Handoff records local three-hour historical label join and a synthetic alert test. | Local replay; AWS feedback persistence and live plant telemetry not established |

## Confirmed gaps or inconsistencies

1. **Release CI/CD:** only `ci.yml` exists under `.github/workflows`; it does not
   build/publish the API image or deploy to AWS. The current cloud rollout was
   manual. The mandatory approved-image CI/CD deployment and rollback need an
   implementation and successful evidence, or must be honestly reported as missing.
2. **Retraining trigger:** the Airflow candidate DAG is manual (`schedule=None`).
   The PDF asks for scheduled retraining and at least one defined trigger, plus
   candidate evaluation and a controlled deployment decision. Registry promotion
   was recorded, but automatic/conditional trigger and AWS deployment are not shown.
3. **Submission repository:** local branch `m1/flask-api` was 10 commits ahead of
   `origin/m1/flask-api` at audit time. New dashboard work is not all on GitHub.
   The checked-in README says cloud deployment is pending, and this handoff's status
   board also has an outdated AWS row. Reconcile and publish the correct branch.
4. **Deliverables:** no `REPORT.md` was found at repository root and `evidence/`
   contains only `.gitkeep`. Confirm any separately prepared report, diagrams,
   screenshots, contributions and submission links before claiming them complete.
5. **CloudWatch / security scanning:** CloudWatch log configuration exists, but a
   verified demonstration of current task logs and CPU/memory was not found in
   this audit. A security/image scanning workflow was not found in the single CI
   workflow. Check whether evidence exists elsewhere before deciding next work.

## Limitations and next steps

- Historical replay for site 2107 is not live generation; HRRR original release
  times remain unverified and a two-hour availability delay is assumed. Forecast
  and monitoring graphs must retain these distinctions.
- Confirm the active task address, service health, Grafana and budget on demo day;
  the task has previously been replaced and its IP changed. AWS continues to
  incur charges while resources run; the budget is an alert, not a hard cap.
- Suggested order: (1) correct README and publish current changes, (2) verify
  release/retraining requirements and implement missing automation within time,
  (3) capture a controlled alert, CloudWatch and scaling/recovery evidence,
  (4) finish report/diagrams and rehearse the demo. Do not mark these done without
  successful execution evidence.
