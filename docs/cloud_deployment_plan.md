# SolarCast cloud deployment preparation

Status: **not deployed**. The local Kubernetes demo is not an AWS endpoint.

## Proposed short-lived demonstration

Use an AWS account and region chosen by the team. Before creating chargeable
resources, set an AWS Budget alert, confirm the allowed spend and region, and
review the intended resources. An alert notifies; it is not an automatic spending
limit. Use IAM roles and temporary credentials, never commit tokens or credentials.

A possible route is ECS/Fargate with a private ECR image, a restricted network
endpoint and CloudWatch logs. A task execution role can pull the image and write
logs; a separate, scoped task role can read only the required model/data artifacts
from a private S3 location. The current Docker Compose and Kubernetes demos mount
local files, which cloud tasks cannot access. Cloud startup must obtain and verify
the exact champion bundle and required historical replay data before reporting
ready. Do not put those artifacts in Git or the container image. Local SQLite
forecast persistence is not safe as a shared multi-replica cloud store.

Before claiming success, verify the artifact checksums, `/health`, `/model-info`,
and a prediction against the deployed endpoint, and collect evidence of access
control, CloudWatch logs, budget alert and cleanup. Protect endpoints with
appropriate authentication and transport security; restrict network access.
This remains historical replay with assumed HRRR availability, not live weather.

## What remains to be implemented and validated

- Select an AWS account, region, budget and approved networking/access approach.
- Create and validate infrastructure and artifact-startup code, including
  checksum failure behavior and least-privilege policies.
- Create a budget alert before billable deployment, and arrange a cleanup plan.
- Build/publish the container, deploy, verify externally, collect evidence and
  stop/delete billable resources after the demonstration.
- Configure and verify the course-required GitHub Actions deployment. Keep
  deployment gated to an approved image/model and use secure AWS authentication.

References: AWS [Fargate storage](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/fargate-task-storage.html),
[ECS task roles](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/security-iam-roles.html),
and [AWS Budgets](https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-managing-costs.html).
