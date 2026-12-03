# SolarCast AWS replay deployment preparation

Status: **prepared locally, not deployed**. No AWS resources were created by this
step. The course requires an AWS-hosted endpoint; local Kubernetes is separate.

## Configuration prepared for review

- `docker/cloud.Dockerfile` adds the project's pinned boto3 dependency to the
  previously built `solarcast-api:local` image and starts the S3 bootstrap.
- `src/serving/cloud_bootstrap.py` downloads four objects to task-local storage,
  checks the pinned SHA-256 values in `configs/cloud_runtime.yaml`, and only then
  starts Gunicorn. It uses the task role; no static AWS credentials are embedded.
- `infra/ecs-replay.json` is a **draft**, not validated by AWS or deployed. It
  defines one ECS Fargate service (0.5 vCPU, 2 GiB, Linux x86), an IAM execution
  role, a task role limited to four object keys, 3-day CloudWatch log retention,
  and a security group limited to one supplied IPv4 `/32`. **DesiredCount is 0**;
  it must be intentionally raised to 1 only after cost and setup checks.
- The demo endpoint is HTTP, not HTTPS, and the API itself has no authentication.
  IP restriction reduces exposure but does not encrypt traffic. Do not send
  credentials or sensitive input to it. Review access and evaluator connectivity
  before deployment; public task IPs can change on restart. A production service
  requires authenticated HTTPS and persistent storage. Forecast logging and feedback
  are not connected in this cloud configuration.
- The bucket and prefix must already exist, be private, and contain exactly the
  artifacts under the keys in `configs/cloud_runtime.yaml`. Upload them only via
  authorized AWS access; do not commit or bake data, model, or secrets into Git or
  the image. Bucket encryption, public-access blocks, IAM access and cleanup must
  be configured and verified. Each task downloads verified files on startup.
- Image must be in the same-account private ECR and passed by immutable digest.
  Existing VPC and public subnets, a working internet route, Free-plan ECS/Fargate
  eligibility, permissions, quotas, and the evaluator's allowed IP are unverified.
  A network load balancer, NAT gateway or EKS cluster is not included in this
  draft; adding one changes cost. No automatic scheduled shutdown is configured.

## Initial cost calculation (not a quote or spending cap)

AWS public price list retrieved on 2026-12-04 for EU (Stockholm), Linux x86,
On-Demand, lists Fargate at $0.04450 per vCPU-hour and $0.00490 per GB-hour.
One 0.5-vCPU/2-GB task is $0.03205/hour. At the AWS public IPv4 rate of
$0.005/hour, one task plus one in-use IPv4 for a conservative 96 hours is
**$3.5568**, before storage, requests, transfer, CloudWatch, taxes and retries.
ECR standard storage lists $0.10/GB-month in the same region, prorated; actual
compressed size and duration are not yet verified. S3, logging, data transfer,
extra task lifetimes and any existing account usage remain unestimated. Thus this
is not a complete estimate and does not establish a guaranteed $5 maximum.

Primary sources: [AWS Stockholm ECS price list](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonECS/current/eu-north-1/index.json),
[AWS Stockholm ECR price list](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonECR/current/eu-north-1/index.json),
[AWS public IPv4 pricing](https://aws.amazon.com/vpc/pricing/), and
[Fargate CPU/memory options](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/fargate-tasks-services.html).
AWS Budgets notifications are delayed and do not guarantee a stop at $5.

## Local verification performed

```powershell
.\tmp\review_env\Scripts\python.exe -m scripts.check_cloud_artifacts
.\tmp\review_env\Scripts\python.exe -m pytest tests/test_cloud_bootstrap.py tests/test_cloud_deployment.py tests/test_cloud_artifacts.py -q
.\tmp\review_env\Scripts\ruff.exe check . --exclude tools
docker build -f docker/api.Dockerfile -t solarcast-api:local .
docker build -f docker/cloud.Dockerfile -t solarcast-cloud:preflight .
```

Five tests passed. The cloud image built locally and was exercised with a fake S3
client copying the real local files: hash checks passed and the historical API
returned HTTP 200 / 189.47717233311386 kWh. No actual S3 access or AWS startup was
exercised. The cloud template has only local structural tests; AWS validation,
account-specific eligibility and a real deployment remain open.

## Before deployment

1. Verify the correct new account, $100 balance and the $5 monthly budget in the
   console; the user reported creating it, but it was not independently verified.
2. Complete a region-specific estimate for the full runtime through the end of
   Sunday plus retries, S3, ECR, logs and network; inspect existing billable
   resources. Decide shutdown time and who will stop/delete the service, bucket,
   ECR image, log group and associated resources after the evaluation.
3. Check permissions, service availability and public subnet access, identify the
   evaluator's `/32`, and address HTTP limitations. Prepare a scoped AWS login or
   console workflow without sharing passwords or keys in chat.
4. Create private artifacts and ECR, upload verified files/image, validate the
   CloudFormation template, and deploy with zero tasks. Only enable one task when
   the configuration and expected usage are reviewed. Confirm health, model hash,
   prediction, logs and endpoint access; watch task count and stop on failures.
5. Prepare course-required GitHub Actions cloud deployment and security scanning;
   these are not implemented or verified by this preparation.

The replay assumes a two-hour HRRR availability delay; original publication times
remain unverified. This is not a live plant connection or independent accuracy test.
