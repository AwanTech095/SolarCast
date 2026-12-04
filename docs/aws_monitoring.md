# Monitor the AWS replay API locally

Prometheus and Grafana run in Docker on the laptop; they scrape the deployed
AWS API, not the local API. Docker Desktop must remain running. Both monitoring
ports bind to localhost only. The API's public IP can change if ECS replaces a
task, and the ECS security group allows only the configured client network.
HTTP is not encrypted; use this setup only for the restricted course demo.

From PowerShell in the project folder, substitute the current ECS task IP:

```powershell
$apiAddress = 'CURRENT_TASK_PUBLIC_IP:8000'
New-Item -ItemType Directory -Force tmp/aws-monitoring | Out-Null
ConvertTo-Json -InputObject @(@{targets = @($apiAddress)}) -Compress | Set-Content tmp/aws-monitoring/aws.json -Encoding ascii
docker compose -f docker-compose.aws-monitoring.yml up -d
```

Open http://localhost:13000/d/solarcast-api/solarcast-api and sign in with your
local Grafana credentials. A fresh Grafana installation initially uses admin /
admin and prompts for a password change. Do not expose Grafana to the internet.
The dashboard shows API availability, request rates, prediction counts by
response status, and mean prediction latency. Rate panels need at least two
scrapes and may be blank before requests occur.

Open http://localhost:19090/targets to check that the `solarcast` target is UP.
The `SolarCastApiDown` rule is configured to fire after the target is down for
one minute. See http://localhost:19090/alerts. A changed task IP can cause a
firing alert even while a replacement task is healthy; update the target file
with the new IP and verify the alert resolves. This is operational monitoring,
not live model drift or ground-truth performance monitoring.

Send a historical replay prediction (replace the address):

```powershell
Invoke-RestMethod -Method Post -Uri "http://$apiAddress/predict" -ContentType 'application/json' -Body '{"site_id":"2107","issue_time_utc":"2020-06-15T15:00:00Z"}'
```

Stop only the laptop monitoring services with:

```powershell
docker compose -f docker-compose.aws-monitoring.yml stop
```

This does not stop the AWS task or its charges. See `docs/HANDOFF.md` for AWS
shutdown commands and the actual deployed runtime limitations.
