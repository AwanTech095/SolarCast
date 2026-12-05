"""Airflow 3 DAG for scheduled or externally triggered Kubeflow candidate runs."""

import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from airflow.sdk import dag, get_current_context, task


@dag(
    dag_id="solarcast_candidate",
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    schedule="0 2 * * 1",
    catchup=False,
    max_active_runs=1,
)
def solarcast_candidate() -> None:
    """Validate deployment settings, submit one run and wait for its terminal state."""

    @task
    def check_settings() -> dict[str, str]:
        keys = ("SOLARCAST_KFP_HOST", "SOLARCAST_KFP_NAMESPACE", "SOLARCAST_PIPELINE_PACKAGE")
        settings = {key: os.environ[key] for key in keys}
        if not settings["SOLARCAST_KFP_HOST"].startswith(("http://", "https://")):
            raise ValueError("SOLARCAST_KFP_HOST must be a URL.")
        if not Path(settings["SOLARCAST_PIPELINE_PACKAGE"]).is_file():
            raise FileNotFoundError("Mount the compiled pipeline package on the Airflow worker.")
        return settings

    @task(retries=0)
    def submit(settings: dict[str, str]) -> str:
        context = get_current_context()
        name = f"solarcast-{context['run_id']}"
        promote = context["dag_run"].conf.get("promote_to_champion", False)
        if not isinstance(promote, bool):
            raise ValueError("promote_to_champion must be a Boolean")
        command = kfp_command("submit", name)
        if promote:
            command.append("--promote")
        run = subprocess.run(
            command, env={**os.environ, **settings},
            stdout=subprocess.PIPE, text=True, check=True,
        )
        run_id = run.stdout.strip()
        if not run_id:
            raise RuntimeError("Kubeflow did not return a run ID.")
        print(f"Kubeflow run ID: {run_id}")
        return run_id

    @task(execution_timeout=timedelta(hours=3))
    def wait_for_completion(settings: dict[str, str], kfp_run_id: str) -> None:
        subprocess.run(kfp_command("wait", kfp_run_id), env={**os.environ, **settings}, check=True)
        print(f"See Kubeflow run {kfp_run_id} for the eligibility output and gate evidence.")

    settings = check_settings()
    wait_for_completion(settings, submit(settings))


def kfp_command(action: str, identifier: str) -> list[str]:
    """Resolve the dedicated SDK executable and client script."""
    client = os.environ.get("SOLARCAST_KFP_CLIENT_SCRIPT")
    if not client or not Path(client).is_file():
        raise FileNotFoundError("Set SOLARCAST_KFP_CLIENT_SCRIPT to the mounted KFP client script.")
    return [os.environ.get("SOLARCAST_KFP_PYTHON", sys.executable), client, action, identifier]


candidate_dag = solarcast_candidate()
