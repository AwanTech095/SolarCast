"""Submit a candidate-only Airflow run for an existing input-drift alert."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any


def evaluate_and_trigger(monitor: Any, timestamp: Any, current: Any, reference: Any) -> dict:
    """Run a monitor check and submit its alert as a candidate-only run, if present.

    Keep the same monitor instance across checks so its consecutive-check policy holds.
    The caller supplies historical or live data and is responsible for scheduling checks.
    """
    summary, event = monitor.evaluate_check(timestamp, current, reference)
    if event is not None:
        trigger_for_alert(event)
    return summary


def trigger_for_alert(event: dict[str, Any]) -> bool:
    """Trigger Airflow only for a persistent, multi-feature site 2107 drift alert."""
    details = event.get("drift_details")
    if event.get("alert_type") != "input_drift" or str(event.get("site_id")) != "2107":
        return False
    if not isinstance(details, dict):
        return False
    features = details.get("drifted_features")
    checks = details.get("consecutive_checks")
    if (not isinstance(features, list)
            or not all(isinstance(feature, str) and feature for feature in features)
            or len(set(features)) < 2
            or not isinstance(checks, int) or isinstance(checks, bool) or checks < 2):
        return False
    event_id = event.get("event_id")
    if not isinstance(event_id, str) or not event_id.startswith("DRIFT-"):
        raise ValueError("Drift alert requires its original event ID")
    conf = json.dumps({"promote_to_champion": False, "trigger_event_id": event_id})
    subprocess.run(["airflow", "dags", "trigger", "solarcast_candidate", "--conf", conf,
                    "--run-id", f"drift__{event_id}"], check=True)
    return True


def main() -> None:
    """Submit an alert JSON from a trusted monitoring process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event", type=Path)
    args = parser.parse_args()
    event = json.loads(args.event.read_text(encoding="utf-8"))
    if not isinstance(event, dict) or not trigger_for_alert(event):
        raise SystemExit("No eligible input-drift alert; no DAG run submitted")
    print("Candidate-only Airflow run submitted")


if __name__ == "__main__":
    main()
