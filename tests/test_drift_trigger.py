"""Verify drift alerts can request only candidate runs."""

import json
from unittest.mock import patch

import numpy as np
import pandas as pd

from orchestration.trigger_drift import evaluate_and_trigger, trigger_for_alert
from src.models.drift import InputDriftMonitor


def test_only_persistent_site_drift_submits_candidate() -> None:
    event = {"alert_type": "input_drift", "site_id": "2107", "event_id": "DRIFT-123",
             "drift_details": {"drifted_features": ["tmp_c", "tcdc_pct"],
                               "consecutive_checks": 2}}
    with patch("orchestration.trigger_drift.subprocess.run") as run:
        assert trigger_for_alert(event)
        args = run.call_args.args[0]
        assert json.loads(args[args.index("--conf") + 1])["promote_to_champion"] is False
        event["drift_details"]["consecutive_checks"] = 1
        assert not trigger_for_alert(event)
        assert run.call_count == 1


def test_malformed_features_do_not_submit() -> None:
    event = {"alert_type": "input_drift", "site_id": "2107", "event_id": "DRIFT-123",
             "drift_details": {"drifted_features": ["tmp_c", {}],
                               "consecutive_checks": 2}}
    with patch("orchestration.trigger_drift.subprocess.run") as run:
        assert not trigger_for_alert(event)
        run.assert_not_called()


def test_real_monitor_alert_reaches_candidate_trigger() -> None:
    """A controlled two-check drift alert requests no champion promotion."""
    features = ["tmp_c", "tcdc_pct"]
    monitor = InputDriftMonitor(monitored_features=features)
    ref = pd.DataFrame({
        "event_timestamp": pd.date_range("2021-06-01", periods=240, freq="h", tz="UTC"),
        "tmp_c": np.linspace(0, 10, 240),
        "tcdc_pct": np.linspace(0, 10, 240),
    })
    current = ref.copy()
    current[features] += 100
    with patch("orchestration.trigger_drift.subprocess.run") as run:
        first = evaluate_and_trigger(monitor, pd.Timestamp("2021-06-15", tz="UTC"), current, ref)
        assert not first["alert_triggered"]
        run.assert_not_called()
        second = evaluate_and_trigger(monitor, pd.Timestamp("2021-06-16", tz="UTC"), current, ref)
        assert second["alert_triggered"]
        args = run.call_args.args[0]
        assert json.loads(args[args.index("--conf") + 1])["promote_to_champion"] is False
