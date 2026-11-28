"""Verify candidate registration against an isolated local MLflow registry."""

import json
from pathlib import Path

import mlflow
import pytest
import yaml
from test_candidate_artifacts import write_candidate

from orchestration.register_candidate import promote_candidate, register_candidate


def test_registration_checks_and_reuses_exact_evidence(tmp_path: Path, monkeypatch) -> None:
    """An eligible, calibrated candidate is registered once and mismatch is rejected."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    mlflow.set_experiment("registration-test")
    with mlflow.start_run() as run:
        manifest_path = write_candidate(tmp_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        # The bundle and manifest must both bind to the actual run ID.
        from src.models.bundle import load_bundle, save_bundle
        from src.models.candidates import file_sha256

        bundle_path = manifest_path.parent / "bundle.joblib"
        bundle = load_bundle(bundle_path)
        bundle.mlflow_run_id = run.info.run_id
        save_bundle(bundle, bundle_path)
        manifest["mlflow_run_id"] = run.info.run_id
        manifest["bundle_sha256"] = file_sha256(bundle_path)
        evaluation_path = manifest_path.parent / "evaluation.json"
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        evaluation["bundle_sha256"] = manifest["bundle_sha256"]
        evaluation_path.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
        manifest["evaluation_sha256"] = file_sha256(evaluation_path)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        calibration = tmp_path / "deviation.yaml"
        calibration.write_text(yaml.safe_dump({
            "provenance": {
                "method": "cloned_bundle_expanding_dev_folds",
                "model_bundle_sha256": manifest["bundle_sha256"],
                "source_mlflow_run_id": run.info.run_id,
            },
            "bounds": {"clear": {"bound_low": -1, "bound_high": 1}},
        }), encoding="utf-8")
        for name in ("manifest.json", "validation.parquet"):
            mlflow.log_artifact(str(manifest_path.parent / name), "candidate")
        mlflow.log_artifact(str(bundle_path), "bundle")
        mlflow.log_artifact(str(evaluation_path), "evaluation")
        mlflow.log_artifact(str(calibration), "calibration")
    assert register_candidate(run.info.run_id, "calibration", "test-model") == "1"
    assert register_candidate(run.info.run_id, "calibration", "test-model") == "1"
    with pytest.raises(ValueError, match="differs"):
        promote_candidate(run.info.run_id, "calibration", "test-model", "2")
    assert promote_candidate(run.info.run_id, "calibration", "test-model", "1") == "1"
    resolved = mlflow.tracking.MlflowClient().get_model_version_by_alias("test-model", "champion")
    assert str(resolved.version) == "1"
    assert register_candidate(run.info.run_id, "calibration", "test-model") == "1"
    calibration.write_text(yaml.safe_dump({
        "provenance": {"method": "cloned_bundle_expanding_dev_folds",
                       "model_bundle_sha256": "wrong",
                       "source_mlflow_run_id": run.info.run_id},
        "bounds": {"clear": {"bound_low": -1, "bound_high": 1}},
    }), encoding="utf-8")
    mlflow.tracking.MlflowClient().log_artifact(run.info.run_id, str(calibration), "calibration")
    with pytest.raises(ValueError, match="does not match"):
        register_candidate(run.info.run_id, "calibration", "test-model")
    with pytest.raises(ValueError, match="single"):
        register_candidate(run.info.run_id, "../other", "test-model")
