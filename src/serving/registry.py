"""Resolve and verify the shared MLflow champion bundle."""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from mlflow.tracking import MlflowClient

from src.models.bundle import ModelBundle, load_bundle


def load_registry_champion(
    model_name: str = "solarcast-f1",
) -> tuple[ModelBundle, str, str, dict[str, Any], str]:
    """Load the approved bundle and its hash-verified, model-bound calibration."""
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        raise ValueError("MLFLOW_TRACKING_URI must be configured for registry serving")
    client = MlflowClient()
    version = client.get_model_version_by_alias(model_name, "champion")
    if version.tags.get("deployment_approved") != "true" or not version.run_id:
        raise ValueError("Registry champion is not approved or has no source run")
    expected_hash = version.tags.get("bundle_sha256", "")
    if len(expected_hash) != 64 or any(char not in "0123456789abcdef" for char in expected_hash):
        raise ValueError("Registry champion has an invalid bundle hash")
    calibration_hash = version.tags.get("calibration_sha256", "")
    artifact = version.tags.get("calibration_artifact", "")
    path = PurePosixPath(artifact)
    if (len(calibration_hash) != 64
            or any(char not in "0123456789abcdef" for char in calibration_hash)):
        raise ValueError("Registry champion has an invalid calibration hash")
    if (not artifact or "\\" in artifact or path.is_absolute() or ".." in path.parts
            or len(path.parts) != 2 or path.name != "deviation.yaml"):
        raise ValueError("Registry champion has an invalid calibration artifact path")
    with tempfile.TemporaryDirectory(prefix="solarcast-serving-") as directory:
        bundle_path = Path(
            client.download_artifacts(version.run_id, "bundle/bundle.joblib", directory)
        )
        with bundle_path.open("rb") as stream:
            actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual_hash != expected_hash:
            raise ValueError("Registry champion bundle hash mismatch")
        calibration_path = Path(client.download_artifacts(version.run_id, artifact, directory))
        with calibration_path.open("rb") as stream:
            actual_calibration_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual_calibration_hash != calibration_hash:
            raise ValueError("Registry champion calibration hash mismatch")
        try:
            calibration = yaml.safe_load(calibration_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as error:
            raise ValueError("Registry champion calibration is invalid YAML") from error
        if not isinstance(calibration, dict) or not isinstance(calibration.get("provenance"), dict):
            raise ValueError("Registry champion calibration has no provenance")
        provenance = calibration["provenance"]
        if (provenance.get("model_bundle_sha256") != actual_hash
                or provenance.get("source_mlflow_run_id") != version.run_id
                or provenance.get("method") != "cloned_bundle_expanding_dev_folds"):
            raise ValueError("Registry champion calibration does not match the bundle and run")
        bounds = calibration.get("bounds")
        if not isinstance(bounds, dict) or not bounds:
            raise ValueError("Registry champion calibration has no bounds")
        for bound in bounds.values():
            if not isinstance(bound, dict):
                raise ValueError("Registry champion calibration has invalid bounds")
            low, high = bound.get("bound_low"), bound.get("bound_high")
            if (not isinstance(low, int | float) or isinstance(low, bool)
                    or not isinstance(high, int | float) or isinstance(high, bool)
                    or not math.isfinite(low) or not math.isfinite(high) or low >= high):
                raise ValueError("Registry champion calibration has invalid bounds")
        bundle = load_bundle(bundle_path)
    if bundle.mlflow_run_id != version.run_id or bundle.model_name != model_name:
        raise ValueError("Registry champion bundle identity does not match its registry version")
    if (not bundle.feature_config
            or str(bundle.feature_config.get("site_id")) != str(provenance.get("site_id"))
            or bundle.feature_schema_version != provenance.get("feature_schema_version")):
        raise ValueError("Registry champion calibration site or schema does not match the bundle")
    return bundle, str(version.version), actual_hash, calibration, actual_calibration_hash
