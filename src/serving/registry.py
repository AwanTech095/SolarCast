"""Resolve and verify the shared MLflow champion bundle."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

from mlflow.tracking import MlflowClient

from src.models.bundle import ModelBundle, load_bundle


def load_registry_champion(model_name: str = "solarcast-f1") -> tuple[ModelBundle, str, str]:
    """Download and verify the approved champion before loading its joblib bundle."""
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        raise ValueError("MLFLOW_TRACKING_URI must be configured for registry serving")
    client = MlflowClient()
    version = client.get_model_version_by_alias(model_name, "champion")
    if version.tags.get("deployment_approved") != "true" or not version.run_id:
        raise ValueError("Registry champion is not approved or has no source run")
    expected_hash = version.tags.get("bundle_sha256", "")
    if len(expected_hash) != 64 or any(char not in "0123456789abcdef" for char in expected_hash):
        raise ValueError("Registry champion has an invalid bundle hash")
    with tempfile.TemporaryDirectory(prefix="solarcast-serving-") as directory:
        bundle_path = Path(
            client.download_artifacts(version.run_id, "bundle/bundle.joblib", directory)
        )
        with bundle_path.open("rb") as stream:
            actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual_hash != expected_hash:
            raise ValueError("Registry champion bundle hash mismatch")
        bundle = load_bundle(bundle_path)
    if bundle.mlflow_run_id != version.run_id or bundle.model_name != model_name:
        raise ValueError("Registry champion bundle identity does not match its registry version")
    return bundle, str(version.version), actual_hash
