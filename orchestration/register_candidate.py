"""Register a verified candidate bundle and its matching calibration in MLflow."""

import argparse
import json
import math
import re
import tempfile
from pathlib import Path

import yaml
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from src.models.candidates import evaluate_candidate_artifact, file_sha256


def register_candidate(run_id: str, calibration: str, model_name: str) -> str:
    """Check the remote evidence and register a candidate without moving an alias."""
    if not calibration or "/" in calibration or "\\" in calibration:
        raise ValueError("Calibration must be a single MLflow artifact directory name")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", model_name):
        raise ValueError("Invalid registered model name")
    client = MlflowClient()
    with tempfile.TemporaryDirectory(prefix="solarcast-registration-") as directory:
        root = Path(directory)
        for remote_path in ("candidate/manifest.json", "candidate/validation.parquet",
                            "bundle/bundle.joblib", "evaluation/evaluation.json",
                            f"{calibration}/deviation.yaml"):
            downloaded = Path(client.download_artifacts(run_id, remote_path, str(root)))
            target = root / downloaded.name
            if downloaded != target:
                target.write_bytes(downloaded.read_bytes())
        manifest_path = root / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        result = evaluate_candidate_artifact(manifest_path)
        if result.get("eligible") is not True or manifest.get("mlflow_run_id") != run_id:
            raise ValueError("Candidate gate or MLflow run identity failed")
        thresholds = root / "deviation.yaml"
        config = yaml.safe_load(thresholds.read_text(encoding="utf-8"))
        provenance = config.get("provenance", {})
        if (provenance.get("method") != "cloned_bundle_expanding_dev_folds"
                or provenance.get("model_bundle_sha256") != manifest["bundle_sha256"]
                or provenance.get("source_mlflow_run_id") != run_id):
            raise ValueError("Calibration does not match the candidate bundle and run")
        bounds = config.get("bounds", {})
        if not isinstance(bounds, dict) or not bounds:
            raise ValueError("Calibration has no threshold bounds")
        for value in bounds.values():
            if not isinstance(value, dict):
                raise ValueError("Invalid calibration threshold bounds")
            low, high = value.get("bound_low"), value.get("bound_high")
            if (not isinstance(low, int | float) or isinstance(low, bool)
                    or not isinstance(high, int | float) or isinstance(high, bool)
                    or not math.isfinite(low) or not math.isfinite(high) or low >= high):
                raise ValueError("Invalid calibration threshold bounds")
        calibration_hash = file_sha256(thresholds)
        tags = {"candidate_id": manifest["candidate_id"],
                "bundle_sha256": manifest["bundle_sha256"],
                "calibration_sha256": calibration_hash,
                "calibration_artifact": f"{calibration}/deviation.yaml",
                "deployment_approved": "false"}
        for version in client.search_model_versions(f"name = '{model_name}'"):
            if (version.run_id == run_id
                    and version.tags.get("candidate_id") == tags["candidate_id"]):
                if any(version.tags.get(key) != value for key, value in tags.items()
                       if key != "deployment_approved"):
                    raise ValueError("Existing registry version has conflicting evidence")
                if version.tags.get("deployment_approved") not in {"true", "false"}:
                    raise ValueError("Existing registry version has invalid approval state")
                return str(version.version)
        try:
            client.get_registered_model(model_name)
        except MlflowException as error:
            if error.error_code != "RESOURCE_DOES_NOT_EXIST":
                raise
            client.create_registered_model(model_name)
        version = client.create_model_version(
            name=model_name, source=f"runs:/{run_id}/bundle", run_id=run_id, tags=tags,
        )
        return str(version.version)


def promote_candidate(run_id: str, calibration: str, model_name: str, expected_version: str) -> str:
    """Recheck the registered bundle and calibration before moving the champion alias."""
    version = register_candidate(run_id, calibration, model_name)
    if version != expected_version:
        raise ValueError("Registered version differs from release artifact")
    client = MlflowClient()
    client.set_model_version_tag(model_name, version, "deployment_approved", "true")
    client.set_registered_model_alias(model_name, "champion", version)
    resolved = client.get_model_version_by_alias(model_name, "champion")
    if str(resolved.version) != version:
        raise RuntimeError("Champion alias does not resolve to the verified version")
    return version


def main() -> None:
    """Register artifacts from a specific run and print the resulting version."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--model-name", default="solarcast-f1")
    args = parser.parse_args()
    print(register_candidate(args.run_id, args.calibration, args.model_name))


if __name__ == "__main__":
    main()
