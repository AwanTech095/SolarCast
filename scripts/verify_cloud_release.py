"""Fail closed unless the cloud replay manifest matches the approved champion."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import yaml
from mlflow.tracking import MlflowClient

from src.serving.registry import load_registry_champion


def verify_approved_release(version: str, bundle_hash: str, config: Path) -> None:
    """Restrict this cloud bootstrap to the approved v2 artifact and manifest."""
    entries = yaml.safe_load(config.read_text(encoding="utf-8"))["artifacts"]
    matches = [item for item in entries if item.get("key") == "bundle/bundle.joblib"]
    if version != "2" or len(matches) != 1 or matches[0].get("sha256") != bundle_hash:
        raise ValueError("Approved registry champion does not match frozen cloud v2 bundle")


def main() -> None:
    """Validate approved registry artifacts and copy the exact bundle for CI checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/cloud_runtime.yaml"))
    args = parser.parse_args()
    bundle, version, digest, _, _ = load_registry_champion()
    verify_approved_release(version, digest, args.config)
    client = MlflowClient()
    downloaded = Path(client.download_artifacts(bundle.mlflow_run_id, "bundle/bundle.joblib"))
    with downloaded.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("Downloaded champion bundle changed after approval verification")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(downloaded, args.output)
    print(f"Verified approved model version {version}, bundle SHA-256 {digest}")


if __name__ == "__main__":
    main()
