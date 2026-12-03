"""Download and verify frozen S3 replay assets before serving the API."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any

import boto3
import yaml


def retrieve(client: Any, bucket: str, prefix: str, config: Path, destination: Path) -> None:
    """Stage each approved object and reject mismatches before publishing it locally."""
    if not bucket or not prefix or prefix.startswith("/") or ".." in prefix.split("/"):
        raise ValueError("A bucket and safe nonempty S3 prefix are required")
    manifest = yaml.safe_load(config.read_text(encoding="utf-8"))
    entries = manifest.get("artifacts") if isinstance(manifest, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError("Invalid cloud artifact manifest")
    root = destination.resolve()
    for item in entries:
        key, relative, expected = item["key"], Path(item["destination"]), item["sha256"]
        target = (root / relative).resolve()
        if (
            relative.is_absolute()
            or not target.is_relative_to(root)
            or not isinstance(key, str)
            or key.startswith("/")
            or ".." in key.split("/")
            or not isinstance(expected, str)
            or len(expected) != 64
            or any(c not in "0123456789abcdef" for c in expected)
        ):
            raise ValueError("Unsafe or invalid cloud artifact manifest entry")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                temporary = Path(stream.name)
            client.download_file(bucket, f"{prefix.rstrip('/')}/{key}", str(temporary))
            with temporary.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"Cloud artifact checksum mismatch: {key}")
            temporary.replace(target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def main() -> None:
    """Verify artifacts, then replace this process with the production web server."""
    root = Path(os.environ.get("SOLARCAST_RUNTIME_DIR", "/tmp/solarcast-runtime"))
    retrieve(
        boto3.client("s3"),
        os.environ["SOLARCAST_S3_BUCKET"],
        os.environ["SOLARCAST_S3_PREFIX"],
        Path("configs/cloud_runtime.yaml"),
        root,
    )
    os.environ["SOLARCAST_MODEL_SOURCE"] = "local"
    os.environ["SOLARCAST_BUNDLE_PATH"] = str(root / "bundle" / "bundle.joblib")
    os.environ["SOLARCAST_DATA_DIR"] = str(root / "data")
    os.environ["SOLARCAST_MODEL_VERSION"] = "2"
    os.execvp(
        "gunicorn",
        [
            "gunicorn",
            "--bind",
            "0.0.0.0:8000",
            "--workers",
            "1",
            "--timeout",
            "120",
            "src.serving.app:create_app()",
        ],
    )


if __name__ == "__main__":
    main()
