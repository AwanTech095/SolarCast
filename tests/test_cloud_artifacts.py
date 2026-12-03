"""Preflight rejects missing, altered or unsafe artifacts."""

import hashlib

import pytest
import yaml

from scripts.check_cloud_artifacts import verify


def test_artifact_preflight(tmp_path):
    data = tmp_path / "data.bin"
    data.write_bytes(b"valid")
    config = tmp_path / "manifest.yaml"
    config.write_text(
        yaml.safe_dump(
            {"artifacts": [{"path": "data.bin", "sha256": hashlib.sha256(b"valid").hexdigest()}]}
        )
    )
    assert verify(tmp_path, config) == ["data.bin"]
    data.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        verify(tmp_path, config)
    data.unlink()
    with pytest.raises(FileNotFoundError):
        verify(tmp_path, config)
    config.write_text(yaml.safe_dump({"artifacts": [{"path": "../outside", "sha256": "a" * 64}]}))
    with pytest.raises(ValueError, match="escapes"):
        verify(tmp_path, config)
