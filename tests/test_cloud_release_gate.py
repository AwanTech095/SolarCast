"""Test that a cloud release is bound to the approved frozen model."""

import pytest
import yaml

from scripts.verify_cloud_release import verify_approved_release


def test_release_gate_rejects_wrong_version_or_bundle(tmp_path):
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(yaml.safe_dump({"artifacts": [
        {"key": "bundle/bundle.joblib", "sha256": "a" * 64},
    ]}), encoding="utf-8")
    verify_approved_release("2", "a" * 64, manifest)
    with pytest.raises(ValueError, match="does not match"):
        verify_approved_release("3", "a" * 64, manifest)
    with pytest.raises(ValueError, match="does not match"):
        verify_approved_release("2", "b" * 64, manifest)
