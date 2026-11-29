"""Check registry-backed model loading without network access."""

import hashlib
from types import SimpleNamespace

import pytest
import yaml
from sklearn.dummy import DummyRegressor

from src.models.bundle import ModelBundle, save_bundle
from src.serving import registry


def test_registry_loads_only_hash_verified_approved_bundle(tmp_path, monkeypatch) -> None:
    """Use the registry's actual run and version, and fail before unpickling changed bytes."""
    estimator = DummyRegressor(strategy="constant", constant=1.0).fit([[1]], [1])
    bundle = ModelBundle(estimator, ["x"], {}, {}, "run-1", feature_config={"site_id": "2107"})
    path = save_bundle(bundle, tmp_path / "bundle.joblib")
    bundle_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    calibration = tmp_path / "deviation.yaml"
    config = {"provenance": {"model_bundle_sha256": bundle_hash,
                             "source_mlflow_run_id": "run-1",
                             "method": "cloned_bundle_expanding_dev_folds",
                             "site_id": "2107", "feature_schema_version": "1.1.0"},
              "bounds": {"clear": {"bound_low": -1, "bound_high": 1}}}
    calibration.write_text(yaml.safe_dump(config), encoding="utf-8")
    version = SimpleNamespace(
        run_id="run-1", version="7", tags={
            "deployment_approved": "true",
            "bundle_sha256": bundle_hash,
            "calibration_artifact": "calibration/deviation.yaml",
            "calibration_sha256": hashlib.sha256(calibration.read_bytes()).hexdigest(),
        },
    )

    class Client:
        def get_model_version_by_alias(self, name, alias):
            assert (name, alias) == ("solarcast-f1", "champion")
            return version

        def download_artifacts(self, run_id, artifact, directory):
            assert run_id == "run-1"
            return str({"bundle/bundle.joblib": path,
                        "calibration/deviation.yaml": calibration}[artifact])

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "file:///test")
    monkeypatch.setattr(registry, "MlflowClient", Client)
    loaded, model_version, digest, loaded_config, calibration_hash = (
        registry.load_registry_champion()
    )
    assert loaded.mlflow_run_id == "run-1"
    assert model_version == "7" and digest == version.tags["bundle_sha256"]
    assert loaded_config == config and calibration_hash == version.tags["calibration_sha256"]
    calibration.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="calibration hash mismatch"):
        registry.load_registry_champion()
    config["provenance"]["source_mlflow_run_id"] = "wrong-run"
    calibration.write_text(yaml.safe_dump(config), encoding="utf-8")
    version.tags["calibration_sha256"] = hashlib.sha256(calibration.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="does not match"):
        registry.load_registry_champion()
    path.write_bytes(path.read_bytes() + b"changed")
    monkeypatch.setattr(registry, "load_bundle", lambda _: pytest.fail("Loaded altered bundle"))
    with pytest.raises(ValueError, match="hash mismatch"):
        registry.load_registry_champion()


def test_registry_rejects_unapproved_version(monkeypatch) -> None:
    class Client:
        def get_model_version_by_alias(self, name, alias):
            return SimpleNamespace(run_id="run-1", tags={"deployment_approved": "false"})

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "file:///test")
    monkeypatch.setattr(registry, "MlflowClient", Client)
    with pytest.raises(ValueError, match="not approved"):
        registry.load_registry_champion()
