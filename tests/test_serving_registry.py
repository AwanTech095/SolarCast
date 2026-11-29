"""Check registry-backed model loading without network access."""

import hashlib
from types import SimpleNamespace

import pytest
from sklearn.dummy import DummyRegressor

from src.models.bundle import ModelBundle, save_bundle
from src.serving import registry


def test_registry_loads_only_hash_verified_approved_bundle(tmp_path, monkeypatch) -> None:
    """Use the registry's actual run and version, and fail before unpickling changed bytes."""
    estimator = DummyRegressor(strategy="constant", constant=1.0).fit([[1]], [1])
    bundle = ModelBundle(estimator, ["x"], {}, {}, "run-1", feature_config={"site_id": "2107"})
    path = save_bundle(bundle, tmp_path / "bundle.joblib")
    version = SimpleNamespace(
        run_id="run-1", version="7", tags={
            "deployment_approved": "true",
            "bundle_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        },
    )

    class Client:
        def get_model_version_by_alias(self, name, alias):
            assert (name, alias) == ("solarcast-f1", "champion")
            return version

        def download_artifacts(self, run_id, artifact, directory):
            assert (run_id, artifact) == ("run-1", "bundle/bundle.joblib")
            return str(path)

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "file:///test")
    monkeypatch.setattr(registry, "MlflowClient", Client)
    loaded, model_version, digest = registry.load_registry_champion()
    assert loaded.mlflow_run_id == "run-1"
    assert model_version == "7" and digest == version.tags["bundle_sha256"]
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
