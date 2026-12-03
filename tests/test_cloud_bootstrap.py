"""S3 bootstrap validates downloaded objects without network access."""

import hashlib
from pathlib import Path

import pytest
import yaml

from src.serving.cloud_bootstrap import retrieve


class FakeS3:
    def __init__(self, content):
        self.content = content
        self.calls = []

    def download_file(self, bucket, key, destination):
        self.calls.append((bucket, key))
        Path(destination).write_bytes(self.content)


def test_bootstrap_rejects_bad_hash_and_saves_matching_data(tmp_path):
    config = tmp_path / "manifest.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "artifacts": [
                    {
                        "key": "data/x",
                        "destination": "data/x",
                        "sha256": hashlib.sha256(b"ok").hexdigest(),
                    }
                ]
            }
        )
    )
    client = FakeS3(b"wrong")
    with pytest.raises(ValueError, match="checksum"):
        retrieve(client, "bucket", "releases/v2", config, tmp_path / "out")
    assert not (tmp_path / "out/data/x").exists()
    client.content = b"ok"
    retrieve(client, "bucket", "releases/v2", config, tmp_path / "out")
    assert (tmp_path / "out/data/x").read_bytes() == b"ok"
    assert client.calls[-1] == ("bucket", "releases/v2/data/x")


def test_bootstrap_rejects_escape(tmp_path):
    config = tmp_path / "manifest.yaml"
    config.write_text(
        yaml.safe_dump({"artifacts": [{"key": "x", "destination": "../x", "sha256": "a" * 64}]})
    )
    with pytest.raises(ValueError, match="Unsafe"):
        retrieve(FakeS3(b"x"), "bucket", "v2", config, tmp_path / "out")


def test_download_failure_prevents_server_start(tmp_path, monkeypatch):
    """The API cannot start if the artifact download or verification fails."""
    from src.serving import cloud_bootstrap

    monkeypatch.setenv("SOLARCAST_S3_BUCKET", "bucket")
    monkeypatch.setenv("SOLARCAST_S3_PREFIX", "release/v2")
    monkeypatch.setenv("SOLARCAST_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(cloud_bootstrap.boto3, "client", lambda *_: object())
    monkeypatch.setattr(
        cloud_bootstrap, "retrieve", lambda *_: (_ for _ in ()).throw(ValueError("bad hash"))
    )
    monkeypatch.setattr(cloud_bootstrap.os, "execvp", lambda *_: pytest.fail("server started"))
    with pytest.raises(ValueError, match="bad hash"):
        cloud_bootstrap.main()
