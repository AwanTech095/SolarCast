"""Package the SolarCast Flask API as a BentoML service."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from threading import Lock

import bentoml
from a2wsgi import WSGIMiddleware

from src.serving.app import create_app

MODEL_TAG = "solarcast_f1:46017e50f06d"
MODEL_SHA256 = "92be7a3938f0f04ef6a3a1ee62726fcbb89f89837f1d77c7b527354d10aebf03"
model = bentoml.models.BentoModel(MODEL_TAG)


class LazyFlask:
    """Initialize the shared Flask application when the service receives traffic."""

    def __init__(self) -> None:
        self.app = None
        self.lock = Lock()

    def __call__(self, environ, start_response):
        if self.app is None:
            with self.lock:
                if self.app is None:
                    if os.environ.get("SOLARCAST_MODEL_SOURCE", "local") == "local":
                        bundle_path = Path(model.resolve().path_of("bundle.joblib"))
                        with bundle_path.open("rb") as stream:
                            if hashlib.file_digest(stream, "sha256").hexdigest() != MODEL_SHA256:
                                raise ValueError("Bento model bundle hash mismatch")
                        os.environ["SOLARCAST_BUNDLE_PATH"] = str(bundle_path)
                        os.environ["SOLARCAST_MODEL_VERSION"] = "2"
                    self.app = create_app()
        return self.app(environ, start_response)


@bentoml.service(name="solarcast_replay")
@bentoml.asgi_app(WSGIMiddleware(LazyFlask()), path="/solar")
class SolarCastBento:
    """Serve the versioned model bundle through the shared Flask API."""

    bundle = model
