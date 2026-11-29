"""Verify the versioned Bento adapter loads only the expected model bytes."""

import hashlib
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipIf(importlib.util.find_spec("bentoml") is None, "BentoML is not installed")
class BentoServiceTests(unittest.TestCase):
    """Exercise lazy initialization without a running HTTP server."""

    def test_pinned_model_and_mismatch(self):
        from src.serving import bento_service

        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "bundle.joblib"
            bundle.write_bytes(b"verified model")
            expected_hash = hashlib.sha256(bundle.read_bytes()).hexdigest()
            fake_app = lambda environ, start: [b"ok"]  # noqa: E731
            with (
                patch.dict(os.environ, {"SOLARCAST_MODEL_SOURCE": "local"}),
                patch.object(bento_service, "MODEL_SHA256", expected_hash),
                patch.object(bento_service, "model") as model,
                patch.object(bento_service, "create_app", return_value=fake_app),
            ):
                model.resolve.return_value.path_of.return_value = str(bundle)
                self.assertEqual(bento_service.LazyFlask()({}, None), [b"ok"])
                self.assertEqual(os.environ["SOLARCAST_BUNDLE_PATH"], str(bundle))
                self.assertEqual(os.environ["SOLARCAST_MODEL_VERSION"], "2")
                bundle.write_bytes(b"changed model")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    bento_service.LazyFlask()({}, None)


if __name__ == "__main__":
    unittest.main()
