"""Add the verified SolarCast champion bundle to the BentoML model store."""

import argparse
import hashlib
import shutil
from pathlib import Path

import bentoml
from bentoml.exceptions import NotFound

TAG = "solarcast_f1:46017e50f06d"
SHA256 = "92be7a3938f0f04ef6a3a1ee62726fcbb89f89837f1d77c7b527354d10aebf03"


def main() -> None:
    """Verify the known champion bytes and save them under an immutable Bento tag."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    with args.bundle.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError("Bundle does not match the expected MLflow champion")
    try:
        existing = bentoml.models.get(TAG)
    except NotFound:
        existing = None
    if existing is not None:
        with Path(existing.path_of("bundle.joblib")).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
                raise ValueError("Existing Bento model has different bytes")
        print(existing.tag)
        return
    metadata = {"bundle_sha256": digest, "mlflow_run_id": "46017e50f06d41b386eaddbafa3e8187"}
    with bentoml.models.create(TAG, metadata=metadata) as model:
        shutil.copyfile(args.bundle, model.path_of("bundle.joblib"))
    print(model.tag)


if __name__ == "__main__":
    main()
