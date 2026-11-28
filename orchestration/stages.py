"""Container entrypoints for the SolarCast historical candidate pipeline."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from scripts.verify_snapshot import verify_snapshot

TARGETS = ("data/raw.dvc", "data/processed.dvc", "models/solarcast_f1_bundle.joblib.dvc")
INPUTS = ("hourly.parquet", "quarter_hourly.parquet", "hrrr_forecast_features.parquet")
TRACKING_URI = "https://dagshub.com/AwanTech095/SolarCast.mlflow"


def restore_snapshot(output: Path, dvc: str = "dvc") -> None:
    """Restore and verify the packet before exporting training inputs."""
    subprocess.run([dvc, "pull", "-r", "team", *TARGETS], check=True)
    verify_snapshot(Path.cwd())
    output.mkdir(parents=True, exist_ok=True)
    for name in INPUTS:
        shutil.copyfile(Path("data/processed") / name, output / name)


def train_candidate(inputs: Path, output: Path) -> None:
    """Train on the snapshot and package the newly produced candidate directory."""
    from src.models.train import run_training_pipeline

    if os.environ.get("MLFLOW_TRACKING_URI") != TRACKING_URI:
        raise ValueError("Set MLFLOW_TRACKING_URI to the SolarCast shared endpoint.")
    if not all((inputs / name).is_file() for name in INPUTS):
        raise FileNotFoundError("The restored training input artifact is incomplete.")
    output.mkdir(parents=True, exist_ok=True)
    result = run_training_pipeline(
        hourly_path=inputs / INPUTS[0],
        quarter_hourly_path=inputs / INPUTS[1],
        weather_path=inputs / INPUTS[2],
        models_dir=output / "models",
        reports_dir=output / "reports",
        register_candidate=False,
    )
    manifest = Path(result["candidate_manifest_path"]).resolve()
    relative = manifest.relative_to(output.resolve())
    (output / "candidate_path.txt").write_text(relative.as_posix(), encoding="utf-8")


def verify_candidate(candidate: Path, output: Path, eligibility: Path) -> None:
    """Re-evaluate exact candidate files and publish a typed gate result."""
    from src.models.candidates import evaluate_candidate_artifact

    root = candidate.resolve()
    manifest = (root / (root / "candidate_path.txt").read_text(encoding="utf-8").strip()).resolve()
    manifest.relative_to(root)
    result = evaluate_candidate_artifact(manifest)
    eligible = result["eligible"] is True
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    eligibility.parent.mkdir(parents=True, exist_ok=True)
    eligibility.write_text(json.dumps(eligible), encoding="utf-8")
    print(f"Candidate gate: {'eligible' if eligible else 'rejected'}")


def release_candidate(inputs: Path, candidate: Path, output: Path) -> None:
    """Calibrate and register the exact eligible candidate using shared artifacts."""
    import mlflow

    from orchestration.register_candidate import register_candidate
    from src.features.build_feature_table import generate_feature_table
    from src.models.bundle import load_bundle
    from src.models.candidates import evaluate_candidate_artifact
    from src.models.deviation import calibrate_deviation_bounds
    from src.models.deviation_workflow import compute_residuals

    if os.environ.get("MLFLOW_TRACKING_URI") != TRACKING_URI:
        raise ValueError("Set MLFLOW_TRACKING_URI to the SolarCast shared endpoint.")
    root = candidate.resolve()
    manifest_relative = (root / "candidate_path.txt").read_text(encoding="utf-8").strip()
    manifest_path = (root / manifest_relative).resolve()
    manifest_path.relative_to(root)
    if evaluate_candidate_artifact(manifest_path).get("eligible") is not True:
        raise ValueError("Candidate did not pass the saved-model gate")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    run_id = manifest["mlflow_run_id"]
    client = mlflow.tracking.MlflowClient()
    for existing in client.search_model_versions("name = 'solarcast-f1'"):
        if (existing.run_id == run_id
                and existing.tags.get("candidate_id") == manifest["candidate_id"]):
            calibration_path = existing.tags.get("calibration_artifact", "")
            parts = calibration_path.split("/")
            if len(parts) != 2 or parts[1] != "deviation.yaml":
                raise ValueError("Existing candidate has invalid calibration reference")
            version = register_candidate(run_id, parts[0], "solarcast-f1")
            output.mkdir(parents=True, exist_ok=True)
            client.download_artifacts(run_id, calibration_path, str(output))
            (output / "registration.json").write_text(json.dumps({
                "model_name": "solarcast-f1", "version": version, "run_id": run_id,
                "candidate_id": manifest["candidate_id"], "calibration": parts[0],
                "deployment_approved": False,
            }, indent=2), encoding="utf-8")
            return
    artifact_dir = f"deviation_calibration_{manifest['candidate_id']}"
    if any(item.path == artifact_dir for item in client.list_artifacts(run_id)):
        version = register_candidate(run_id, artifact_dir, "solarcast-f1")
        output.mkdir(parents=True, exist_ok=True)
        client.download_artifacts(run_id, f"{artifact_dir}/deviation.yaml", str(output))
        (output / "registration.json").write_text(json.dumps({
            "model_name": "solarcast-f1", "version": version, "run_id": run_id,
            "candidate_id": manifest["candidate_id"], "calibration": artifact_dir,
            "deployment_approved": False,
        }, indent=2), encoding="utf-8")
        return
    bundle_path = manifest_path.parent / manifest["bundle_file"]
    bundle = load_bundle(bundle_path)
    output.mkdir(parents=True, exist_ok=True)
    features = output / "features.parquet"
    generate_feature_table(
        hourly_path=inputs / INPUTS[0], quarter_hourly_path=inputs / INPUTS[1],
        weather_path=inputs / INPUTS[2], output_path=features, config=bundle.feature_config,
    )
    residuals = compute_residuals(
        "configs/evaluation.yaml", inputs / INPUTS[0], features, bundle_path,
    )
    features.unlink()
    calibration = output / "deviation.yaml"
    calibrate_deviation_bounds(residuals, calibration)
    client.log_artifact(run_id, str(calibration), artifact_dir)
    version = register_candidate(run_id, artifact_dir, "solarcast-f1")
    (output / "registration.json").write_text(json.dumps({
        "model_name": "solarcast-f1", "version": version, "run_id": run_id,
        "candidate_id": manifest["candidate_id"], "calibration": artifact_dir,
        "deployment_approved": False,
    }, indent=2), encoding="utf-8")


def promote_release(release: Path, output: Path) -> None:
    """Move the champion alias only after rechecking remote release evidence."""
    from orchestration.register_candidate import promote_candidate

    if os.environ.get("MLFLOW_TRACKING_URI") != TRACKING_URI:
        raise ValueError("Set MLFLOW_TRACKING_URI to the SolarCast shared endpoint.")
    info = json.loads((release / "registration.json").read_text(encoding="utf-8"))
    promote_candidate(info["run_id"], info["calibration"], info["model_name"], info["version"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({**info, "deployment_approved": True}, indent=2),
                      encoding="utf-8")


def main() -> None:
    """Execute one pipeline stage with explicit artifact paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    restore = stages.add_parser("restore")
    restore.add_argument("--output", type=Path, required=True)
    restore.add_argument("--dvc", default="dvc")
    train = stages.add_parser("train")
    train.add_argument("--inputs", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    verify = stages.add_parser("verify")
    verify.add_argument("--candidate", type=Path, required=True)
    verify.add_argument("--output", type=Path, required=True)
    verify.add_argument("--eligibility", type=Path, required=True)
    release = stages.add_parser("release")
    release.add_argument("--inputs", type=Path, required=True)
    release.add_argument("--candidate", type=Path, required=True)
    release.add_argument("--output", type=Path, required=True)
    promote = stages.add_parser("promote")
    promote.add_argument("--release", type=Path, required=True)
    promote.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "restore":
        restore_snapshot(args.output, args.dvc)
    elif args.stage == "train":
        train_candidate(args.inputs, args.output)
    elif args.stage == "verify":
        verify_candidate(args.candidate, args.output, args.eligibility)
    elif args.stage == "release":
        release_candidate(args.inputs, args.candidate, args.output)
    else:
        promote_release(args.release, args.output)


if __name__ == "__main__":
    main()
