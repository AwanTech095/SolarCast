"""Submit and wait for a KFP run from an isolated SDK environment."""

import argparse
import contextlib
import os
import sys

from kfp import Client


def main() -> None:
    """Emit only a run ID on stdout when submitting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["submit", "wait"])
    parser.add_argument("identifier", help="Run name for submit or run ID for wait")
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()
    namespace = os.environ["SOLARCAST_KFP_NAMESPACE"]
    with contextlib.redirect_stdout(sys.stderr):
        client = Client(
            host=os.environ["SOLARCAST_KFP_HOST"],
            namespace=namespace,
            existing_token=os.environ.get("SOLARCAST_KFP_TOKEN"),
        )
        if args.action == "submit":
            submitted = client.create_run_from_pipeline_package(
                os.environ["SOLARCAST_PIPELINE_PACKAGE"],
                arguments={"promote_to_champion": args.promote},
                run_name=args.identifier, experiment_name="SolarCast", namespace=namespace,
            )
        else:
            completed = client.wait_for_run_completion(
                args.identifier, timeout=10_200, sleep_duration=30,
            )
            if completed.state != "SUCCEEDED":
                raise RuntimeError(f"Kubeflow run {args.identifier} ended in {completed.state}")
            return
    print(submitted.run_id)


if __name__ == "__main__":
    main()
