"""Verify local replay artifacts before preparing a cloud deployment."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import yaml


def verify(root: Path, config: Path) -> list[str]:
    """Validate an explicit manifest and return verified relative paths."""
    manifest = yaml.safe_load(config.read_text(encoding="utf-8"))
    entries = manifest.get("artifacts") if isinstance(manifest, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError("Artifact manifest is empty or invalid")
    root = root.resolve()
    verified = []
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ValueError("Invalid artifact entry")
        relative = Path(entry["path"])
        target = (root / relative).resolve()
        if relative.is_absolute() or not target.is_relative_to(root):
            raise ValueError("Artifact path escapes project root")
        expected = entry.get("sha256")
        if (
            not isinstance(expected, str)
            or len(expected) != 64
            or any(char not in "0123456789abcdef" for char in expected)
        ):
            raise ValueError("Invalid artifact SHA-256")
        with target.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Artifact checksum mismatch: {relative}")
        verified.append(str(relative))
    if len(set(verified)) != len(verified):
        raise ValueError("Duplicate artifact path")
    return verified


def main() -> None:
    """Run the local preflight without writing to AWS."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/cloud_artifacts.yaml"))
    args = parser.parse_args()
    for path in verify(args.root, args.config):
        print(f"OK {path}")


if __name__ == "__main__":
    main()
