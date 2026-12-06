"""Summarize the existing hourly-quality metrics as a small JSON artifact."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

LINE = re.compile(
    r'^solarcast_historical_quality_hours\{site_id="(?P<site>\d+)",'
    r'flag="(?P<flag>[A-Z_]+)"\} (?P<count>\d+)$'
)


def summarize(metrics: str) -> dict:
    """Parse a single site's recorded quality counts, rejecting malformed metrics."""
    counts: dict[str, int] = {}
    site = None
    for line in metrics.splitlines():
        if not line or line.startswith("#"):
            continue
        match = LINE.fullmatch(line)
        if not match:
            raise ValueError(f"Unexpected quality metric: {line}")
        if site is not None and site != match["site"]:
            raise ValueError("Expected quality metrics for one site")
        site = match["site"]
        if match["flag"] in counts:
            raise ValueError("Duplicate quality flag")
        counts[match["flag"]] = int(match["count"])
    if not counts or site != "2107":
        raise ValueError("Expected quality metrics for site 2107")
    return {"site_id": site, "total_hours": sum(counts.values()), "flags": counts}


def main() -> None:
    """Read the validated metrics and write a deterministic summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.input.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Summarized {result['total_hours']} historical hours for site {result['site_id']}")


if __name__ == "__main__":
    main()
