"""Plot a controlled historical weather-drift comparison for local Grafana."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from src.models.drift import InputDriftMonitor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FEATURES = ["tmp_c", "tcdc_pct"]


def compare_drift(features: pd.DataFrame, hourly: pd.DataFrame) -> tuple[dict, dict]:
    """Compare clean and deliberately shifted development data at one virtual check."""
    features = features.copy()
    hourly = hourly.copy()
    features["event_timestamp"] = pd.to_datetime(features["event_timestamp"], utc=True)
    hourly["interval_start_utc"] = pd.to_datetime(hourly["interval_start_utc"], utc=True)
    for data, key in ((features, "event_timestamp"), (hourly, "interval_start_utc")):
        if not data["site_id"].astype(str).eq("2107").all() or data[key].duplicated().any():
            raise ValueError("Expected unique site 2107 hourly data")
    good = hourly.loc[
        hourly["quality_flag"].eq("VALID") & hourly["is_daylight"].eq(True),  # noqa: E712
        ["site_id", "interval_start_utc"],
    ].copy()
    features["site_id"] = features["site_id"].astype(str)
    good["site_id"] = good["site_id"].astype(str)
    data = features.merge(
        good, left_on=["site_id", "event_timestamp"],
        right_on=["site_id", "interval_start_utc"], validate="one_to_one",
    )
    end = pd.Timestamp("2021-07-01", tz="UTC")
    start = end - pd.Timedelta(days=14)
    reference = data[data["event_timestamp"] < start].copy()
    current = data[(data["event_timestamp"] >= start) & (data["event_timestamp"] < end)].copy()
    shifted = current.copy()
    shifted["tmp_c"] += 8.0
    shifted["tcdc_pct"] *= 0.6
    clean, _ = InputDriftMonitor(monitored_features=FEATURES).evaluate_check(
        end, current, reference
    )
    altered, _ = InputDriftMonitor(monitored_features=FEATURES).evaluate_check(
        end, shifted, reference
    )
    if clean["decision"] == "insufficient_data" or altered["decision"] == "insufficient_data":
        raise ValueError("Insufficient valid data for a meaningful drift comparison")
    return clean, altered


def write_graph(clean: dict, altered: dict, output: Path) -> None:
    """Plot PSI scores and the configured per-feature threshold, not an alert event."""
    labels = ["Temperature", "Cloud cover"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 4.2), layout="constrained")
    fig.patch.set_facecolor("#181b1f")
    ax.set_facecolor("#181b1f")
    ax.bar(x - 0.18, [clean["psi_scores"][f] for f in FEATURES], 0.36,
           color="#73bf69", label="Historical inputs")
    ax.bar(x + 0.18, [altered["psi_scores"][f] for f in FEATURES], 0.36,
           color="#ffb357", label="Controlled weather shift")
    ax.axhline(0.20, color="#ff7383", linestyle="--", label="Per-feature threshold 0.20")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Population Stability Index (PSI)")
    ax.set_title("Historical replay · 2021-07-01 UTC · controlled shift, not live drift")
    ax.title.set_color("#e8e8e8")
    ax.yaxis.label.set_color("#cccccc")
    ax.tick_params(colors="#cccccc")
    for spine in ax.spines.values():
        spine.set_color("#6e7781")
    ax.grid(axis="y", color="#6e7781", alpha=0.25)
    ax.legend(facecolor="#22252b", edgecolor="#555b65", labelcolor="#e8e8e8")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + ".tmp")
    fig.savefig(temp, format="png", dpi=140)
    plt.close(fig)
    temp.replace(output)


def drift_metrics(clean: dict, altered: dict) -> str:
    """Expose scores from one historical check as labeled, non-live gauges."""
    lines = [
        "# HELP solarcast_historical_drift_psi PSI from one controlled historical check.",
        "# TYPE solarcast_historical_drift_psi gauge",
    ]
    for scenario, result in (("historical", clean), ("controlled_shift", altered)):
        for feature in FEATURES:
            score = result["psi_scores"][feature]
            if not np.isfinite(score) or score < 0:
                raise ValueError("Drift PSI must be finite and nonnegative")
            lines.append(
                f'solarcast_historical_drift_psi{{site_id="2107",'
                f'check_utc="2021-07-01",scenario="{scenario}",feature="{feature}"}} {score}'
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Calculate and plot the existing monitor's scores from local parquet files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features", type=Path, default=Path("data/processed/feast/features_set_b.parquet")
    )
    parser.add_argument("--hourly", type=Path, default=Path("data/processed/hourly.parquet"))
    parser.add_argument("--output", type=Path, default=Path("tmp/historical-quality/drift"))
    args = parser.parse_args()
    clean, altered = compare_drift(pd.read_parquet(args.features), pd.read_parquet(args.hourly))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_name(args.output.name + ".tmp")
    temp.write_bytes(drift_metrics(clean, altered).encode("utf-8"))
    temp.replace(args.output)
    print(f"Clean: {clean['psi_scores']}; controlled shift: {altered['psi_scores']}")
    print(f"One check only; no persistent-drift alert claimed. Metrics: {args.output}")


if __name__ == "__main__":
    main()
