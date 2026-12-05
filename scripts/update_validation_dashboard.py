"""Generate an explicitly historical validation plot from recorded fold results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def validation_sample(records: pd.DataFrame, date: str) -> pd.DataFrame:
    """Return exact UTC daylight rows, leaving gaps for missing or invalid hours."""
    data = records.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True, errors="raise")
    start = pd.Timestamp(date, tz="UTC")
    if start != start.normalize():
        raise ValueError("Date must identify a UTC day")
    data = data[data["timestamp"].between(start, start + pd.Timedelta(hours=23))]
    if data.empty or data["timestamp"].duplicated().any():
        raise ValueError("Date has no records or contains duplicate hours")
    valid = data["quality_flag"].eq("VALID") & data["is_daylight"].eq(True)  # noqa: E712
    data = data.loc[valid, ["timestamp", "forecast", "actual"]].set_index("timestamp")
    if data.empty or not np.isfinite(data[["forecast", "actual"]].to_numpy()).all():
        raise ValueError("No valid daylight values or non-finite forecast/actual")
    return data.reindex(pd.date_range(start, periods=24, freq="h"))


def write_graph(sample: pd.DataFrame, date: str, output: Path) -> None:
    """Write the source values as a static, clearly labeled historical graph."""
    valid = sample.dropna(subset=["forecast", "actual"])
    mae = (valid["forecast"] - valid["actual"]).abs().mean()
    fig, ax = plt.subplots(figsize=(11, 4.4), layout="constrained")
    fig.patch.set_facecolor("#181b1f")
    ax.set_facecolor("#181b1f")
    ax.plot(
        sample.index.hour, sample["forecast"], color="#73bf69", marker="o",
        label="Validation forecast",
    )
    ax.plot(
        sample.index.hour, sample["actual"], color="#ffb357", marker="o",
        label="Recorded actual",
    )
    ax.set_title(f"Site 2107 · {date} UTC · {len(valid)} daylight hours · MAE {mae:.2f} kWh")
    ax.set_xlabel("Hour starting (UTC)")
    ax.set_ylabel("Energy during the hour (kWh)")
    ax.set_xticks(range(0, 24, 2))
    ax.title.set_color("#e8e8e8")
    ax.xaxis.label.set_color("#cccccc")
    ax.yaxis.label.set_color("#cccccc")
    ax.tick_params(colors="#cccccc")
    for spine in ax.spines.values():
        spine.set_color("#6e7781")
    ax.grid(color="#6e7781", alpha=0.25)
    ax.legend(facecolor="#22252b", edgecolor="#555b65", labelcolor="#e8e8e8")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + ".tmp")
    fig.savefig(temp, format="png", dpi=140)
    plt.close(fig)
    temp.replace(output)


def validation_metrics(sample: pd.DataFrame) -> str:
    """Expose historical hour labels as gauges, not as current production values."""
    lines = [
        "# HELP solarcast_validation_energy_kwh Historical development-fold validation energy.",
        "# TYPE solarcast_validation_energy_kwh gauge",
    ]
    for timestamp, row in sample.dropna(subset=["forecast", "actual"]).iterrows():
        for kind in ("forecast", "actual"):
            lines.append(
                f'solarcast_validation_energy_kwh{{site_id="2107",'
                f'hour_utc="{timestamp:%Y-%m-%d %H:%M}",kind="{kind}"}} {row[kind]:.12g}'
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Generate historical metrics for the local Grafana dashboard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path("data/processed/validation_residuals.parquet")
    )
    parser.add_argument("--date", default="2021-06-15")
    parser.add_argument("--output", type=Path, default=Path("tmp/historical-quality/validation"))
    args = parser.parse_args()
    sample = validation_sample(pd.read_parquet(args.source), args.date)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_name(args.output.name + ".tmp")
    temp.write_bytes(validation_metrics(sample).encode("utf-8"))
    temp.replace(args.output)
    print(f"Wrote historical validation metrics: {args.output}")


if __name__ == "__main__":
    main()
