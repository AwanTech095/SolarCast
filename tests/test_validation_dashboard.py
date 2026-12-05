"""Verify the plotted historical values preserve exact hours and gaps."""

import pandas as pd
import pytest

from scripts.update_validation_dashboard import validation_metrics, validation_sample, write_graph


def test_sample_filters_invalid_hours_and_graphs_real_values(tmp_path) -> None:
    data = pd.DataFrame({
        "timestamp": ["2021-06-15T18:00Z", "2021-06-15T19:00Z"],
        "forecast": [100.0, 999.0], "actual": [110.0, 999.0],
        "quality_flag": ["VALID", "MISSING"], "is_daylight": [True, True],
    })
    sample = validation_sample(data, "2021-06-15")
    assert sample.loc[pd.Timestamp("2021-06-15T18:00Z"), "actual"] == 110.0
    assert pd.isna(sample.loc[pd.Timestamp("2021-06-15T19:00Z"), "actual"])
    metrics = validation_metrics(sample)
    assert 'hour_utc="2021-06-15 18:00",kind="actual"} 110' in metrics
    assert '2021-06-15 19:00' not in metrics
    output = tmp_path / "plot.png"
    write_graph(sample, "2021-06-15", output)
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_duplicate_hour_is_rejected() -> None:
    data = pd.DataFrame({
        "timestamp": ["2021-06-15T18:00Z", "2021-06-15T18:00Z"],
        "forecast": [1.0, 1.0], "actual": [1.0, 1.0],
        "quality_flag": ["VALID", "VALID"], "is_daylight": [True, True],
    })
    with pytest.raises(ValueError, match="duplicate"):
        validation_sample(data, "2021-06-15")
