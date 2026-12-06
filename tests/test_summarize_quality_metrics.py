"""Check that the DVC summary preserves quality data and rejects bad inputs."""

import pytest

from scripts.summarize_quality_metrics import summarize


def test_quality_summary_counts() -> None:
    metrics = ('# TYPE solarcast_historical_quality_hours gauge\n'
               'solarcast_historical_quality_hours{site_id="2107",flag="VALID"} 4\n'
               'solarcast_historical_quality_hours{site_id="2107",flag="MISSING_DATA"} 2\n')
    assert summarize(metrics) == {
        "site_id": "2107", "total_hours": 6, "flags": {"VALID": 4, "MISSING_DATA": 2}
    }


@pytest.mark.parametrize("metrics", [
    "",
    "solarcast_historical_quality_hours broken 4",
    'solarcast_historical_quality_hours{site_id="2",flag="VALID"} 1',
])
def test_quality_summary_rejects_invalid_data(metrics: str) -> None:
    with pytest.raises(ValueError):
        summarize(metrics)
