"""Check that historical quality graphs reflect the source flags."""

import pandas as pd
import pytest

from scripts.generate_quality_metrics import quality_metrics


def test_quality_metrics_count_each_recorded_flag() -> None:
    data = pd.DataFrame({
        "site_id": ["2107", "2107"],
        "interval_start_utc": ["2020-01-01T00:00Z", "2020-01-01T01:00Z"],
        "quality_flag": ["VALID", "MISSING_DATA"],
    })
    result = quality_metrics(data)
    assert 'flag="VALID"} 1' in result
    assert 'flag="MISSING_DATA"} 1' in result


def test_quality_metrics_reject_duplicate_hours() -> None:
    data = pd.DataFrame({
        "site_id": ["2107", "2107"],
        "interval_start_utc": ["2020-01-01T00:00Z", "2020-01-01T00:00Z"],
        "quality_flag": ["VALID", "VALID"],
    })
    with pytest.raises(ValueError, match="duplicated"):
        quality_metrics(data)
