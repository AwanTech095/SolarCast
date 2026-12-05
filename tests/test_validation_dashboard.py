"""Verify the historical dashboard preserves sample values and scope."""

import pandas as pd
import pytest

from scripts.update_validation_dashboard import build_panel


def test_panel_uses_only_valid_daylight_rows() -> None:
    records = pd.DataFrame({
        "timestamp": ["2021-06-15T18:00:00Z", "2021-06-15T19:00:00Z"],
        "forecast": [100.0, 999.0],
        "actual": [110.0, 999.0],
        "quality_flag": ["VALID", "MISSING"],
        "is_daylight": [True, True],
    })
    content = build_panel(records, "2021-06-15")["options"]["content"]
    assert "100.00 | 110.00 | 10.00" in content
    assert "999.00" not in content
    assert "10.00 kWh" in content
    assert "not live forecasts" in content


def test_panel_rejects_missing_date() -> None:
    records = pd.DataFrame({
        "timestamp": ["2021-06-15T18:00:00Z"], "forecast": [1.0], "actual": [1.0],
        "quality_flag": ["VALID"], "is_daylight": [True],
    })
    with pytest.raises(ValueError, match="no valid daylight"):
        build_panel(records, "2020-01-01")
