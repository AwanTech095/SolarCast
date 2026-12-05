"""Tests for accurate historical quality and metadata snapshots."""

import pandas as pd
import pytest

from scripts.update_quality_dashboard import build_model_panel, build_quality_panel


def test_quality_counts_missing_without_imputing_zero() -> None:
    data = pd.DataFrame({
        "site_id": ["2107", "2107"],
        "interval_start_utc": ["2020-01-01T00:00Z", "2020-01-01T01:00Z"],
        "target_kwh": [1.0, None], "quality_flag": ["VALID", "MISSING_DATA"],
    })
    content = build_quality_panel(data, "sourcehash")["options"]["content"]
    assert "| MISSING_DATA | 1 |" in content
    assert "Missing energy targets: **1**" in content
    assert "not live data" in content


def test_model_snapshot_requires_real_metadata() -> None:
    with pytest.raises(ValueError, match="missing required"):
        build_model_panel({"model_version": "2"}, "2026-12-05 UTC")
