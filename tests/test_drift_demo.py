"""Safety checks for the controlled historical drift display."""

import pandas as pd
import pytest

from scripts.generate_drift_demo import compare_drift


def test_rejects_mixed_sites() -> None:
    features = pd.DataFrame({"site_id": ["2107", "9999"], "event_timestamp": [
        "2021-06-01T00:00Z", "2021-06-01T01:00Z",
    ]})
    hourly = pd.DataFrame({"site_id": ["2107"], "interval_start_utc": ["2021-06-01T00:00Z"]})
    with pytest.raises(ValueError, match="site 2107"):
        compare_drift(features, hourly)
