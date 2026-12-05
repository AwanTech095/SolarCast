"""Configure native Grafana panels for historical validation and drift gauges."""

from __future__ import annotations

import json
from pathlib import Path


def update_dashboard(path: Path) -> None:
    """Replace image panels with Prometheus-backed categorical gauges."""
    dashboard = json.loads(path.read_text(encoding="utf-8"))
    for panel in dashboard["panels"]:
        if panel["id"] not in (6, 9):
            continue
        is_validation = panel["id"] == 6
        if is_validation:
            panel["title"] = "Historical validation: forecast vs actual (kWh)"
        panel["type"] = "bargauge"
        panel["gridPos"] = (
            {"h": 30, "w": 24, "x": 0, "y": 24}
            if is_validation else {"h": 10, "w": 24, "x": 0, "y": 64}
        )
        panel["description"] = (
            "Historical development-fold predictions and actual kWh for each labeled UTC hour; "
            "not live or deployed-model performance. Excluded hours are absent."
            if is_validation else
            "One historical controlled weather-shift check. PSI > 0.20 on at least two "
            "features for two consecutive checks is required for an alert. Not live drift."
        )
        panel["datasource"] = {"type": "prometheus", "uid": "prometheus"}
        panel["targets"] = [{
            "expr": "solarcast_validation_energy_kwh" if is_validation
            else "solarcast_historical_drift_psi",
            "instant": True, "range": False,
            "legendFormat": "{{hour_utc}} · {{kind}}" if is_validation
            else "{{feature}} · {{scenario}}",
            "refId": "A",
        }]
        panel["options"] = {
            "orientation": "horizontal", "displayMode": "basic", "showUnfilled": False,
            "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
        }
        panel["fieldConfig"] = {"defaults": {"min": 0, "unit": "short"}, "overrides": []}
        if not is_validation:
            panel["fieldConfig"]["defaults"]["thresholds"] = {
                "mode": "absolute", "steps": [
                    {"color": "green", "value": None}, {"color": "red", "value": 0.2},
                ],
            }
    for panel in dashboard["panels"]:
        if panel["id"] == 7:
            panel["gridPos"]["y"] = 54
    path.write_text(json.dumps(dashboard, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    update_dashboard(Path("monitoring/grafana/dashboards/solarcast.json"))
