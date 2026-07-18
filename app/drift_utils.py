"""Feature-drift check comparing recent inputs against the training baseline.

Ships two options:
- `check_drift_simple`: a dependency-light statistical check (z-score of the
  recent mean vs. the training mean/std), good enough for the demo and for
  running inside the Airflow DAG without pulling in Evidently.
- Swap in Evidently AI's `DataDriftPreset` here later for a fuller report
  without changing the function signature callers depend on.
"""

from datetime import datetime, timezone

# Training-time baseline stats per feature — populate these from the
# training run's summary statistics (mean/std over the training window).
# In production, load this from an MLflow run artifact instead of hardcoding
# (train.py logs baseline_feature_stats.json for exactly this purpose).
BASELINE_STATS = {
    "residual_load_mwh": {"mean": 29477.61, "std": 4200.0},
    "total_renewable_mwh": {"mean": 24050.89, "std": 6500.0},
    "renewable_pct": {"mean": 45.0, "std": 15.0},
}

Z_SCORE_MONITOR_THRESHOLD = 2.0
Z_SCORE_DRIFT_THRESHOLD = 3.0


def check_drift_simple(recent_means: dict) -> dict:
    """Compare recent per-feature means against training baseline via z-score.

    `recent_means` — dict of feature_name -> mean value observed recently
    (e.g. over the last 24-48 hours), computed by the caller from ClickHouse.
    """
    per_feature = {}
    worst_z = 0.0

    for feature, baseline in BASELINE_STATS.items():
        value = recent_means.get(feature)
        if value is None:
            continue
        z = abs(value - baseline["mean"]) / baseline["std"]
        per_feature[feature] = round(z, 2)
        worst_z = max(worst_z, z)

    if worst_z >= Z_SCORE_DRIFT_THRESHOLD:
        status = "drift_detected"
    elif worst_z >= Z_SCORE_MONITOR_THRESHOLD:
        status = "monitor"
    else:
        status = "stable"

    return {
        "status": status,
        "checked_at": datetime.now(timezone.utc),
        "details": {"z_scores": per_feature, "worst_z": round(worst_z, 2)},
    }
