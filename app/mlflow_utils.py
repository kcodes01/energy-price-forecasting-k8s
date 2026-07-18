"""Helpers for talking to the MLflow tracking server and model registry."""

import os
from datetime import datetime
from functools import lru_cache

import mlflow
from mlflow.tracking import MlflowClient

REGISTERED_MODEL_NAME = os.environ.get(
    "MLFLOW_MODEL_NAME", "energy-price-forecaster"
)


def _client() -> MlflowClient:
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    return MlflowClient()


@lru_cache(maxsize=1)
def load_production_model():
    """Load the current Production-stage model from the registry.

    Cached for the life of the process — call `refresh_model_cache()` after
    a new promotion so the running API picks up the new version without a
    full restart.
    """
    model_uri = f"models:/{REGISTERED_MODEL_NAME}/Production"
    return mlflow.pyfunc.load_model(model_uri)


def refresh_model_cache():
    load_production_model.cache_clear()
    load_quantile_models.cache_clear()
    load_production_model()


@lru_cache(maxsize=1)
def load_quantile_models():
    """Load the 10th/90th percentile models for the current Production run.

    Returns (lower_model, upper_model), or (None, None) if the Production
    version predates quantile-model logging (older runs only have the
    point-estimate "model" artifact) — callers should fall back gracefully.
    """
    info = get_production_model_info()
    run_id = info.get("run_id")
    if not run_id:
        return None, None
    try:
        lower = mlflow.pyfunc.load_model(f"runs:/{run_id}/model_q10")
        upper = mlflow.pyfunc.load_model(f"runs:/{run_id}/model_q90")
        return lower, upper
    except Exception:
        return None, None


def get_production_model_info() -> dict:
    """Metadata about the current Production model: version, metrics, dates.

    Powers the /model/info endpoint and the model card on the home page.
    """
    client = _client()
    versions = client.get_latest_versions(REGISTERED_MODEL_NAME, stages=["Production"])
    if not versions:
        return {
            "model_version": "none",
            "algorithm": "unknown",
            "stage": "none",
            "trained_at": None,
            "promoted_at": None,
            "run_id": None,
            "metrics": {},
        }

    mv = versions[0]
    run = client.get_run(mv.run_id)
    metrics = run.data.metrics
    tags = run.data.tags

    return {
        "model_version": mv.version,
        "algorithm": tags.get("algorithm", "unknown"),
        "stage": mv.current_stage,
        "trained_at": datetime.fromtimestamp(run.info.start_time / 1000),
        "promoted_at": (
            datetime.fromtimestamp(mv.last_updated_timestamp / 1000)
            if mv.last_updated_timestamp
            else None
        ),
        "run_id": mv.run_id,
        "metrics": {
            "rmse": metrics.get("rmse"),
            "mae": metrics.get("mae"),
            "r2": metrics.get("r2"),
            # mape_pct is intentionally not surfaced here — it's logged to
            # MLflow directly by train.py, but unreliable for electricity
            # prices that cross/approach zero (a handful of near-zero-price
            # hours can inflate it to 100%+ even when RMSE/MAE look normal).
            # Still viewable in the MLflow UI for anyone who wants the raw
            # number, just not shown as a headline metric on this dashboard.
            "interval_coverage_calibrated": metrics.get("interval_coverage_calibrated"),
            "conformal_correction": metrics.get("conformal_correction"),
        },
    }


def get_production_baseline_stats() -> dict | None:
    """Load the real training-time feature stats logged by train.py
    (baseline_feature_stats.json) for whichever run is currently in
    Production — this is what drift detection should compare against,
    instead of a hardcoded guess.

    Returns None if the Production run predates this being logged, or if
    it can't be fetched for any reason — callers should fall back to a
    hardcoded default in that case, same pattern as load_quantile_models().
    """
    info = get_production_model_info()
    run_id = info.get("run_id")
    if not run_id:
        return None
    try:
        client = _client()
        local_path = client.download_artifacts(run_id, "baseline_feature_stats.json")
        import json
        with open(local_path) as f:
            return json.load(f)
    except Exception:
        return None


def get_all_versions_summary() -> list[dict]:
    """Version + stage + metrics for every registered model version.

    Powers the model registry / comparison table — shows the full iteration
    history (every training run, not just whichever is currently promoted),
    so you can see how metrics evolved across runs at a glance.
    """
    client = _client()
    versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")

    summaries = []
    for v in versions:
        run = client.get_run(v.run_id)
        metrics = run.data.metrics
        tags = run.data.tags
        summaries.append({
            "version": v.version,
            "stage": v.current_stage,
            "run_id": v.run_id,
            "algorithm": tags.get("algorithm", "unknown"),
            "trained_at": datetime.fromtimestamp(run.info.start_time / 1000),
            "metrics": {
                "rmse": metrics.get("rmse"),
                "mae": metrics.get("mae"),
                "r2": metrics.get("r2"),
            },
        })

    return sorted(summaries, key=lambda s: int(s["version"]), reverse=True)
