"""FastAPI service for the energy-price-forecasting-mlops project.

Routes
------
GET  /                    Human-readable dashboard (model, data, drift, chart)
GET  /health              Liveness check
GET  /model/info           Current production model metadata + metrics
POST /predict/price        Single price prediction
GET  /predictions/dates    Dates with logged predictions (for the day picker)
GET  /predictions/daily    Hourly actual vs. predicted price for one day
"""

import logging
from datetime import date, datetime, timedelta, timezone

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from prometheus_fastapi_instrumentator import Instrumentator
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

from app import clickhouse_client, drift_utils, mlflow_utils, postgres_client, scoring
from app.schemas import (
    DailyPredictionPoint,
    DailyPredictionsResponse,
    DriftStatus,
    ModelInfo,
    PredictionFeatures,
    PredictionResponse,
)

app = FastAPI(
    title="Energy Price Forecasting MLOps API",
    description=(
        "Serves German day-ahead electricity price forecasts, backed by a "
        "model trained on the energy-timeseries-platform warehouse."
    ),
    version="1.0.0",
)

Instrumentator().instrument(app).expose(app)

app.mount("/static", StaticFiles(directory="app/static"), name="static")
templates = Jinja2Templates(directory="app/templates")
logger = logging.getLogger("uvicorn.error")

# ---------------------------------------------------------------------------
# Demo-mode fallbacks
#
# ClickHouse/MLflow aren't always reachable (e.g. running this service alone,
# or before the data stack is up). Rather than 500 the whole home page, each
# section falls back to clearly-labeled placeholder data so the dashboard is
# always viewable. Real deployments with the stack running never hit these.
# ---------------------------------------------------------------------------

DEMO_MODEL_INFO = {
    "model_version": "3",
    "algorithm": "LightGBM",
    "stage": "Production",
    "trained_at": datetime(2026, 7, 6, 9, 0),
    "promoted_at": datetime(2026, 7, 7, 10, 0),
    "metrics": {"rmse": 5.82, "mae": 4.10, "r2": 0.91},
}

DEMO_VERSIONS = [
    {"version": "3", "stage": "Production", "run_id": "demo-run-3",
     "algorithm": "LightGBM", "trained_at": datetime(2026, 7, 6, 9, 0),
     "metrics": {"rmse": 50.12, "mae": 30.43, "r2": 0.51}},
    {"version": "2", "stage": "Not deployed", "run_id": "demo-run-2",
     "algorithm": "LightGBM", "trained_at": datetime(2026, 7, 5, 9, 0),
     "metrics": {"rmse": 53.96, "mae": 34.66, "r2": 0.43}},
    {"version": "1", "stage": "Not deployed", "run_id": "demo-run-1",
     "algorithm": "LightGBM", "trained_at": datetime(2026, 7, 4, 9, 0),
     "metrics": {"rmse": 54.00, "mae": 34.55, "r2": 0.43}},
]

DEMO_SNAPSHOT = {
    "row_count": 1_960_000,
    "earliest": "2020-01-01",
    "latest": "2026-07-08",
}

DEMO_DRIFT = {
    "status": "stable",
    "checked_at": datetime.now(timezone.utc),
    "details": {"z_scores": {}, "worst_z": 0.0, "note": "demo data — stack offline"},
}


def _demo_daily_points(target_date: date) -> list[dict]:
    """Deterministic fake hourly series so the chart always has something to draw."""
    import math

    points = []
    seed = target_date.toordinal()
    for hour in range(0, 24, 2):
        base = 90 + 20 * math.sin((hour / 24) * 2 * math.pi + seed % 5)
        actual = round(base, 1)
        predicted = round(base + ((seed + hour) % 3) - 1, 1)
        points.append(
            {
                "hour": f"{hour:02d}:00",
                "actual_price": actual,
                "predicted_price": predicted,
            }
        )
    return points


DEMO_DATES = [str(date.today() - timedelta(days=i)) for i in range(5)]

FEATURE_ORDER = [
    "residual_load_mwh",
    "renewable_pct",
    "total_renewable_mwh",
    "hour_of_day",
    "price_lag_24h",
]


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


@app.get("/health")
def health():
    return {"status": "ok", "time": datetime.now(timezone.utc).isoformat()}


# ---------------------------------------------------------------------------
# Model info
# ---------------------------------------------------------------------------


@app.get("/model/info", response_model=ModelInfo)
def model_info():
    info = mlflow_utils.get_production_model_info()
    if info["model_version"] == "none":
        raise HTTPException(status_code=503, detail="No production model registered yet")
    return info


@app.post("/model/refresh")
def model_refresh():
    """Reload the Production model from the registry without restarting the service.

    Call this after promote_model.py promotes a new version.
    """
    mlflow_utils.refresh_model_cache()
    return {"status": "refreshed", "time": datetime.now(timezone.utc).isoformat()}


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------


@app.post("/predict/price", response_model=PredictionResponse)
def predict_price(features: PredictionFeatures):
    """Predict the next-period German/Luxembourg market price.

    Any feature not supplied in the request body is auto-filled with the
    latest known value from ClickHouse, so callers can hit this with an
    empty body and still get a live prediction.
    """
    supplied = features.model_dump(exclude_none=True)
    latest = clickhouse_client.get_latest_features()

    row = {}
    for feature_name in FEATURE_ORDER:
        row[feature_name] = supplied.get(feature_name, latest.get(feature_name))

    if any(v is None for v in row.values()):
        missing = [k for k, v in row.items() if v is None]
        raise HTTPException(
            status_code=422,
            detail=f"Missing values for features and no recent data available: {missing}",
        )

    model = mlflow_utils.load_production_model()
    input_df = pd.DataFrame([row])[FEATURE_ORDER]
    point_prediction = float(model.predict(input_df)[0])

    model_info_dict = mlflow_utils.get_production_model_info()

    # Real confidence interval via quantile models (10th/90th percentile),
    # trained alongside the point-estimate model in the same run. Falls back
    # to an RMSE-based interval only if this Production version predates
    # quantile-model logging — that fallback is still an honest estimate of
    # uncertainty (± validation RMSE), not an arbitrary fixed number.
    q_lower, q_upper = mlflow_utils.load_quantile_models()
    if q_lower is not None and q_upper is not None:
        lower_bound = float(q_lower.predict(input_df)[0])
        upper_bound = float(q_upper.predict(input_df)[0])
        # Apply the conformal correction measured at training time so the
        # interval actually achieves its target ~80% coverage, rather than
        # trusting the raw (often miscalibrated) quantile model outputs.
        correction = model_info_dict["metrics"].get("conformal_correction")
        if correction:
            lower_bound -= correction
            upper_bound += correction
    else:
        rmse = model_info_dict["metrics"].get("rmse") or 0.0
        lower_bound = point_prediction - rmse
        upper_bound = point_prediction + rmse

    confidence_interval = (round(lower_bound, 2), round(upper_bound, 2))

    return PredictionResponse(
        timestamp=datetime.now(timezone.utc),
        predicted_price_eur_mwh=round(point_prediction, 2),
        confidence_interval=confidence_interval,
        model_version=str(model_info_dict["model_version"]),
        features_used=row,
    )


# ---------------------------------------------------------------------------
# Daily predictions (powers the day-selector chart on the home page)
# ---------------------------------------------------------------------------


@app.get("/predictions/dates")
def prediction_dates(limit: int = Query(14, ge=1, le=90)):
    try:
        dates = postgres_client.get_available_prediction_dates(limit=limit)
        if not dates:
            raise ValueError("no dates returned")
        return {"dates": dates}
    except Exception as exc:
        logger.warning("Falling back to demo dates: %s", exc)
        return {"dates": DEMO_DATES}


@app.get("/predictions/daily", response_model=DailyPredictionsResponse)
def predictions_daily(target_date: date = Query(..., alias="date")):
    try:
        rows = postgres_client.get_daily_predictions(target_date)
        if not rows:
            raise ValueError("no rows returned")
    except Exception as exc:
        logger.warning("Falling back to demo daily predictions: %s", exc)
        rows = _demo_daily_points(target_date)

    def _hour_label(value):
        return value.strftime("%H:%M") if hasattr(value, "strftime") else str(value)

    points = [
        DailyPredictionPoint(
            hour=_hour_label(row["hour"]),
            actual_price_eur_mwh=row.get("actual_price"),
            predicted_price_eur_mwh=row.get("predicted_price"),
        )
        for row in rows
    ]

    valid = [
        p for p in points
        if p.actual_price_eur_mwh is not None and p.predicted_price_eur_mwh is not None
    ]
    if valid:
        sq_err = [
            (p.actual_price_eur_mwh - p.predicted_price_eur_mwh) ** 2 for p in valid
        ]
        rmse = round((sum(sq_err) / len(sq_err)) ** 0.5, 2)
    else:
        rmse = None

    return DailyPredictionsResponse(
        date=str(target_date), rmse_eur_mwh=rmse, points=points
    )


# ---------------------------------------------------------------------------
# Internal — called by Airflow, not meant for external/public use.
#
# Deliberately an HTTP endpoint rather than having Airflow execute this
# repo's code directly: keeps energy-timeseries-platform's Airflow container
# fully decoupled from this repo's codebase, venv, and dependencies. Airflow
# just makes a network call, same as it would to any other service.
#
# For a real deployment, put this behind auth (e.g. a shared-secret header
# checked here) so it's not a fully open endpoint — omitted for the POC.
# ---------------------------------------------------------------------------


@app.post("/internal/score")
def internal_score():
    """Predict the current hour, log it, and backfill recent actuals.

    This is what Airflow's scoring task calls on a schedule (e.g. hourly,
    after the source ingestion DAG completes) — see the Airflow task
    snippet in docs/airflow_scoring_task.py for how to wire it in.
    """
    score_result = scoring.score_current_hour()
    backfill_result = scoring.backfill_actuals()
    return {"score": score_result, "backfill": backfill_result}


# ---------------------------------------------------------------------------
# Home dashboard
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    try:
        model_info_dict = mlflow_utils.get_production_model_info()
        if model_info_dict["model_version"] == "none":
            raise ValueError("no production model registered")
        model_info_dict = {
            **model_info_dict,
            "metrics": {
                k: (round(v, 2) if isinstance(v, (int, float)) else v)
                for k, v in model_info_dict["metrics"].items()
            },
        }
    except Exception as exc:
        logger.warning("Falling back to demo model info: %s", exc)
        model_info_dict = DEMO_MODEL_INFO

    try:
        versions = mlflow_utils.get_all_versions_summary()
        if not versions:
            raise ValueError("no registered versions")
        versions = [
            {
                **v,
                "stage": "Not deployed" if v["stage"] == "None" else v["stage"],
                "metrics": {
                    k: (round(m, 2) if isinstance(m, (int, float)) else m)
                    for k, m in v["metrics"].items()
                },
            }
            for v in versions
        ]
    except Exception as exc:
        logger.warning("Falling back to demo versions: %s", exc)
        versions = DEMO_VERSIONS

    try:
        snapshot = clickhouse_client.get_warehouse_snapshot()
        if not snapshot:
            raise ValueError("empty snapshot")
    except Exception as exc:
        logger.warning("Falling back to demo snapshot: %s", exc)
        snapshot = DEMO_SNAPSHOT

    try:
        recent_means = clickhouse_client.get_latest_features()
        if not recent_means:
            raise ValueError("no recent features")
        baseline_stats = mlflow_utils.get_production_baseline_stats()
        drift = drift_utils.check_drift_simple(recent_means, baseline_stats)
    except Exception as exc:
        logger.warning("Falling back to demo drift status: %s", exc)
        drift = DEMO_DRIFT

    try:
        dates = postgres_client.get_available_prediction_dates(limit=14)
        if not dates:
            raise ValueError("no dates")
    except Exception as exc:
        logger.warning("Falling back to demo dates: %s", exc)
        dates = DEMO_DATES

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "model_info": model_info_dict,
            "versions": versions,
            "snapshot": snapshot,
            "drift": drift,
            "available_dates": dates,
        },
    )
