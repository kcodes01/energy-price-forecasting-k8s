"""Core scoring logic: predict the current hour, log it, backfill actuals.

Lives in app/ (not scripts/) so it's importable both by the CLI entrypoint
(scripts/score_and_log.py, for manual runs) and by the FastAPI endpoint
(POST /internal/score, for Airflow to call over HTTP) without path hacks.

Predictions are written to Postgres; the real price used for backfilling
actual_price is read from the ClickHouse mart — see postgres_client.py and
clickhouse_client.py for why the two databases are split this way.
"""

import pandas as pd

from app.clickhouse_client import (
    get_actual_price_for,
    get_historical_features,
    get_latest_features,
)
from app.mlflow_utils import get_production_model_info, load_production_model
from app.postgres_client import (
    get_rows_missing_actuals,
    insert_prediction,
    insert_prediction_with_actual,
    update_actual_price,
)

FEATURE_ORDER = [
    "residual_load_mwh",
    "renewable_pct",
    "total_renewable_mwh",
    "hour_of_day",
    "price_lag_24h",
]


def score_current_hour() -> dict:
    """Predict the price for the latest available data and log it to Postgres.

    Tags the prediction with the *real timestamp of the data used*, not the
    wall-clock time this function happened to run at. This matters because
    the source mart only refreshes once a day (the upstream Airflow
    pipeline runs at 06:00 UTC) — calling this hourly doesn't mean fresh
    features arrive hourly. Using the data's own timestamp means repeated
    calls between daily refreshes harmlessly re-upsert the same row (via
    the existing ON CONFLICT in insert_prediction) instead of creating
    misleading duplicate rows that show the same stale prediction repeated
    across many different "hours" on the dashboard chart.

    Returns a small result dict rather than just printing, so the HTTP
    endpoint can report back what happened (not just "200 OK").
    """
    features = get_latest_features()
    row = {k: features.get(k) for k in FEATURE_ORDER}

    if any(v is None for v in row.values()):
        missing = [k for k, v in row.items() if v is None]
        return {"status": "skipped", "reason": f"missing features: {missing}"}

    model = load_production_model()
    input_df = pd.DataFrame([row])[FEATURE_ORDER]
    prediction = float(model.predict(input_df)[0])

    model_info = get_production_model_info()
    version = str(model_info["model_version"])

    # Use the real timestamp of the data, not datetime.now() — see docstring.
    data_timestamp = features["timestamp"]
    if hasattr(data_timestamp, "tzinfo") and data_timestamp.tzinfo is not None:
        data_timestamp = data_timestamp.replace(tzinfo=None)

    insert_prediction(data_timestamp, version, prediction)
    return {
        "status": "logged",
        "event_time": str(data_timestamp),
        "predicted_price_eur_mwh": round(prediction, 2),
        "model_version": version,
    }


def backfill_actuals(lookback_hours: int = 48) -> dict:
    """Fill in actual_price for past rows now that real prices are known.

    Reads candidate rows from Postgres, looks up each one's real price in
    the ClickHouse mart, writes it back to Postgres.
    """
    pending = get_rows_missing_actuals(lookback_hours=lookback_hours)
    if not pending:
        return {"status": "ok", "checked": 0, "updated": 0}

    updated = 0
    for row in pending:
        event_time = row["event_time"]
        actual = get_actual_price_for(event_time)
        if actual is not None:
            update_actual_price(event_time, actual)
            updated += 1

    return {"status": "ok", "checked": len(pending), "updated": updated}


def backfill_historical(days: int = 7) -> dict:
    """One-time batch backfill: run the real Production model against real
    past mart data, logging both prediction and (already-known) actual price
    for each hour in the last N days.

    This is what makes the dashboard's "Predicted vs actual price" chart
    show a meaningful curve immediately, instead of waiting for
    score_current_hour() to accumulate one real point per day. Every value
    here is genuinely computed by the real model against real historical
    data — not synthetic — it's just scored after the fact rather than at
    the time each hour occurred.
    """
    rows = get_historical_features(days=days)
    if not rows:
        return {"status": "ok", "rows_found": 0, "logged": 0}

    df = pd.DataFrame(rows)
    model = load_production_model()
    predictions = model.predict(df[FEATURE_ORDER])

    model_info = get_production_model_info()
    version = str(model_info["model_version"])

    logged = 0
    for i, row in df.iterrows():
        event_time = row["timestamp"].to_pydatetime().replace(tzinfo=None)
        insert_prediction_with_actual(
            event_time, version, float(predictions[i]), float(row["price_eur_mwh"])
        )
        logged += 1

    return {"status": "ok", "rows_found": len(rows), "logged": logged}
