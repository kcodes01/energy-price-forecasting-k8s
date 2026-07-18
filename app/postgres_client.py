"""Postgres client for this repo's own operational data (model_predictions).

Deliberately separate from clickhouse_client.py: ClickHouse holds the source
marts (owned by energy-timeseries-platform, read-only from here); Postgres
holds this repo's own prediction log (owned by this repo, read-write).

Connects to the existing `postgres` container already running in your stack
(NOT tradenet_postgres), using a dedicated `mlops_serving` database inside it
so this repo's tables never collide with whatever else uses that container
(e.g. Airflow's metadata DB, if that's what it's for).
"""

import os
from contextlib import contextmanager
from datetime import date, datetime

import psycopg2
import psycopg2.extras


def _get_connection():
    return psycopg2.connect(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=int(os.environ.get("POSTGRES_PORT", "5433")),
        user=os.environ.get("POSTGRES_USER", "postgres"),
        password=os.environ.get("POSTGRES_PASSWORD", "postgres"),
        dbname=os.environ.get("POSTGRES_DB", "mlops_serving"),
    )


@contextmanager
def get_cursor():
    """Context manager yielding a cursor; commits on success, rolls back on error."""
    conn = _get_connection()
    try:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        yield cur
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def insert_prediction(event_time: datetime, model_version: str, predicted_price: float):
    """Log a prediction for a given hour. Re-scoring the same hour updates
    it in place (via the UNIQUE constraint on event_time) rather than
    creating a duplicate row.
    """
    with get_cursor() as cur:
        cur.execute(
            """
            INSERT INTO model_predictions (event_time, model_version, predicted_price)
            VALUES (%s, %s, %s)
            ON CONFLICT (event_time)
            DO UPDATE SET
                model_version = EXCLUDED.model_version,
                predicted_price = EXCLUDED.predicted_price,
                inserted_at = now()
            """,
            (event_time, model_version, predicted_price),
        )


def insert_prediction_with_actual(
    event_time: datetime, model_version: str, predicted_price: float, actual_price: float
):
    """Log a historical prediction where the real price is already known
    (used for one-time backfill of past days — see scripts/backfill_historical.py).
    Unlike insert_prediction(), this sets actual_price immediately rather
    than leaving it NULL for a later backfill pass.
    """
    with get_cursor() as cur:
        cur.execute(
            """
            INSERT INTO model_predictions (event_time, model_version, predicted_price, actual_price)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (event_time)
            DO UPDATE SET
                model_version = EXCLUDED.model_version,
                predicted_price = EXCLUDED.predicted_price,
                actual_price = EXCLUDED.actual_price,
                inserted_at = now()
            """,
            (event_time, model_version, predicted_price, actual_price),
        )


def update_actual_price(event_time: datetime, actual_price: float):
    """Backfill the real price for an hour once it's known."""
    with get_cursor() as cur:
        cur.execute(
            "UPDATE model_predictions SET actual_price = %s WHERE event_time = %s",
            (actual_price, event_time),
        )


def get_rows_missing_actuals(lookback_hours: int = 48) -> list[dict]:
    """Rows from the last N hours that still need actual_price backfilled.

    Used by scripts/score_and_log.py, which fetches the real price for each
    of these from ClickHouse (mart_flexibility_signals) and writes it back
    here via update_actual_price().
    """
    with get_cursor() as cur:
        cur.execute(
            """
            SELECT event_time FROM model_predictions
            WHERE actual_price IS NULL
              AND event_time >= now() - (%s || ' hours')::interval
            ORDER BY event_time
            """,
            (lookback_hours,),
        )
        return [dict(r) for r in cur.fetchall()]


def get_daily_predictions(target_date: date) -> list[dict]:
    """Hourly actual vs. predicted price for a given day — powers the chart."""
    with get_cursor() as cur:
        cur.execute(
            """
            SELECT
                date_trunc('hour', event_time) AS hour,
                avg(actual_price) AS actual_price,
                avg(predicted_price) AS predicted_price
            FROM model_predictions
            WHERE event_time::date = %s
            GROUP BY hour
            ORDER BY hour ASC
            """,
            (target_date,),
        )
        return [dict(r) for r in cur.fetchall()]


def get_available_prediction_dates(limit: int = 14) -> list[str]:
    """Most recent dates with logged predictions — for the day-selector dropdown."""
    with get_cursor() as cur:
        cur.execute(
            """
            SELECT DISTINCT event_time::date AS d
            FROM model_predictions
            ORDER BY d DESC
            LIMIT %s
            """,
            (limit,),
        )
        return [str(r["d"]) for r in cur.fetchall()]
