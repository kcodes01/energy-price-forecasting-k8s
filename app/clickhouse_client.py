"""Thin wrapper around the ClickHouse client — reads the source marts only.

Reuses the same warehouse/marts populated by the energy-timeseries-platform
repo — this service never re-ingests raw data, only reads clean marts, and
never writes anything back to ClickHouse. Operational data this repo owns
(the prediction log) lives in Postgres instead — see postgres_client.py —
since ClickHouse (columnar/OLAP) isn't a natural fit for the frequent
small inserts/updates that log needs.

Schema notes (confirmed against the live warehouse):
- Feature/target mart: energy_marts_marts.mart_flexibility_signals
    timestamp, date, hour_of_day, price_eur_mwh, residual_load_mwh,
    renewable_pct, total_renewable_mwh, consumption_signal
"""

import os
from functools import lru_cache

import clickhouse_connect

MARTS_DATABASE = os.environ.get("CLICKHOUSE_MARTS_DATABASE", "energy_marts_marts")
FLEXIBILITY_MART = f"{MARTS_DATABASE}.mart_flexibility_signals"


def get_client():
    """Create a ClickHouse client from environment variables."""
    return clickhouse_connect.get_client(
        host=os.environ.get("CLICKHOUSE_HOST", "localhost"),
        port=int(os.environ.get("CLICKHOUSE_PORT", "8123")),
        username=os.environ.get("CLICKHOUSE_USER", "default"),
        password=os.environ.get("CLICKHOUSE_PASSWORD", ""),
    )


def get_latest_features() -> dict:
    """Fetch the most recent *complete* row of feature columns from the mart,
    including the same-hour-yesterday price lag used by the trained model.

    The single latest timestamp in the mart can have NULL feature values
    (the newest hour's data hasn't fully landed in the pipeline yet), so
    this filters to the latest row where the core features are actually
    populated, rather than just the latest timestamp overall.

    Used to auto-fill any features the caller didn't pass to /predict/price,
    and to drive the drift check on the home page.
    """
    client = get_client()
    query = f"""
        WITH deduped AS (
            SELECT
                timestamp, residual_load_mwh, renewable_pct,
                total_renewable_mwh, hour_of_day, price_eur_mwh
            FROM {FLEXIBILITY_MART}
            ORDER BY timestamp
            LIMIT 1 BY timestamp
        ),
        with_lag AS (
            SELECT
                timestamp, residual_load_mwh, renewable_pct,
                total_renewable_mwh, hour_of_day,
                lagInFrame(price_eur_mwh, 24) OVER (ORDER BY timestamp) AS price_lag_24h
            FROM deduped
        )
        SELECT residual_load_mwh, renewable_pct, total_renewable_mwh, hour_of_day, price_lag_24h, timestamp
        FROM with_lag
        WHERE residual_load_mwh IS NOT NULL
          AND renewable_pct IS NOT NULL
          AND total_renewable_mwh IS NOT NULL
        ORDER BY timestamp DESC
        LIMIT 1
    """
    result = client.query(query)
    if not result.result_rows:
        return {}
    row = result.result_rows[0]
    columns = result.column_names
    return dict(zip(columns, row))


def get_historical_features(days: int = 7) -> list[dict]:
    """Fetch complete historical rows (features + real actual price) for the
    last N days — used to backfill real past predictions into Postgres in
    one batch, rather than waiting for score_forecast to accumulate one row
    a day in real time.

    price_lag_24h is computed over the *full* deduped series first (so it's
    a true 24h offset, not truncated at the window edge), then filtered down
    to the last N days.
    """
    client = get_client()
    query = f"""
        WITH deduped AS (
            SELECT
                timestamp, residual_load_mwh, renewable_pct,
                total_renewable_mwh, hour_of_day, price_eur_mwh
            FROM {FLEXIBILITY_MART}
            ORDER BY timestamp
            LIMIT 1 BY timestamp
        ),
        with_lag AS (
            SELECT
                timestamp, residual_load_mwh, renewable_pct,
                total_renewable_mwh, hour_of_day, price_eur_mwh,
                lagInFrame(price_eur_mwh, 24) OVER (ORDER BY timestamp) AS price_lag_24h
            FROM deduped
        )
        SELECT
            timestamp, residual_load_mwh, renewable_pct, total_renewable_mwh,
            hour_of_day, price_lag_24h, price_eur_mwh
        FROM with_lag
        WHERE residual_load_mwh IS NOT NULL
          AND renewable_pct IS NOT NULL
          AND total_renewable_mwh IS NOT NULL
          AND price_lag_24h IS NOT NULL
          AND price_eur_mwh IS NOT NULL
          AND timestamp >= now() - INTERVAL {int(days)} DAY
        ORDER BY timestamp ASC
    """
    result = client.query(query)
    columns = result.column_names
    return [dict(zip(columns, row)) for row in result.result_rows]


def get_actual_price_for(timestamp) -> float | None:
    """Look up the real market price for a specific timestamp.

    Used by scripts/score_and_log.py to backfill actual_price in Postgres
    once the real price has landed in this ClickHouse mart.
    """
    client = get_client()
    query = f"""
        SELECT price_eur_mwh
        FROM {FLEXIBILITY_MART}
        WHERE timestamp = {{ts:DateTime}}
        LIMIT 1
    """
    result = client.query(query, parameters={"ts": timestamp})
    if not result.result_rows:
        return None
    return result.result_rows[0][0]


@lru_cache(maxsize=1)
def get_warehouse_snapshot() -> dict:
    """Row count, date range — for the data snapshot card.

    Uses LIMIT 1 BY timestamp to report the true deduped row count, since
    mart_flexibility_signals currently has duplicate rows per timestamp
    (pipeline issue tracked separately in energy-timeseries-platform).

    Cached in-process; the home page doesn't need this recomputed on every
    request. Restart the service (or add a TTL) to refresh it.
    """
    client = get_client()
    query = f"""
        SELECT
            count() AS row_count,
            min(timestamp) AS earliest,
            max(timestamp) AS latest
        FROM (
            SELECT timestamp
            FROM {FLEXIBILITY_MART}
            ORDER BY timestamp
            LIMIT 1 BY timestamp
        )
    """
    result = client.query(query)
    row = result.result_rows[0]
    columns = result.column_names
    return dict(zip(columns, row))
