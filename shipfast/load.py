"""T9: idempotent load into PostgreSQL."""
from __future__ import annotations

import datetime as dt

import pandas as pd

DDL = """
CREATE SCHEMA IF NOT EXISTS shipfast;
CREATE TABLE IF NOT EXISTS shipfast.shipments (
    shipment_id    text PRIMARY KEY,
    customer_phone text,
    carrier_code   text NOT NULL,
    origin_city    text NOT NULL,
    dest_city      text NOT NULL,
    created_at     timestamp NOT NULL,
    promised_date  date,
    weight_kg      numeric(10,3) NOT NULL,
    cost           numeric(14,2) NOT NULL,
    currency       char(3) NOT NULL,
    status         text NOT NULL,
    updated_at     timestamp NOT NULL
);
"""

UPSERT_SQL = """
INSERT INTO shipfast.shipments (
    shipment_id, customer_phone, carrier_code, origin_city, dest_city,
    created_at, promised_date, weight_kg, cost, currency, status, updated_at
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (shipment_id) DO UPDATE SET
    customer_phone = EXCLUDED.customer_phone,
    carrier_code   = EXCLUDED.carrier_code,
    origin_city    = EXCLUDED.origin_city,
    dest_city      = EXCLUDED.dest_city,
    created_at     = EXCLUDED.created_at,
    promised_date  = EXCLUDED.promised_date,
    weight_kg      = EXCLUDED.weight_kg,
    cost           = EXCLUDED.cost,
    currency       = EXCLUDED.currency,
    status         = EXCLUDED.status,
    updated_at     = EXCLUDED.updated_at
WHERE EXCLUDED.updated_at > shipfast.shipments.updated_at;
"""


def _none_if_na(value):
    """pandas missing values (None, NaN, NaT, pd.NA) -> None."""
    if value is None:
        return None
    try:
        return None if pd.isna(value) else value
    except (TypeError, ValueError):
        return value


def _to_datetime(value) -> dt.datetime:
    """pandas Timestamp / datetime -> naive python datetime."""
    return pd.Timestamp(value).to_pydatetime().replace(tzinfo=None)


def _to_date(value):
    value = _none_if_na(value)
    if value is None:
        return None
    if isinstance(value, dt.datetime):  # includes pd.Timestamp
        return value.date()
    return value


def _to_params(clean: pd.DataFrame) -> list[tuple]:
    params = []
    for rec in clean.to_dict(orient="records"):
        params.append(
            (
                rec["shipment_id"],
                _none_if_na(rec.get("customer_phone")),
                rec["carrier_code"],
                rec["origin_city"],
                rec["dest_city"],
                _to_datetime(rec["created_at"]),
                _to_date(rec.get("promised_date")),
                rec["weight_kg"],
                rec["cost"],
                rec["currency"],
                rec["status"],
                _to_datetime(rec["updated_at"]),
            )
        )
    return params


def load_shipments(clean, dsn: str) -> None:
    """T9. Create the table if needed and upsert `clean` (re-running must not duplicate; older data never wins)."""
    import psycopg  # imported here so the rest of the package works without it

    params = _to_params(clean) if clean is not None and not clean.empty else []

    # `with connect()` commits on success and rolls back on error.
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(DDL)
            if params:
                cur.executemany(UPSERT_SQL, params)