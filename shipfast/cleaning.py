"""T4: shipment cleaning."""
from __future__ import annotations

from decimal import Decimal
import json
import pathlib

import pandas as pd

from .parsing import (
    normalize_phone,
    parse_amount,
    parse_date,
    parse_datetime,
    parse_weight,
)

CLEAN_COLUMNS = [
    "shipment_id",
    "customer_phone",
    "carrier_code",
    "origin_city",
    "dest_city",
    "created_at",
    "promised_date",
    "weight_kg",
    "cost",
    "currency",
    "status",
    "updated_at",
]

VALID_STATUSES = {"created", "in_transit", "delivered", "cancelled", "lost"}


def load_reference(data_dir) -> tuple[list[dict], dict]:
    """Given: returns (carriers, cities) from carriers.json and cities.json."""
    d = pathlib.Path(data_dir)
    carriers = json.loads((d / "carriers.json").read_text(encoding="utf-8"))["carriers"]
    cities = json.loads((d / "cities.json").read_text(encoding="utf-8"))
    return carriers, cities


def read_shipments(path) -> pd.DataFrame:
    """Given: every column as a string, empty cells as "" (not NaN)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def _normalize_status(raw_status: str) -> str:
    s = raw_status.strip().lower().replace("-", "_").replace(" ", "_")
    while "__" in s:
        s = s.replace("__", "_")
    if s == "canceled":
        s = "cancelled"
    return s


def _build_city_lookup(cities: dict) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for canonical, aliases in cities.items():
        lookup[canonical.strip().casefold()] = canonical
        for alias in aliases or []:
            lookup[str(alias).strip().casefold()] = canonical
    return lookup


def clean_shipments(
    raw: pd.DataFrame, carriers: list[dict], cities: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """T4. Returns (clean, rejects). See TASKS.md for the exact rules, columns and order."""
    valid_carriers = {
        str(c["code"]).strip().upper() for c in carriers if c.get("code") is not None
    }
    city_lookup = _build_city_lookup(cities)

    rejects_rows: list[dict] = []
    latest_by_id: dict[str, tuple[int, pd.Series, pd.Timestamp]] = {}

    records = raw.to_dict(orient="records")
    for idx, row in enumerate(records):
        row_num = idx + 1
        sid = str(row.get("shipment_id", "")).strip()
        if not sid:
            rejects_rows.append(
                {"row": row_num, "shipment_id": "", "reason": "MISSING_ID"}
            )
            continue

        updated_raw = str(row.get("updated_at", "")).strip()
        updated_ts = pd.to_datetime(updated_raw, format="%Y-%m-%d %H:%M:%S")

        prev = latest_by_id.get(sid)
        if prev is None or updated_ts >= prev[2]:
            latest_by_id[sid] = (row_num, row, updated_ts)

    clean_rows: list[dict] = []

    for sid, (row_num, row, updated_ts) in latest_by_id.items():
        try:
            created_at = parse_datetime(row.get("created_at", ""))
            if created_at is None:
                raise ValueError("Missing created_at")
            promised_date = parse_date(row.get("promised_date", ""))
        except ValueError:
            rejects_rows.append(
                {"row": row_num, "shipment_id": sid, "reason": "BAD_DATE"}
            )
            continue

        try:
            weight_kg = parse_weight(row.get("weight_kg", ""))
            if weight_kg is None or weight_kg <= 0:
                raise ValueError("Invalid weight")
        except ValueError:
            rejects_rows.append(
                {"row": row_num, "shipment_id": sid, "reason": "BAD_WEIGHT"}
            )
            continue

        try:
            cost = parse_amount(row.get("cost", ""))
            if cost is None or cost <= Decimal("0.00"):
                raise ValueError("Invalid cost")
        except ValueError:
            rejects_rows.append(
                {"row": row_num, "shipment_id": sid, "reason": "BAD_COST"}
            )
            continue

        carrier_code = str(row.get("carrier_code", "")).strip().upper()
        if carrier_code not in valid_carriers:
            rejects_rows.append(
                {"row": row_num, "shipment_id": sid, "reason": "UNKNOWN_CARRIER"}
            )
            continue

        origin_key = str(row.get("origin_city", "")).strip().casefold()
        dest_key = str(row.get("dest_city", "")).strip().casefold()
        origin_city = city_lookup.get(origin_key)
        dest_city = city_lookup.get(dest_key)
        if origin_city is None or dest_city is None:
            rejects_rows.append(
                {"row": row_num, "shipment_id": sid, "reason": "UNKNOWN_CITY"}
            )
            continue

        status = _normalize_status(str(row.get("status", "")))
        if status not in VALID_STATUSES:
            rejects_rows.append(
                {"row": row_num, "shipment_id": sid, "reason": "BAD_STATUS"}
            )
            continue

        clean_rows.append(
            {
                "shipment_id": sid,
                "customer_phone": normalize_phone(row.get("customer_phone", "")),
                "carrier_code": carrier_code,
                "origin_city": origin_city,
                "dest_city": dest_city,
                "created_at": created_at,
                "promised_date": promised_date,
                "weight_kg": weight_kg,
                "cost": cost,
                "currency": str(row.get("currency", "")).strip().upper(),
                "status": status,
                "updated_at": updated_ts.to_pydatetime().replace(tzinfo=None),
            }
        )

    clean_df = pd.DataFrame(clean_rows, columns=CLEAN_COLUMNS)
    if not clean_df.empty:
        clean_df = clean_df.sort_values("shipment_id", kind="mergesort").reset_index(
            drop=True
        )

    rejects_df = pd.DataFrame(
        rejects_rows, columns=["row", "shipment_id", "reason"]
    )
    if not rejects_df.empty:
        rejects_df["row"] = rejects_df["row"].astype(int)
        rejects_df = rejects_df.sort_values("row", kind="mergesort").reset_index(
            drop=True
        )

    return clean_df, rejects_df
