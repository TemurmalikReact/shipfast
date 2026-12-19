"""T8: carrier report."""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import pandas as pd

REPORT_COLUMNS = [
    "carrier_code",
    "carrier_name",
    "shipments",
    "delivered",
    "on_time_rate",
    "avg_transit_hours",
    "revenue_usd",
]


def carrier_report(
    clean: pd.DataFrame, metrics: pd.DataFrame, carriers: list[dict], get_rate
) -> pd.DataFrame:
    """T8. One row per carrier in carriers.json, sorted by carrier_code. get_rate(date, currency) -> float."""
    metrics_map: dict[str, dict] = {}
    if not metrics.empty:
        for rec in metrics.to_dict(orient="records"):
            metrics_map[rec["shipment_id"]] = rec

    active_shipments: list[dict] = []
    if not clean.empty:
        for rec in clean.to_dict(orient="records"):
            if rec["status"] == "cancelled":
                continue
            m = metrics_map.get(rec["shipment_id"], {})
            merged = dict(rec)
            merged["delivered_at"] = m.get("delivered_at")
            merged["transit_hours"] = m.get("transit_hours")
            merged["on_time"] = m.get("on_time")
            active_shipments.append(merged)

    by_carrier: dict[str, list[dict]] = {}
    for rec in active_shipments:
        by_carrier.setdefault(rec["carrier_code"], []).append(rec)

    rows: list[dict] = []
    sorted_carriers = sorted(
        carriers, key=lambda c: str(c["code"]).strip().upper()
    )

    for c in sorted_carriers:
        code = str(c["code"]).strip().upper()
        name = c["name"]
        recs = by_carrier.get(code, [])

        shipments_cnt = len(recs)
        delivered_cnt = sum(
            1
            for r in recs
            if r.get("delivered_at") is not None and not pd.isna(r.get("delivered_at"))
        )

        on_time_vals = [
            r["on_time"]
            for r in recs
            if r.get("on_time") is not None and not pd.isna(r.get("on_time"))
        ]
        if on_time_vals:
            on_time_rate = round(
                sum(1 for v in on_time_vals if bool(v)) / len(on_time_vals), 4
            )
        else:
            on_time_rate = None

        transit_vals = [
            float(r["transit_hours"])
            for r in recs
            if r.get("transit_hours") is not None and not pd.isna(r.get("transit_hours"))
        ]
        if transit_vals:
            avg_transit_hours = round(sum(transit_vals) / len(transit_vals), 2)
        else:
            avg_transit_hours = None

        revenue_dec = Decimal("0")
        for r in recs:
            created_ts = pd.Timestamp(r["created_at"]).to_pydatetime().replace(tzinfo=None)
            rate = Decimal(str(get_rate(created_ts.date(), r["currency"])))
            cost_val = r["cost"]
            cost_dec = cost_val if isinstance(cost_val, Decimal) else Decimal(str(cost_val))
            revenue_dec += cost_dec / rate

        revenue_usd = float(revenue_dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

        rows.append(
            {
                "carrier_code": code,
                "carrier_name": name,
                "shipments": shipments_cnt,
                "delivered": delivered_cnt,
                "on_time_rate": on_time_rate,
                "avg_transit_hours": avg_transit_hours,
                "revenue_usd": revenue_usd,
            }
        )

    return pd.DataFrame(rows, columns=REPORT_COLUMNS)