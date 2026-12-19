"""T10: the pipeline.

    python -m shipfast.main --data data --out out --api-url http://localhost:8000 --api-key dev-key [--dsn ...]
"""
from __future__ import annotations

import argparse
from decimal import Decimal
import json
import pathlib
import sys

import pandas as pd

from .api import ApiClient
from .cleaning import CLEAN_COLUMNS, clean_shipments, load_reference, read_shipments
from .events import METRICS_COLUMNS, delivery_metrics, read_events
from .load import load_shipments
from .report import REPORT_COLUMNS, carrier_report


def _fmt_dt(val) -> str:
    if val is None or pd.isna(val):
        return ""
    ts = pd.Timestamp(val).to_pydatetime().replace(tzinfo=None)
    return ts.strftime("%Y-%m-%d %H:%M:%S")


def _fmt_date(val) -> str:
    if val is None or pd.isna(val):
        return ""
    if hasattr(val, "date") and not isinstance(val, type(None)) and not hasattr(val, "year"):
        return ""
    d = val.date() if hasattr(val, "hour") else val
    return d.strftime("%Y-%m-%d")


def _write_clean_csv(clean: pd.DataFrame, path: pathlib.Path) -> None:
    rows = []
    for rec in clean.to_dict(orient="records"):
        cost = rec["cost"]
        cost_dec = cost if isinstance(cost, Decimal) else Decimal(str(cost))
        rows.append(
            {
                "shipment_id": rec["shipment_id"],
                "customer_phone": "" if rec["customer_phone"] is None else rec["customer_phone"],
                "carrier_code": rec["carrier_code"],
                "origin_city": rec["origin_city"],
                "dest_city": rec["dest_city"],
                "created_at": _fmt_dt(rec["created_at"]),
                "promised_date": _fmt_date(rec["promised_date"]),
                "weight_kg": f"{float(rec['weight_kg']):.3f}",
                "cost": f"{cost_dec:.2f}",
                "currency": rec["currency"],
                "status": rec["status"],
                "updated_at": _fmt_dt(rec["updated_at"]),
            }
        )
    pd.DataFrame(rows, columns=CLEAN_COLUMNS).to_csv(path, index=False)


def _write_metrics_csv(metrics: pd.DataFrame, path: pathlib.Path) -> None:
    rows = []
    for rec in metrics.to_dict(orient="records"):
        th = rec["transit_hours"]
        ot = rec["on_time"]
        rows.append(
            {
                "shipment_id": rec["shipment_id"],
                "delivered_at": _fmt_dt(rec["delivered_at"]),
                "transit_hours": "" if th is None or pd.isna(th) else f"{float(th):.2f}",
                "on_time": "" if ot is None or pd.isna(ot) else ("true" if bool(ot) else "false"),
            }
        )
    pd.DataFrame(rows, columns=METRICS_COLUMNS).to_csv(path, index=False)


def _write_report_csv(report: pd.DataFrame, path: pathlib.Path) -> None:
    rows = []
    for rec in report.to_dict(orient="records"):
        otr = rec["on_time_rate"]
        ath = rec["avg_transit_hours"]
        rev = rec["revenue_usd"]
        rows.append(
            {
                "carrier_code": rec["carrier_code"],
                "carrier_name": rec["carrier_name"],
                "shipments": int(rec["shipments"]),
                "delivered": int(rec["delivered"]),
                "on_time_rate": "" if otr is None or pd.isna(otr) else f"{float(otr):.4f}",
                "avg_transit_hours": "" if ath is None or pd.isna(ath) else f"{float(ath):.2f}",
                "revenue_usd": f"{float(rev):.2f}",
            }
        )
    pd.DataFrame(rows, columns=REPORT_COLUMNS).to_csv(path, index=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--api-url", required=True)
    ap.add_argument("--api-key", required=True)
    ap.add_argument("--dsn", help="optional: also load the clean shipments into PostgreSQL")
    a = ap.parse_args(argv)

    data_dir = pathlib.Path(a.data)
    out_dir = pathlib.Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    carriers, cities = load_reference(data_dir)
    raw = read_shipments(data_dir / "shipments.csv")
    clean, rejects = clean_shipments(raw, carriers, cities)

    events, event_stats = read_events(data_dir / "events")
    metrics = delivery_metrics(clean, events)

    client = ApiClient(a.api_url, a.api_key)
    report = carrier_report(clean, metrics, carriers, client.get_rate)
    customers = client.get_all_customers()

    if a.dsn:
        load_shipments(clean, a.dsn)

    _write_clean_csv(clean, out_dir / "clean_shipments.csv")
    rejects.to_csv(out_dir / "rejects.csv", index=False)
    _write_metrics_csv(metrics, out_dir / "delivery_metrics.csv")
    _write_report_csv(report, out_dir / "carrier_report.csv")

    rejects_by_reason = (
        rejects["reason"].value_counts().to_dict() if not rejects.empty else {}
    )
    summary = {
        "rows_read": int(len(raw)),
        "clean": int(len(clean)),
        "rejected": int(len(rejects)),
        "rejects_by_reason": rejects_by_reason,
        "events": event_stats,
        "customers": int(len(customers)),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())