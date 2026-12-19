"""T5–T6: tracking events and delivery metrics."""
from __future__ import annotations

import json
import pathlib

import pandas as pd

from .parsing import parse_datetime

EVENT_COLUMNS = ["event_id", "shipment_id", "type", "ts"]
METRICS_COLUMNS = ["shipment_id", "delivered_at", "transit_hours", "on_time"]


def read_events(folder) -> tuple[pd.DataFrame, dict]:
    """T5. Read every *.jsonl file in folder -> (events DataFrame, stats dict)."""
    folder_path = pathlib.Path(folder)
    files = sorted(folder_path.glob("*.jsonl"), key=lambda p: p.name)

    seen_ids: set[str] = set()
    rows: list[dict] = []
    lines_count = 0
    bad_lines = 0
    duplicates = 0

    for path in files:
        with path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                lines_count += 1

                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    bad_lines += 1
                    continue

                if not isinstance(obj, dict):
                    bad_lines += 1
                    continue

                required = ("event_id", "shipment_id", "type", "ts")
                if any(k not in obj or obj[k] is None for k in required):
                    bad_lines += 1
                    continue

                event_id = obj["event_id"]
                shipment_id = obj["shipment_id"]
                ev_type = obj["type"]
                ts_raw = obj["ts"]

                if any(
                    isinstance(v, (bool, list, dict))
                    for v in (event_id, shipment_id, ev_type, ts_raw)
                ):
                    bad_lines += 1
                    continue

                eid = str(event_id).strip()
                sid = str(shipment_id).strip()
                etype = str(ev_type).strip()

                if not eid or not sid or not etype:
                    bad_lines += 1
                    continue

                try:
                    ts = parse_datetime(ts_raw)
                except ValueError:
                    bad_lines += 1
                    continue

                if ts is None:
                    bad_lines += 1
                    continue

                if eid in seen_ids:
                    duplicates += 1
                    continue
                seen_ids.add(eid)

                rows.append(
                    {
                        "event_id": eid,
                        "shipment_id": sid,
                        "type": etype,
                        "ts": ts,
                    }
                )

    events_df = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    if not events_df.empty:
        events_df = events_df.sort_values(
            ["ts", "event_id"], kind="mergesort"
        ).reset_index(drop=True)

    stats = {
        "files": len(files),
        "lines": lines_count,
        "bad_lines": bad_lines,
        "duplicates": duplicates,
        "events": len(events_df),
    }
    return events_df, stats


def delivery_metrics(clean: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """T6. One row per clean shipment: shipment_id, delivered_at, transit_hours, on_time."""
    if clean.empty:
        return pd.DataFrame(columns=METRICS_COLUMNS)

    delivered_by_sid: dict[str, list] = {}
    if not events.empty:
        deliv = events[events["type"] == "delivered"]
        for rec in deliv.to_dict(orient="records"):
            delivered_by_sid.setdefault(rec["shipment_id"], []).append(rec["ts"])
        for ts_list in delivered_by_sid.values():
            ts_list.sort()

    out_rows: list[dict] = []
    clean_sorted = clean.sort_values("shipment_id", kind="mergesort")

    for rec in clean_sorted.to_dict(orient="records"):
        sid = rec["shipment_id"]
        status = rec["status"]
        created_at = pd.Timestamp(rec["created_at"]).to_pydatetime().replace(tzinfo=None)
        promised = rec.get("promised_date")
        promised_date = (
            None
            if promised is None or pd.isna(promised)
            else (
                promised.date()
                if hasattr(promised, "date") and not isinstance(promised, type(None))
                else promised
            )
        )

        delivered_at = None
        if status != "cancelled":
            for ts in delivered_by_sid.get(sid, ()):
                ts_naive = pd.Timestamp(ts).to_pydatetime().replace(tzinfo=None)
                if ts_naive >= created_at:
                    delivered_at = ts_naive
                    break

        if delivered_at is not None:
            transit_hours = round(
                (delivered_at - created_at).total_seconds() / 3600.0, 2
            )
            if promised_date is not None:
                on_time = bool(delivered_at.date() <= promised_date)
            else:
                on_time = None
        else:
            transit_hours = None
            on_time = None

        out_rows.append(
            {
                "shipment_id": sid,
                "delivered_at": delivered_at,
                "transit_hours": transit_hours,
                "on_time": on_time,
            }
        )

    return pd.DataFrame(out_rows, columns=METRICS_COLUMNS)
