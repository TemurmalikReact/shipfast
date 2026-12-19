"""Extra tests: parsing edge cases, cleaning, events, metrics, report, API, DB load.

Run:  python -m pytest -q
DB tests run only if SHIPFAST_TEST_DSN is set, e.g.
    SHIPFAST_TEST_DSN=postgresql://shipfast:shipfast@localhost:5433/shipfast pytest -q
"""
import datetime as dt
import json
import os
from decimal import Decimal

import pandas as pd
import pytest
import requests

from shipfast.api import ApiClient, ApiError
from shipfast.cleaning import clean_shipments
from shipfast.events import delivery_metrics, read_events
from shipfast.parsing import (
    normalize_phone, parse_amount, parse_date, parse_datetime, parse_weight,
)
from shipfast.report import carrier_report

D = dt.datetime


# ---------- T1-T3 parsing ----------
@pytest.mark.parametrize("raw,expected", [
    ("125 000", "125000.00"), ("1,250.50", "1250.50"), ("1.250,50", "1250.50"),
    ("$12.50", "12.50"), ("98 000 so'm", "98000.00"), ("12,5", "12.50"),
    ("125,000", "125000.00"), ("1.250.000", "1250000.00"), ("-5", "-5.00"),
    ("1\u00a0250,5", "1250.50"), ("1000 UZS", "1000.00"), (125, "125.00"),
    (Decimal("1.5"), "1.50"),
])
def test_amount_ok(raw, expected):
    assert parse_amount(raw) == Decimal(expected)


@pytest.mark.parametrize("raw", [None, "", "  ", "-", "N/A", "na", "NULL", "None"])
def test_amount_empty(raw):
    assert parse_amount(raw) is None


@pytest.mark.parametrize("raw", ["abc", "12.345,678", "1,25,000", "12,345.678", "12.5.5", Decimal("1.234")])
def test_amount_invalid(raw):
    with pytest.raises(ValueError):
        parse_amount(raw)


@pytest.mark.parametrize("raw,expected", [
    ("2026-11-03 14:22", D(2026, 11, 3, 14, 22)),
    ("2026-11-03T14:22:05", D(2026, 11, 3, 14, 22, 5)),
    ("03.11.2026 14:22:05", D(2026, 11, 3, 14, 22, 5)),
    ("11/03/2026 14:22", D(2026, 11, 3, 14, 22)),
    ("2026-11-03T09:22:05Z", D(2026, 11, 3, 14, 22, 5)),
    ("2026-11-03T14:22:05+03:00", D(2026, 11, 3, 16, 22, 5)),
    ("1793700000", D(2026, 11, 3, 15, 0)),
    ("  2026-11-03 14:22  ", D(2026, 11, 3, 14, 22)),
])
def test_datetime_ok(raw, expected):
    r = parse_datetime(raw)
    assert r == expected and r.tzinfo is None


@pytest.mark.parametrize("raw", ["2026-11-03", "31.11.2026 10:00", "13/13/2026 10:00", "garbage", "20261103"])
def test_datetime_invalid(raw):
    with pytest.raises(ValueError):
        parse_datetime(raw)


def test_datetime_and_date_empty():
    assert parse_datetime("") is None and parse_datetime(None) is None
    assert parse_date("") is None
    assert parse_date("03.11.2026") == dt.date(2026, 11, 3)
    with pytest.raises(ValueError):
        parse_date("31.02.2026")


@pytest.mark.parametrize("raw,expected", [
    ("1.5", 1.5), ("1,5", 1.5), ("2.25 kg", 2.25), ("1500g", 1.5), ("0.7KG", 0.7), ("250 G", 0.25),
])
def test_weight(raw, expected):
    assert parse_weight(raw) == expected


def test_weight_invalid_and_empty():
    assert parse_weight("") is None
    for bad in ("abc", "1.5 lb", "1 500"):
        with pytest.raises(ValueError):
            parse_weight(bad)


@pytest.mark.parametrize("raw,expected", [
    ("+998 90 123 45 67", "+998901234567"), ("90-123-45-67", "+998901234567"),
    ("8 90 123-45-67", "+998901234567"), ("n/a", None), ("12345", None),
    ("+7 900 123 45 67", None), (None, None),
])
def test_phone(raw, expected):
    assert normalize_phone(raw) == expected


# ---------- T4 cleaning ----------
CARRIERS = [{"code": "SWF", "name": "Swift", "active": True}, {"code": "ORZ", "name": "Orzu", "active": False}]
CITIES = {"Tashkent": ["toshkent", "ТАШКЕНТ"], "Bukhara": ["buxoro"]}
COLS = ["shipment_id", "customer_phone", "carrier_code", "origin_city", "dest_city", "created_at",
        "promised_date", "weight_kg", "cost", "currency", "status", "updated_at"]


def row(**kw):
    base = dict(shipment_id="SF-1", customer_phone="90-123-45-67", carrier_code=" swf ",
                origin_city="toshkent", dest_city="  Bukhara ", created_at="2026-11-03 10:00",
                promised_date="2026-11-05", weight_kg="1500g", cost="125 000", currency=" uzs ",
                status=" In-Transit ", updated_at="2026-11-03 12:00:00")
    base.update(kw)
    return base


def clean_of(*rows):
    return clean_shipments(pd.DataFrame(rows, columns=COLS), CARRIERS, CITIES)


def test_clean_normalises():
    clean, rej = clean_of(row())
    assert rej.empty and list(clean.columns) == COLS
    r = clean.iloc[0]
    assert (r.carrier_code, r.origin_city, r.dest_city, r.currency, r.status) == \
           ("SWF", "Tashkent", "Bukhara", "UZS", "in_transit")
    assert r.weight_kg == 1.5 and r.cost == Decimal("125000.00") and r.customer_phone == "+998901234567"
    assert pd.Timestamp(r.created_at) == pd.Timestamp("2026-11-03 10:00")


@pytest.mark.parametrize("override,reason", [
    (dict(shipment_id="  "), "MISSING_ID"),
    (dict(created_at=""), "BAD_DATE"),
    (dict(promised_date="soon"), "BAD_DATE"),
    (dict(weight_kg="0"), "BAD_WEIGHT"),
    (dict(weight_kg=""), "BAD_WEIGHT"),
    (dict(cost="-5"), "BAD_COST"),
    (dict(cost="n/a"), "BAD_COST"),
    (dict(carrier_code="XXX"), "UNKNOWN_CARRIER"),
    (dict(dest_city="Mars"), "UNKNOWN_CITY"),
    (dict(status="teleported"), "BAD_STATUS"),
])
def test_clean_reject_reasons(override, reason):
    clean, rej = clean_of(row(**override))
    assert clean.empty and rej.iloc[0].reason == reason and rej.iloc[0].row == 1


def test_clean_first_matching_reason_wins():
    _, rej = clean_of(row(created_at="", weight_kg="0", cost="0", carrier_code="XXX"))
    assert rej.iloc[0].reason == "BAD_DATE"


def test_clean_empty_promised_ok():
    clean, rej = clean_of(row(promised_date=""))
    assert rej.empty and clean.iloc[0].promised_date is None


def test_clean_latest_version_wins_and_ties_go_to_later_row():
    clean, rej = clean_of(
        row(cost="100", updated_at="2026-11-03 12:00:00"),
        row(cost="200", updated_at="2026-11-03 13:00:00"),
        row(cost="300", updated_at="2026-11-03 13:00:00"),   # tie -> later row wins
        row(cost="400", updated_at="2026-11-03 09:00:00"),   # older: dropped silently
    )
    assert len(clean) == 1 and clean.iloc[0].cost == Decimal("300.00") and rej.empty


def test_clean_invalid_latest_version_rejects_shipment():
    clean, rej = clean_of(row(updated_at="2026-11-03 10:00:00"),
                          row(weight_kg="abc", updated_at="2026-11-04 10:00:00"))
    assert clean.empty and rej.iloc[0].reason == "BAD_WEIGHT" and rej.iloc[0].row == 2


def test_clean_sorted_and_row_numbers():
    clean, rej = clean_of(row(shipment_id="SF-9"), row(shipment_id=""), row(shipment_id="SF-2"))
    assert list(clean.shipment_id) == ["SF-2", "SF-9"]
    assert list(rej.row) == [2] and rej.iloc[0].shipment_id == ""


# ---------- T5 events ----------
def write_events(tmp_path, files):
    for name, lines in files.items():
        (tmp_path / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignore me")
    return tmp_path


def ev(i, sid="SF-1", typ="delivered", ts="2026-11-03T10:00:00+05:00"):
    return json.dumps({"event_id": i, "shipment_id": sid, "type": typ, "ts": ts})


def test_read_events(tmp_path):
    write_events(tmp_path, {
        "2026-11-03.jsonl": [ev("E2", ts="2026-11-03T05:00:00Z"), "", '{"event_id": "E9", "shipm', "[1, 2]",
                             json.dumps({"event_id": "E3", "shipment_id": "S", "type": "x"}),
                             ev("E4", ts="not a date"), ev("E1", ts="2026-11-03T07:00:00+03:00")],
        "2026-11-04.jsonl": [ev("E2", ts="2026-11-09T00:00:00Z"), ev("E5", ts="2026-11-04T00:00:00Z")],
    })
    events, stats = read_events(tmp_path)
    assert stats == {"files": 2, "lines": 8, "bad_lines": 4, "duplicates": 1, "events": 3}
    assert list(events.columns) == ["event_id", "shipment_id", "type", "ts"]
    assert list(events.event_id) == ["E1", "E2", "E5"]          # sorted by ts, then event_id
    assert pd.Timestamp(events.iloc[0].ts) == pd.Timestamp("2026-11-03 09:00")   # 07:00+03:00 -> Tashkent
    assert pd.Timestamp(events.iloc[1].ts) == pd.Timestamp("2026-11-03 10:00")   # first E2 wins


# ---------- T6 delivery metrics ----------
def make_clean(rows):
    df = pd.DataFrame(rows)
    df["created_at"] = pd.to_datetime(df["created_at"])
    return df


def make_events(rows):
    df = pd.DataFrame(rows, columns=["event_id", "shipment_id", "type", "ts"])
    df["ts"] = pd.to_datetime(df["ts"])
    return df


def test_delivery_metrics():
    clean = make_clean([
        dict(shipment_id="A", status="in_transit", created_at="2026-11-03 10:00", promised_date=dt.date(2026, 11, 4)),
        dict(shipment_id="B", status="cancelled", created_at="2026-11-03 10:00", promised_date=dt.date(2026, 11, 4)),
        dict(shipment_id="C", status="delivered", created_at="2026-11-03 10:00", promised_date=None),
        dict(shipment_id="D", status="delivered", created_at="2026-11-03 10:00", promised_date=dt.date(2026, 11, 3)),
        dict(shipment_id="E", status="created", created_at="2026-11-03 10:00", promised_date=dt.date(2026, 11, 3)),
    ])
    events = make_events([
        ("1", "A", "delivered", "2026-11-05 09:30"),   # late
        ("2", "A", "delivered", "2026-11-03 09:00"),   # before creation: ignored (broken clock)
        ("3", "A", "delivered", "2026-11-04 11:30"),   # earliest valid -> on time (date <= promised)
        ("4", "B", "delivered", "2026-11-03 12:00"),   # cancelled: ignored
        ("5", "C", "delivered", "2026-11-03 22:00"),   # no promised date
        ("6", "D", "delivered", "2026-11-04 00:30"),   # one day late
        ("7", "E", "picked_up", "2026-11-03 11:00"),   # not a delivery
    ])
    m = delivery_metrics(clean, events).set_index("shipment_id")
    assert list(m.index) == ["A", "B", "C", "D", "E"]
    assert pd.Timestamp(m.loc["A", "delivered_at"]) == pd.Timestamp("2026-11-04 11:30")
    assert m.loc["A", "transit_hours"] == 25.5 and m.loc["A", "on_time"] is True
    assert pd.isna(m.loc["B", "delivered_at"]) and pd.isna(m.loc["B", "transit_hours"])
    assert m.loc["C", "transit_hours"] == 12.0 and m.loc["C", "on_time"] is None
    assert m.loc["D", "on_time"] is False
    assert pd.isna(m.loc["E", "delivered_at"]) and m.loc["E", "on_time"] is None


# ---------- T8 carrier report ----------
def test_carrier_report():
    clean = make_clean([
        dict(shipment_id="A", carrier_code="SWF", status="delivered", currency="UZS", cost=Decimal("12000.00"), created_at="2026-11-03 10:00"),
        dict(shipment_id="B", carrier_code="SWF", status="in_transit", currency="USD", cost=Decimal("10.00"), created_at="2026-11-03 10:00"),
        dict(shipment_id="C", carrier_code="SWF", status="cancelled", currency="USD", cost=Decimal("999.00"), created_at="2026-11-03 10:00"),
    ])
    metrics = pd.DataFrame([
        dict(shipment_id="A", delivered_at=D(2026, 11, 4), transit_hours=10.0, on_time=True),
        dict(shipment_id="B", delivered_at=None, transit_hours=None, on_time=None),
        dict(shipment_id="C", delivered_at=D(2026, 11, 4), transit_hours=99.0, on_time=False),
    ])
    rate = lambda day, cur: 1.0 if cur == "USD" else 12000.0
    rep = carrier_report(clean, metrics, CARRIERS, rate)
    assert list(rep.carrier_code) == ["ORZ", "SWF"]                    # every carrier, sorted
    orz, swf = rep.iloc[0], rep.iloc[1]
    assert orz.shipments == 0 and orz.revenue_usd == 0.0 and pd.isna(orz.on_time_rate) and pd.isna(orz.avg_transit_hours)
    assert (swf.shipments, swf.delivered) == (2, 1)                    # cancelled excluded
    assert swf.on_time_rate == 1.0 and swf.avg_transit_hours == 10.0 and swf.revenue_usd == 11.0


# ---------- T7 API client ----------
class FakeResp:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._body, self.headers, self.text = status, body, headers or {}, ""

    def json(self):
        return self._body


def client_with(monkeypatch, responses, **kw):
    """ApiClient whose HTTP layer replays `responses` (a response or an exception per request)."""
    sleeps, calls, it = [], [], iter(responses)

    def fake(self, url, **k):
        calls.append((url, k))
        r = next(it)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(requests.Session, "get", fake)
    return ApiClient("http://api", "key", sleep=sleeps.append, **kw), sleeps, calls


def test_api_retries_with_backoff_and_retry_after(monkeypatch):
    c, sleeps, calls = client_with(monkeypatch, [FakeResp(503), FakeResp(429, headers={"Retry-After": "3"}),
                                                 FakeResp(500), FakeResp(200, {"ok": 1})])
    assert c.get_json("/x") == {"ok": 1}
    assert sleeps == [0.5, 3.0, 2.0] and len(calls) == 4
    assert calls[0][1]["headers"]["X-API-Key"] == "key" and calls[0][1]["timeout"] == 2.0


def test_api_gives_up_after_max_retries(monkeypatch):
    c, sleeps, calls = client_with(monkeypatch, [FakeResp(503)] * 5)
    with pytest.raises(ApiError) as e:
        c.get_json("/x")
    assert e.value.status == 503 and len(calls) == 5 and len(sleeps) == 4


def test_api_timeout_status_none(monkeypatch):
    c, _, calls = client_with(monkeypatch, [requests.Timeout()] * 5)
    with pytest.raises(ApiError) as e:
        c.get_json("/x")
    assert e.value.status is None and len(calls) == 5


def test_api_no_retry_on_404(monkeypatch):
    c, sleeps, calls = client_with(monkeypatch, [FakeResp(404)])
    with pytest.raises(ApiError) as e:
        c.get_json("/x")
    assert e.value.status == 404 and len(calls) == 1 and sleeps == []


def test_api_rates_fallback_cache_and_usd(monkeypatch):
    c, _, calls = client_with(monkeypatch, [FakeResp(404), FakeResp(404), FakeResp(200, {"rates": {"UZS": 12000.0}})])
    day = dt.date(2026, 11, 8)
    assert c.get_rate(day, "UZS") == 12000.0
    assert [k["params"]["date"] for _, k in calls] == ["2026-11-08", "2026-11-07", "2026-11-06"]
    c.get_rate(day, "uzs"); assert len(calls) == 3                     # cached
    assert c.get_rate(day, "USD") == 1.0 and len(calls) == 3           # USD: no request


def test_api_rates_give_up_after_7_days(monkeypatch):
    c, _, calls = client_with(monkeypatch, [FakeResp(404)] * 20)
    with pytest.raises(ApiError):
        c.get_rates(dt.date(2026, 11, 8))
    assert len(calls) == 8                                              # the day + 7 earlier


def test_api_all_customers_pagination(monkeypatch):
    c, _, calls = client_with(monkeypatch, [FakeResp(200, {"items": [1, 2], "page": 1, "next_page": 2}),
                                            FakeResp(200, {"items": [3], "page": 2, "next_page": None})])
    assert c.get_all_customers() == [1, 2, 3] and len(calls) == 2


# ---------- T9 database (needs a PostgreSQL) ----------
DSN = os.environ.get("SHIPFAST_TEST_DSN")
needs_db = pytest.mark.skipif(not DSN, reason="set SHIPFAST_TEST_DSN to run the database tests")


def db_clean(**kw):
    base = dict(shipment_id="SF-1", customer_phone=None, carrier_code="SWF", origin_city="Tashkent",
                dest_city="Bukhara", created_at=pd.Timestamp("2026-11-03 10:00"), promised_date=None,
                weight_kg=1.5, cost=Decimal("125000.00"), currency="UZS", status="created",
                updated_at=pd.Timestamp("2026-11-03 12:00"))
    base.update(kw)
    return base


def db_rows():
    import psycopg
    with psycopg.connect(DSN) as conn:
        return conn.execute("select shipment_id, status, cost, updated_at, promised_date, customer_phone "
                            "from shipfast.shipments order by 1").fetchall()


@pytest.fixture
def empty_db():
    import psycopg
    with psycopg.connect(DSN) as conn:
        conn.execute("drop schema if exists shipfast cascade")
    yield


@needs_db
def test_load_idempotent_and_newer_wins(empty_db):
    from shipfast.load import load_shipments
    first = pd.DataFrame([db_clean(), db_clean(shipment_id="SF-2", promised_date=dt.date(2026, 11, 5),
                                               customer_phone="+998901234567")])
    load_shipments(first, DSN)
    load_shipments(first, DSN)                                          # re-run: no duplicates
    rows = db_rows()
    assert [r[0] for r in rows] == ["SF-1", "SF-2"]
    assert rows[0][4] is None and rows[1][4] == dt.date(2026, 11, 5) and rows[1][5] == "+998901234567"

    newer = pd.DataFrame([db_clean(status="delivered", updated_at=pd.Timestamp("2026-11-04 08:00"))])
    load_shipments(newer, DSN)
    assert db_rows()[0][1] == "delivered"

    older = pd.DataFrame([db_clean(status="lost", updated_at=pd.Timestamp("2026-11-01 08:00"))])
    load_shipments(older, DSN)                                          # older version never wins
    same = pd.DataFrame([db_clean(status="lost", updated_at=pd.Timestamp("2026-11-04 08:00"))])
    load_shipments(same, DSN)                                           # equal updated_at: no change
    assert db_rows()[0][1] == "delivered"


@needs_db
def test_load_empty_frame_creates_table(empty_db):
    from shipfast.load import load_shipments
    load_shipments(pd.DataFrame(columns=list(db_clean())), DSN)
    assert db_rows() == []