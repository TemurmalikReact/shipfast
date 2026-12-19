"""T1–T3: parsing helpers. Rules: TASKS.md and DATASET.md."""
from __future__ import annotations

import datetime as dt
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import re

TASHKENT_OFFSET = dt.timezone(dt.timedelta(hours=5))
_EMPTY_TOKENS = {"", "-", "n/a", "na", "null", "none"}
_CURRENCY_STRIP_RE = re.compile(
    r"(?:so['’]m|som|uzs|usd|kzt|\$)",
    flags=re.IGNORECASE,
)
_SPACE_STRIP_RE = re.compile(r"[\s\u00a0\u202f\u2009]+")
_CENT = Decimal("0.01")
_WEIGHT_RE = re.compile(
    r"^\s*([+-]?\d+(?:[.,]\d+)?)\s*(kg|g)?\s*$",
    flags=re.IGNORECASE,
)
_EPOCH_RE = re.compile(r"^\d{9,11}$")
_OFFSET_RE = re.compile(r"([+-])(\d{2}):?(\d{2})$")
_DATE_FORMATS = ("%Y-%m-%d", "%d.%m.%Y", "%m/%d/%Y")
_DT_FORMATS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%d.%m.%Y %H:%M:%S",
    "%d.%m.%Y %H:%M",
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y %H:%M",
)


def _is_empty(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().casefold() in _EMPTY_TOKENS
    return False


def _valid_thousands_groups(int_part: str) -> bool:
    parts = int_part.split(",")
    if len(parts) < 2:
        return False
    if not re.fullmatch(r"\d{1,3}", parts[0]):
        return False
    return all(re.fullmatch(r"\d{3}", p) for p in parts[1:])


def parse_amount(value) -> Decimal | None:
    """T1. A money string (or int/Decimal) -> Decimal with exactly 2 decimals, None if empty, ValueError if invalid."""
    if value is None or isinstance(value, bool):
        if value is None:
            return None
        raise ValueError(f"Invalid amount: {value!r}")

    if isinstance(value, int):
        return Decimal(value).quantize(_CENT, rounding=ROUND_HALF_UP)

    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"Non-finite amount: {value!r}")
        exp = value.as_tuple().exponent
        if isinstance(exp, int) and exp < -2:
            raise ValueError(f"More than 2 decimal places: {value!r}")
        return value.quantize(_CENT, rounding=ROUND_HALF_UP)

    if not isinstance(value, str):
        raise ValueError(f"Unsupported amount type: {type(value).__name__}")

    raw = value.strip()
    if raw.casefold() in _EMPTY_TOKENS:
        return None

    sign = -1 if raw.startswith("-") else 1
    s = raw[1:] if raw[0] in "+-" else raw
    s = _CURRENCY_STRIP_RE.sub("", s)
    s = _SPACE_STRIP_RE.sub("", s).strip()
    if not s or s.casefold() in _EMPTY_TOKENS:
        raise ValueError(f"Invalid amount: {value!r}")

    if s[0] in "+-":
        if s[0] == "-":
            sign *= -1
        s = s[1:]

    has_dot = "." in s
    has_comma = "," in s

    if has_dot and has_comma:
        if s.rfind(".") > s.rfind(","):
            dec_sep, thou_sep = ".", ","
        else:
            dec_sep, thou_sep = ",", "."
        int_raw, dec_raw = s.rsplit(dec_sep, 1)
        if dec_sep in int_raw or not re.fullmatch(r"\d{1,2}", dec_raw):
            raise ValueError(f"Invalid decimal part in amount: {value!r}")
        if thou_sep in int_raw:
            groups = int_raw.split(thou_sep)
            if not re.fullmatch(r"\d{1,3}", groups[0]) or not all(
                re.fullmatch(r"\d{3}", g) for g in groups[1:]
            ):
                raise ValueError(f"Invalid thousands grouping in amount: {value!r}")
            int_clean = "".join(groups)
        else:
            if not re.fullmatch(r"\d+", int_raw):
                raise ValueError(f"Invalid integer part in amount: {value!r}")
            int_clean = int_raw
        normalized = f"{int_clean}.{dec_raw}"
    elif has_comma or has_dot:
        sep = "," if has_comma else "."
        parts = s.split(sep)
        if len(parts) == 2 and re.fullmatch(r"\d{1,2}", parts[1]) and not (
            len(parts[1]) == 3 and len(parts[0]) <= 3 and sep == ","
        ):
            if not re.fullmatch(r"\d+", parts[0]):
                raise ValueError(f"Invalid integer part in amount: {value!r}")
            normalized = f"{parts[0]}.{parts[1]}"
        else:
            if not re.fullmatch(r"\d{1,3}", parts[0]) or not all(
                re.fullmatch(r"\d{3}", g) for g in parts[1:]
            ):
                raise ValueError(f"Invalid thousands grouping in amount: {value!r}")
            normalized = "".join(parts)
    else:
        if not re.fullmatch(r"\d+", s):
            raise ValueError(f"Invalid amount: {value!r}")
        normalized = s

    try:
        dec = Decimal(normalized)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid amount: {value!r}") from exc

    if sign < 0:
        dec = -dec
    return dec.quantize(_CENT, rounding=ROUND_HALF_UP)


def parse_date(value) -> dt.date | None:
    """T2. YYYY-MM-DD, DD.MM.YYYY or MM/DD/YYYY -> date. None if empty."""
    if _is_empty(value):
        return None
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    if not isinstance(value, str):
        raise ValueError(f"Invalid date: {value!r}")

    s = value.strip()
    if s.casefold() in _EMPTY_TOKENS:
        return None

    for fmt in _DATE_FORMATS:
        try:
            return dt.datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Invalid date: {value!r}")


def parse_datetime(value) -> dt.datetime | None:
    """T2. Any supported timestamp -> NAIVE datetime in Tashkent local time (UTC+5). None if empty."""
    if _is_empty(value):
        return None
    if isinstance(value, dt.datetime):
        if value.tzinfo is not None:
            return value.astimezone(TASHKENT_OFFSET).replace(tzinfo=None)
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        aware = dt.datetime.fromtimestamp(float(value), tz=dt.timezone.utc)
        return aware.astimezone(TASHKENT_OFFSET).replace(tzinfo=None)
    if not isinstance(value, str):
        raise ValueError(f"Invalid datetime: {value!r}")

    s = value.strip()
    if s.casefold() in _EMPTY_TOKENS:
        return None

    if _EPOCH_RE.fullmatch(s):
        aware = dt.datetime.fromtimestamp(int(s), tz=dt.timezone.utc)
        return aware.astimezone(TASHKENT_OFFSET).replace(tzinfo=None)

    if s in _DATE_FORMATS or any(
        _try_date(s, fmt) for fmt in _DATE_FORMATS
    ):
        raise ValueError(f"Date without time is not a valid datetime: {value!r}")

    iso_candidate = s
    if iso_candidate.endswith(("Z", "z")):
        iso_candidate = iso_candidate[:-1] + "+00:00"
    m_off = _OFFSET_RE.search(iso_candidate)
    if m_off and ("T" in iso_candidate or " " in iso_candidate):
        sign_ch, hh, mm = m_off.groups()
        iso_candidate = iso_candidate[: m_off.start()] + f"{sign_ch}{hh}:{mm}"
        try:
            parsed = dt.datetime.fromisoformat(iso_candidate)
            if parsed.tzinfo is None:
                raise ValueError(f"Expected timezone-aware datetime: {value!r}")
            return parsed.astimezone(TASHKENT_OFFSET).replace(tzinfo=None)
        except ValueError as exc:
            raise ValueError(f"Invalid datetime: {value!r}") from exc

    if iso_candidate.endswith("+00:00"):
        try:
            parsed = dt.datetime.fromisoformat(iso_candidate)
            return parsed.astimezone(TASHKENT_OFFSET).replace(tzinfo=None)
        except ValueError as exc:
            raise ValueError(f"Invalid datetime: {value!r}") from exc

    normalized_s = s.replace("T", " ")
    for fmt in _DT_FORMATS:
        try:
            return dt.datetime.strptime(normalized_s, fmt)
        except ValueError:
            continue

    raise ValueError(f"Invalid datetime: {value!r}")


def _try_date(s: str, fmt: str) -> bool:
    try:
        dt.datetime.strptime(s, fmt)
        return True
    except ValueError:
        return False


def parse_weight(value) -> float | None:
    """T3. '1.5', '1,5', '2.25 kg', '1500g' -> kilograms rounded to 3 decimals. None if empty."""
    if _is_empty(value):
        return None
    if isinstance(value, bool):
        raise ValueError(f"Invalid weight: {value!r}")
    if isinstance(value, (int, float, Decimal)):
        val = Decimal(str(value))
        if not val.is_finite():
            raise ValueError(f"Invalid weight: {value!r}")
        return float(val.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))
    if not isinstance(value, str):
        raise ValueError(f"Invalid weight: {value!r}")

    m = _WEIGHT_RE.match(value)
    if not m:
        raise ValueError(f"Invalid weight: {value!r}")

    num_str, unit = m.groups()
    num_clean = num_str.replace(",", ".")
    try:
        val = Decimal(num_clean)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid weight: {value!r}") from exc

    if unit and unit.lower() == "g":
        val = val / Decimal("1000")

    return float(val.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def normalize_phone(value) -> str | None:
    """T3. Any Uzbek phone spelling -> '+998XXXXXXXXX', or None if it isn't a valid Uzbek number."""
    if value is None or not isinstance(value, (str, int)):
        return None
    digits = re.sub(r"\D+", "", str(value))
    if len(digits) == 12 and digits.startswith("998"):
        return f"+{digits}"
    if len(digits) == 9:
        return f"+998{digits}"
    if len(digits) == 10 and digits.startswith("8"):
        return f"+998{digits[1:]}"
    return None