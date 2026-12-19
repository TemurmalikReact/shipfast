"""T7: client for the ShipFast partner API (mock_api/server.py)."""
from __future__ import annotations

import datetime as dt
import time

import requests

_RETRY_STATUSES = {429, 500, 502, 503, 504}


class ApiError(Exception):
    """Raised for API failures. `status` is the HTTP status code, or None for a timeout/connection error."""

    def __init__(self, status, message=""):
        super().__init__(f"API error {status}: {message}")
        self.status = status


class ApiClient:
    def __init__(
        self,
        base_url,
        api_key,
        timeout=2.0,
        max_retries=4,
        backoff=0.5,
        sleep=time.sleep,
    ):
        """Keep every argument. Always wait with self.sleep (never time.sleep directly): tests replace it."""
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self.sleep = sleep
        self.session = requests.Session()
        self._rates_cache: dict[dt.date, dict] = {}

    def get_json(self, path, params=None):
        """GET base_url + path with retries. Returns the parsed JSON body."""
        url = f"{self.base_url}{path}" if path.startswith("/") else f"{self.base_url}/{path}"
        headers = {"X-API-Key": self.api_key}
        last_status = None
        last_msg = ""

        for attempt in range(self.max_retries + 1):
            try:
                resp = self.session.get(
                    url, params=params, headers=headers, timeout=self.timeout
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_status = None
                last_msg = str(exc)
                if attempt < self.max_retries:
                    self.sleep(self.backoff * (2**attempt))
                    continue
                raise ApiError(None, last_msg) from exc

            status = resp.status_code
            if status == 200:
                return resp.json()

            last_status = status
            last_msg = resp.text

            if status in _RETRY_STATUSES and attempt < self.max_retries:
                retry_after_hdr = resp.headers.get("Retry-After")
                delay = self.backoff * (2**attempt)
                if retry_after_hdr is not None:
                    try:
                        delay = float(retry_after_hdr)
                    except ValueError:
                        pass
                self.sleep(delay)
                continue

            raise ApiError(status, last_msg)

        raise ApiError(last_status, last_msg)

    def get_rates(self, day: dt.date) -> dict:
        """Rates for `day` (or the closest earlier day that has rates, at most 7 days back). Cached."""
        if isinstance(day, dt.datetime):
            day = day.date()
        if day in self._rates_cache:
            return self._rates_cache[day]

        last_err = None
        for offset in range(0, 8):
            candidate = day - dt.timedelta(days=offset)
            if candidate in self._rates_cache:
                rates = self._rates_cache[candidate]
                self._rates_cache[day] = rates
                return rates
            try:
                payload = self.get_json("/rates", params={"date": candidate.isoformat()})
                rates = payload["rates"]
                self._rates_cache[candidate] = rates
                self._rates_cache[day] = rates
                return rates
            except ApiError as exc:
                last_err = exc
                if exc.status == 404:
                    continue
                raise

        raise last_err if last_err is not None else ApiError(404, "No rates found")

    def get_rate(self, day: dt.date, currency: str) -> float:
        """Units of `currency` per 1 USD on `day`. USD is always 1.0 (no request)."""
        cur = currency.strip().upper()
        if cur == "USD":
            return 1.0
        rates = self.get_rates(day)
        return float(rates[cur])

    def get_all_customers(self) -> list:
        """Every customer, following next_page until it is null."""
        customers: list = []
        page = 1
        while page is not None:
            payload = self.get_json("/customers", params={"page": page})
            items = payload.get("items", [])
            customers.extend(items)
            page = payload.get("next_page")
        return customers