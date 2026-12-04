"""Small HTTP client with pacing and retries (429 / 5xx / network errors)."""
from __future__ import annotations

import logging
import time
from typing import Any

import requests

log = logging.getLogger(__name__)


class HttpError(RuntimeError):
    def __init__(self, status: int, url: str, body: str):
        super().__init__(f"HTTP {status} for {url}: {body[:300]}")
        self.status = status


class HttpClient:
    def __init__(
        self,
        base_url: str,
        headers: dict[str, str] | None = None,
        params: dict[str, str] | None = None,
        min_interval: float = 0.0,
        timeout: float = 25.0,
        max_retries: int = 4,
    ):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update(headers or {})
        self.default_params = params or {}
        self.min_interval = min_interval
        self.timeout = timeout
        self.max_retries = max_retries
        self._last = 0.0

    def _pace(self) -> None:
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        url = f"{self.base_url}/{path.lstrip('/')}"
        merged = {**self.default_params, **{k: v for k, v in (params or {}).items() if v is not None}}
        backoff = 2.0
        for attempt in range(self.max_retries + 1):
            self._pace()
            try:
                resp = self.session.get(url, params=merged, timeout=self.timeout)
            except requests.RequestException as exc:
                if attempt == self.max_retries:
                    raise
                log.warning("network error %s (attempt %d): %s", url, attempt + 1, exc)
                time.sleep(backoff)
                backoff *= 2
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt == self.max_retries:
                    raise HttpError(resp.status_code, url, resp.text)
                retry_after = resp.headers.get("Retry-After")
                sleep_for = float(retry_after) if retry_after and retry_after.isdigit() else backoff
                log.warning("HTTP %s from %s, retrying in %.1fs", resp.status_code, url, sleep_for)
                time.sleep(sleep_for)
                backoff *= 2
                continue
            if resp.status_code >= 400:
                raise HttpError(resp.status_code, url, resp.text)
            return resp.json()
        raise RuntimeError("unreachable")
