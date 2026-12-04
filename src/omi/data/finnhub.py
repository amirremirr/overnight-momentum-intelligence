"""Finnhub client: company profile (size, industry) and earnings calendar.

Free tier: 60 calls/minute, US coverage. Profiles are cached in the database
so each symbol is fetched at most once a month.
"""
from __future__ import annotations

import logging
from datetime import date

from .http import HttpClient, HttpError
from .models import EarningsEvent, Profile

log = logging.getLogger(__name__)


class FinnhubClient:
    def __init__(self, key: str):
        self.http = HttpClient("https://finnhub.io/api/v1", params={"token": key}, min_interval=1.05)

    def profile(self, symbol: str) -> Profile | None:
        try:
            res = self.http.get("/stock/profile2", {"symbol": symbol})
        except HttpError as exc:
            log.warning("profile %s failed: %s", symbol, exc)
            return None
        if not res or not res.get("marketCapitalization"):
            return Profile(symbol=symbol)  # empty profile: ETF, fund or unknown
        return Profile(
            symbol=symbol,
            name=res.get("name", ""),
            market_cap_musd=float(res.get("marketCapitalization") or 0) or None,
            industry=res.get("finnhubIndustry", "") or "",
            exchange=res.get("exchange", "") or "",
        )

    def earnings(self, start: date, end: date) -> list[EarningsEvent] | None:
        """Earnings events, or None if the calendar could not be fetched (unknown, not empty)."""
        try:
            res = self.http.get("/calendar/earnings", {"from": start.isoformat(), "to": end.isoformat()})
        except Exception as exc:  # noqa: BLE001
            log.warning("earnings calendar failed: %s", exc)
            return None
        out = []
        for r in res.get("earningsCalendar", []) or []:
            if r.get("symbol") and r.get("date"):
                out.append(EarningsEvent(symbol=r["symbol"], date=r["date"], hour=(r.get("hour") or "").lower()))
        return out
