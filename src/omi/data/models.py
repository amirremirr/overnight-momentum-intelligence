"""Provider-neutral data containers."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Snapshot:
    symbol: str
    price: float | None = None
    price_time: datetime | None = None
    prev_close: float | None = None
    day_open: float | None = None
    day_high: float | None = None
    day_low: float | None = None
    day_volume: float | None = None
    bid: float | None = None
    ask: float | None = None
    quote_time: datetime | None = None

    @property
    def pct(self) -> float | None:
        if self.price and self.prev_close:
            return (self.price / self.prev_close - 1) * 100
        return None

    @property
    def spread_bps(self) -> float | None:
        if self.bid and self.ask and self.ask >= self.bid > 0:
            mid = (self.bid + self.ask) / 2
            return (self.ask - self.bid) / mid * 1e4
        return None


@dataclass
class NewsItem:
    headline: str
    created_at: datetime
    symbols: list[str] = field(default_factory=list)
    summary: str = ""
    source: str = ""
    url: str = ""


@dataclass
class Profile:
    symbol: str
    name: str = ""
    market_cap_musd: float | None = None   # millions of USD
    industry: str = ""
    exchange: str = ""


@dataclass
class EarningsEvent:
    symbol: str
    date: str          # YYYY-MM-DD
    hour: str = ""     # bmo (before open), amc (after close), dmh (during hours) or ""
