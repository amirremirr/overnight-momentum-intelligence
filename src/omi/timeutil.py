"""US/Eastern time helpers and trading-session logic."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")
ANKARA = ZoneInfo("Europe/Istanbul")


def now_et() -> datetime:
    return datetime.now(tz=ET)


def to_et(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    return ts.astimezone(ET)


def parse_hhmm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def iso_utc(ts: datetime) -> str:
    return to_et(ts).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class Session:
    day: date
    open: datetime   # ET aware
    close: datetime  # ET aware

    @property
    def early_close(self) -> bool:
        return self.close.time() < time(16, 0)

    @classmethod
    def build(cls, day: date, open_hhmm: str, close_hhmm: str) -> "Session":
        return cls(
            day=day,
            open=datetime.combine(day, parse_hhmm(open_hhmm), tzinfo=ET),
            close=datetime.combine(day, parse_hhmm(close_hhmm), tzinfo=ET),
        )


class Calendar:
    """Holds trading sessions (from the provider's calendar endpoint)."""

    def __init__(self, sessions: list[Session]):
        self.sessions = sorted(sessions, key=lambda s: s.day)
        self._by_day = {s.day: s for s in self.sessions}

    def get(self, day: date) -> Session | None:
        return self._by_day.get(day)

    def is_trading_day(self, day: date) -> bool:
        return day in self._by_day

    def previous(self, day: date, n: int = 1) -> Session | None:
        prior = [s for s in self.sessions if s.day < day]
        return prior[-n] if len(prior) >= n else None

    def next(self, day: date) -> Session | None:
        for s in self.sessions:
            if s.day > day:
                return s
        return None

    def last_n_before(self, day: date, n: int) -> list[Session]:
        prior = [s for s in self.sessions if s.day < day]
        return prior[-n:]


def within_window(now: datetime, start: str, end: str) -> bool:
    t = to_et(now).time()
    return parse_hhmm(start) <= t <= parse_hhmm(end)


def fmt_et(ts: datetime | None) -> str:
    if ts is None:
        return "n/a"
    return to_et(ts).strftime("%H:%M ET")


def default_calendar_range(today: date) -> tuple[date, date]:
    return today - timedelta(days=40), today + timedelta(days=10)
