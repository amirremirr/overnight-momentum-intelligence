"""Alpaca Market Data + Trading calendar client.

Free (Basic) plan constraints handled here:
  * SIP (all-exchange) data is available only if older than ~15 minutes, so bar
    requests are capped at now - sip_delay_minutes and snapshots use delayed_sip.
  * Real-time prices are only from IEX; those are overlaid for the latest price.
On the paid plan (Algo Trader Plus) everything uses real-time SIP.
"""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from typing import Iterable

import pandas as pd

from ..timeutil import ET, Session, iso_utc, now_et, to_et
from .http import HttpClient, HttpError
from .models import NewsItem, Snapshot

log = logging.getLogger(__name__)

DATA_URL = "https://data.alpaca.markets"
TRADING_URL = "https://paper-api.alpaca.markets"   # calendar/clock/assets work with paper keys


def _chunks(items: list[str], n: int) -> Iterable[list[str]]:
    for i in range(0, len(items), n):
        yield items[i : i + n]


def _ts(s: str | None) -> datetime | None:
    if not s:
        return None
    return to_et(pd.Timestamp(s).to_pydatetime(warn=False))


class AlpacaClient:
    def __init__(self, key: str, secret: str, free_plan: bool = True, sip_delay_minutes: int = 16):
        headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
        # Basic plan allows 200 requests/minute; stay under it.
        self.data = HttpClient(DATA_URL, headers=headers, min_interval=0.32)
        self.trading = HttpClient(TRADING_URL, headers=headers, min_interval=0.32)
        self.free_plan = free_plan
        self.sip_delay = timedelta(minutes=sip_delay_minutes if free_plan else 0)
        self._snapshot_feed = "delayed_sip" if free_plan else "sip"

    # ------------------------------------------------------------------ calendar
    def calendar(self, start: date, end: date) -> list[Session]:
        rows = self.trading.get("/v2/calendar", {"start": start.isoformat(), "end": end.isoformat()})
        return [Session.build(date.fromisoformat(r["date"]), r["open"], r["close"]) for r in rows]

    # ------------------------------------------------------------------ universe
    def assets(self, exchanges: list[str]) -> list[str]:
        rows = self.trading.get("/v2/assets", {"status": "active", "asset_class": "us_equity"})
        out = []
        for r in rows:
            sym = r.get("symbol", "")
            if not r.get("tradable") or r.get("exchange") not in exchanges:
                continue
            if any(ch in sym for ch in "./ ") or len(sym) > 5:
                continue  # skips preferreds, units, warrants with suffixes
            out.append(sym)
        return sorted(set(out))

    def movers(self, top: int = 50) -> list[str]:
        try:
            res = self.data.get("/v1beta1/screener/stocks/movers", {"top": min(top, 50)})
        except HttpError as exc:
            log.warning("movers endpoint unavailable: %s", exc)
            return []
        return [g["symbol"] for g in res.get("gainers", [])]

    def most_actives(self, top: int = 100) -> list[str]:
        try:
            res = self.data.get("/v1beta1/screener/stocks/most-actives", {"by": "volume", "top": min(top, 100)})
        except HttpError as exc:
            log.warning("most-actives endpoint unavailable: %s", exc)
            return []
        return [g["symbol"] for g in res.get("most_actives", [])]

    # ------------------------------------------------------------------ snapshots
    def _get_snapshots(self, symbols: list[str], feed: str) -> dict:
        res = self.data.get("/v2/stocks/snapshots", {"symbols": ",".join(symbols), "feed": feed})
        if isinstance(res, dict) and "snapshots" in res and isinstance(res["snapshots"], dict):
            res = res["snapshots"]
        return res or {}

    def snapshots(self, symbols: list[str]) -> dict[str, Snapshot]:
        """Full-market snapshots (delayed SIP on free plan, SIP on paid)."""
        out: dict[str, Snapshot] = {}
        feed = self._snapshot_feed
        for chunk in _chunks(sorted(set(symbols)), 200):
            try:
                res = self._get_snapshots(chunk, feed)
            except HttpError as exc:
                if feed != "iex" and exc.status in (400, 403, 422):
                    log.warning("feed %s rejected (%s); falling back to iex", feed, exc.status)
                    feed = self._snapshot_feed = "iex"
                    res = self._get_snapshots(chunk, feed)
                else:
                    raise
            for sym, s in res.items():
                if not s:
                    continue
                out[sym] = self._parse_snapshot(sym, s)
        return out

    def realtime_prices(self, symbols: list[str]) -> dict[str, Snapshot]:
        """Latest real-time trade/quote. IEX on the free plan, SIP on paid."""
        feed = "iex" if self.free_plan else "sip"
        out: dict[str, Snapshot] = {}
        for chunk in _chunks(sorted(set(symbols)), 200):
            res = self._get_snapshots(chunk, feed)
            for sym, s in res.items():
                if s:
                    out[sym] = self._parse_snapshot(sym, s)
        return out

    @staticmethod
    def _parse_snapshot(sym: str, s: dict) -> Snapshot:
        lt = s.get("latestTrade") or {}
        lq = s.get("latestQuote") or {}
        db = s.get("dailyBar") or {}
        pb = s.get("prevDailyBar") or {}
        return Snapshot(
            symbol=sym,
            price=lt.get("p"),
            price_time=_ts(lt.get("t")),
            prev_close=pb.get("c"),
            day_open=db.get("o"),
            day_high=db.get("h"),
            day_low=db.get("l"),
            day_volume=db.get("v"),
            bid=lq.get("bp"),
            ask=lq.get("ap"),
            quote_time=_ts(lq.get("t")),
        )

    # ------------------------------------------------------------------ quotes
    def spread_at(self, symbols: list[str], ts: datetime, window_minutes: int = 2) -> dict[str, float]:
        """Median NBBO spread (bps) over the `window_minutes` before `ts`, SIP feed.

        Used for the free plan (ts = now - 16 min) and for replays (ts = a time
        inside the replayed session). A median over many quotes is steadier than
        the single latest quote in a snapshot.
        """
        cap = now_et() - self.sip_delay
        ts = min(ts, cap)
        out: dict[str, float] = {}
        for sym in symbols:
            try:
                res = self.data.get("/v2/stocks/quotes", {
                    "symbols": sym, "start": iso_utc(ts - timedelta(minutes=window_minutes)),
                    "end": iso_utc(ts), "limit": 200, "feed": "sip", "sort": "desc",
                })
            except HttpError as exc:
                log.warning("quotes %s failed: %s", sym, exc)
                continue
            spreads = []
            for q in (res.get("quotes") or {}).get(sym, []):
                bid, ask = q.get("bp") or 0, q.get("ap") or 0
                if bid > 0 and ask >= bid:
                    spreads.append((ask - bid) / ((ask + bid) / 2) * 1e4)
            if spreads:
                out[sym] = float(pd.Series(spreads).median())
        return out

    # ------------------------------------------------------------------ bars
    def bars(
        self,
        symbols: list[str],
        timeframe: str,
        start: datetime,
        end: datetime,
        adjustment: str = "raw",
    ) -> dict[str, pd.DataFrame]:
        """Historical bars, SIP feed, end capped by the free-plan delay."""
        cap = now_et() - self.sip_delay
        if end > cap:
            end = cap
        frames: dict[str, list[dict]] = {}
        for chunk in _chunks(sorted(set(symbols)), 100):
            token = None
            while True:
                params = {
                    "symbols": ",".join(chunk),
                    "timeframe": timeframe,
                    "start": iso_utc(start),
                    "end": iso_utc(end),
                    "limit": 10000,
                    "adjustment": adjustment,
                    "feed": "sip",
                    "sort": "asc",
                    "page_token": token,
                }
                res = self.data.get("/v2/stocks/bars", params)
                for sym, rows in (res.get("bars") or {}).items():
                    frames.setdefault(sym, []).extend(rows)
                token = res.get("next_page_token")
                if not token:
                    break
        return {sym: bars_to_frame(rows) for sym, rows in frames.items()}

    # ------------------------------------------------------------------ news
    def news(self, symbols: list[str], start: datetime, end: datetime) -> list[NewsItem]:
        items: list[NewsItem] = []
        seen: set = set()
        for chunk in _chunks(sorted(set(symbols)), 40):
            token = None
            pages = 0
            while True:
                res = self.data.get(
                    "/v1beta1/news",
                    {
                        "symbols": ",".join(chunk),
                        "start": iso_utc(start),
                        "end": iso_utc(end),
                        "limit": 50,
                        "sort": "desc",
                        "include_content": "false",
                        "page_token": token,
                    },
                )
                for n in res.get("news", []):
                    if n.get("id") in seen:
                        continue
                    seen.add(n.get("id"))
                    items.append(
                        NewsItem(
                            headline=n.get("headline", ""),
                            created_at=_ts(n.get("created_at")) or now_et(),
                            symbols=n.get("symbols", []),
                            summary=n.get("summary", "") or "",
                            source=n.get("source", "") or n.get("author", ""),
                            url=n.get("url", "") or "",
                        )
                    )
                token = res.get("next_page_token")
                pages += 1
                if not token or pages >= 6:
                    break
        return items


def bars_to_frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["t", "o", "h", "l", "c", "v", "vw"])
    df = pd.DataFrame(rows)
    df["t"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert(ET)
    if "vw" not in df.columns:
        df["vw"] = (df["h"] + df["l"] + df["c"]) / 3
    return df[["t", "o", "h", "l", "c", "v", "vw"]].sort_values("t").reset_index(drop=True)
