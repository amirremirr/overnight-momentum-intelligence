"""Synthetic market used by `python -m omi demo` and the tests.

Every number here is invented. Each fake ticker exercises one path through the
scanner (gradual accumulation, late spike, exhaustion, dilution, earnings
tomorrow, acquisition target, thin liquidity, leveraged ETF and so on).
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd

from ..timeutil import ET, Session
from .models import EarningsEvent, NewsItem, Profile, Snapshot


@dataclass
class Scenario:
    symbol: str
    pct: float
    shape: str             # gradual | late | exhaustion | news | flat
    price: float
    adv_musd: float        # average daily dollar volume (millions)
    rvol: float
    spread_bps: float
    mcap_musd: float | None
    industry: str
    beta_group: str = ""   # symbols in the same group share a daily return factor
    vol: float = 0.018     # daily return volatility
    gap_vol: float = 0.006


SCENARIOS = [
    Scenario("NVDQ", 4.3, "gradual", 141.0, 9000, 2.1, 2, 3_400_000, "Semiconductors", "semi", 0.025, 0.007),
    Scenario("AMDQ", 3.7, "gradual", 162.0, 4000, 1.9, 3, 260_000, "Semiconductors", "semi", 0.028, 0.008),
    Scenario("AVGQ", 3.1, "news", 228.0, 3500, 1.6, 3, 1_050_000, "Semiconductors", "semi", 0.024, 0.007),
    Scenario("BNKQ", 2.6, "news", 58.0, 900, 1.7, 4, 120_000, "Banking", "", 0.014, 0.004),
    Scenario("XYZQ", 6.2, "late", 18.5, 60, 4.5, 18, 900, "Technology", "", 0.045, 0.02),
    Scenario("FADQ", 4.0, "exhaustion", 33.0, 120, 3.4, 9, 4_500, "Retail", "", 0.035, 0.015),
    Scenario("BIOQ", 7.4, "news", 12.0, 80, 5.5, 25, 700, "Biotechnology", "", 0.06, 0.035),
    Scenario("ERNQ", 3.5, "gradual", 75.0, 600, 1.8, 4, 40_000, "Software", "", 0.02, 0.008),
    Scenario("TGTQ", 7.0, "news", 41.0, 400, 6.0, 5, 6_000, "Pharmaceuticals", "", 0.02, 0.01),
    Scenario("THNQ", 5.1, "gradual", 9.0, 22, 1.4, 120, 350, "Machinery", "", 0.03, 0.012),
    Scenario("ENRQ", 2.9, "gradual", 96.0, 700, 1.5, 4, 90_000, "Energy", "", 0.017, 0.006),
    Scenario("SOXQ", 6.5, "gradual", 30.0, 2500, 1.8, 3, None, "", "semi", 0.05, 0.015),
    Scenario("MSFQ", 0.4, "flat", 420.0, 9000, 0.9, 1, 3_100_000, "Technology", "", 0.012, 0.004),
    Scenario("LOSQ", -3.2, "flat", 50.0, 300, 1.3, 5, 9_000, "Retail", "", 0.02, 0.008),
]

MARKET = {
    "SPY": 0.62, "QQQ": 0.91, "IWM": 0.35, "DIA": 0.40, "VIXY": -2.4, "TLT": 0.18,
    "SMH": 2.4, "XLK": 1.1, "IGV": 0.6, "XLC": 0.3, "XBI": 0.9, "XLV": 0.1, "KRE": 0.8, "XLF": 0.6,
    "XLE": -0.7, "XLU": -0.2, "XLRE": 0.1, "XRT": 0.4, "XLY": 0.5, "XLP": -0.1, "ITA": 0.3,
    "JETS": 0.2, "XLI": 0.4, "IYT": 0.3, "XHB": 0.2, "XME": 0.5, "XLB": 0.1,
}


def _rng(sym: str, salt: str = "") -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(f"{sym}{salt}".encode()))


def _shape(kind: str, t: np.ndarray) -> np.ndarray:
    if kind == "gradual":
        return 0.15 + 0.85 * t**0.95
    if kind == "late":
        ramp = np.clip((t - 0.82) / 0.18, 0, 1)
        return np.where(t < 0.82, 0.12 + 0.05 * t, 0.16 + 0.84 * ramp**1.4)
    if kind == "exhaustion":
        peak = 3.0
        decay = np.clip((t - 0.3) / 0.7, 0, 1)
        return np.where(t < 0.3, 0.4 + (peak - 0.4) * (t / 0.3), peak - (peak - 1.0) * decay**0.7)
    if kind == "news":
        return 0.75 + 0.25 * t**0.8
    return np.ones_like(t) * 1.0


def _volume_curve(n: int) -> np.ndarray:
    x = np.linspace(0, 1, n)
    c = 1.0 + 2.2 * (1 - x) ** 6 + 1.6 * x**8
    return c / c.sum()


class DemoMarket:
    """Implements the same methods as AlpacaClient + FinnhubClient."""

    free_plan = True

    def __init__(self, today: date, now: datetime | None = None, sip_delay_minutes: int = 16):
        self.today = today
        self.now = now or datetime.combine(today, time(15, 40), tzinfo=ET)
        self.delay = timedelta(minutes=sip_delay_minutes)
        self.sessions = self._sessions()
        self.scen = {s.symbol: s for s in SCENARIOS}
        self._daily: dict[str, pd.DataFrame] = {}
        self._premarket_gap: dict[str, float] = {}
        self._intraday: dict[str, pd.DataFrame] = {}
        self._build()

    # ----------------------------------------------------------------- calendar
    def _sessions(self) -> list[Session]:
        out = []
        d = self.today - timedelta(days=160)
        while d <= self.today + timedelta(days=15):
            if d.weekday() < 5:
                out.append(Session.build(d, "09:30", "16:00"))
            d += timedelta(days=1)
        return out

    def calendar(self, start: date, end: date) -> list[Session]:
        return [s for s in self.sessions if start <= s.day <= end]

    # ----------------------------------------------------------------- synthesis
    def _build(self) -> None:
        past = [s for s in self.sessions if s.day < self.today][-100:]
        groups: dict[str, np.ndarray] = {}
        for sym, sc in self._all_specs().items():
            rng = _rng(sym)
            if sc.beta_group:
                if sc.beta_group not in groups:
                    groups[sc.beta_group] = _rng(sc.beta_group).normal(0, 1, len(past))
                factor = groups[sc.beta_group]
                rets = sc.vol * (0.9 * factor + 0.4 * rng.normal(0, 1, len(past)))
            else:
                rets = rng.normal(0.0004, sc.vol, len(past))
            closes = sc.price * np.exp(np.cumsum(rets[::-1]))[::-1] / np.exp(rets[-1] * 0)
            closes = closes / closes[-1] * sc.price
            gaps = rng.normal(0, sc.gap_vol, len(past))
            opens = np.r_[closes[0], closes[:-1]] * (1 + gaps)
            highs = np.maximum(opens, closes) * (1 + np.abs(rng.normal(0, sc.vol / 2, len(past))))
            lows = np.minimum(opens, closes) * (1 - np.abs(rng.normal(0, sc.vol / 2, len(past))))
            vols = sc.adv_musd * 1e6 / sc.price * rng.lognormal(0, 0.25, len(past))
            self._daily[sym] = pd.DataFrame({
                "t": [datetime.combine(s.day, time(0, 0), tzinfo=ET) for s in past],
                "o": opens, "h": highs, "l": lows, "c": closes, "v": vols, "vw": (highs + lows + closes) / 3,
            })
            frames = []
            for s, c_prev, c_close, v_day in zip(past[-11:], closes[-12:-1], closes[-11:], vols[-11:]):
                frames.append(self._intraday_day(sym, s, c_prev, c_close, v_day, "random", rng))
            prev_close = closes[-1]
            today_close = prev_close * (1 + sc.pct / 100)
            today_sess = Session.build(self.today, "09:30", "16:00")
            frames.append(self._intraday_day(sym, today_sess, prev_close, today_close, float(np.mean(vols[-20:])) * sc.rvol, sc.shape, rng))
            # next session (revealed only once the clock passes it): used by follow-up/outcome demos
            nxt = next(s for s in self.sessions if s.day > self.today)
            gap = float(rng.normal(0.002, sc.gap_vol))
            next_close = today_close * (1 + gap + float(rng.normal(0, sc.vol * 0.7)))
            self._premarket_gap[sym] = gap
            frames.append(self._intraday_day(sym, nxt, today_close, next_close, float(np.mean(vols[-20:])), "random", rng, gap))
            intr = pd.concat(frames, ignore_index=True)
            self._intraday[sym] = intr
            extra = []
            for d in (self.today, nxt.day):
                b = intr[[t.date() == d for t in intr["t"]]]
                extra.append({"t": datetime.combine(d, time(0, 0), tzinfo=ET), "o": b["o"].iloc[0], "h": b["h"].max(),
                              "l": b["l"].min(), "c": b["c"].iloc[-1], "v": b["v"].sum(), "vw": b["vw"].mean()})
            self._daily[sym] = pd.concat([self._daily[sym], pd.DataFrame(extra)], ignore_index=True)

    def _all_specs(self) -> dict[str, Scenario]:
        specs = {s.symbol: s for s in SCENARIOS}
        for sym, pct in MARKET.items():
            vol = 0.04 if sym == "VIXY" else 0.011
            specs[sym] = Scenario(sym, pct, "gradual" if pct > 0 else "flat", 100.0, 5000, 1.1, 1, None, "", "", vol, 0.004)
        return specs

    def _intraday_day(self, sym, sess: Session, prev_close, close, day_vol, kind, rng, gap: float = 0.0) -> pd.DataFrame:
        n = int((sess.close - sess.open).total_seconds() // 300)
        t = np.linspace(0, 1, n)
        if kind == "random":
            open_px = prev_close * (1 + gap)
            noise = np.cumsum(rng.normal(0, prev_close * 0.0015, n))
            noise -= noise[0]
            path = open_px + (close - open_px) * t + noise - noise[-1] * t
        else:
            frac = _shape(kind, t)
            path = prev_close + (close - prev_close) * frac
            path = path * (1 + rng.normal(0, 0.0008, n))
        opens = np.r_[prev_close + (path[0] - prev_close) * 0.98, path[:-1]]
        highs = np.maximum(opens, path) * (1 + np.abs(rng.normal(0, 0.0007, n)))
        lows = np.minimum(opens, path) * (1 - np.abs(rng.normal(0, 0.0007, n)))
        curve = _volume_curve(n)
        if kind == "late":
            curve = curve * np.where(t > 0.82, 4.0, 0.7)
        if kind == "exhaustion":
            curve = curve * np.where((t > 0.2) & (t < 0.35), 6.0, 0.7)
        curve = curve / curve.sum()
        vols = day_vol * curve * rng.lognormal(0, 0.15, n)
        ts = [sess.open + timedelta(minutes=5 * i) for i in range(n)]
        return pd.DataFrame({"t": ts, "o": opens, "h": highs, "l": lows, "c": path, "v": vols, "vw": (highs + lows + path) / 3})

    # ----------------------------------------------------------------- provider API
    def assets(self, exchanges) -> list[str]:
        return sorted(self.scen)

    def movers(self, top: int = 50) -> list[str]:
        return [s.symbol for s in sorted(SCENARIOS, key=lambda x: -x.pct)][:top]

    def most_actives(self, top: int = 100) -> list[str]:
        return [s.symbol for s in sorted(SCENARIOS, key=lambda x: -x.adv_musd)][:top]

    def _price_at(self, sym: str, ts: datetime) -> tuple[float, datetime, float]:
        bars = self._intraday[sym]
        today = bars[[t.date() == self.today for t in bars["t"]]]
        upto = today[[t <= ts - timedelta(minutes=5) for t in today["t"]]]
        if upto.empty:
            return self._prev_close(sym), ts, 0.0
        return float(upto.iloc[-1]["c"]), upto.iloc[-1]["t"] + timedelta(minutes=5), float(upto["v"].sum())

    def _prev_close(self, sym: str) -> float:
        d = self._daily[sym]
        return float(d[[t.date() < self.today for t in d["t"]]]["c"].iloc[-1])

    def _snap(self, sym: str, ts: datetime) -> Snapshot:
        sc = self._all_specs()[sym]
        price, pt, vol = self._price_at(sym, ts)
        half = price * sc.spread_bps / 2e4
        d = self._intraday[sym]
        today = d[[t.date() == self.today for t in d["t"]]]
        return Snapshot(
            symbol=sym, price=price, price_time=pt, prev_close=self._prev_close(sym),
            day_open=float(today.iloc[0]["o"]), day_high=float(today["h"].max()), day_low=float(today["l"].min()),
            day_volume=vol, bid=price - half, ask=price + half, quote_time=ts,
        )

    def snapshots(self, symbols: list[str]) -> dict[str, Snapshot]:
        return {s: self._snap(s, self.now - self.delay) for s in symbols if s in self._intraday}

    def spread_at(self, symbols: list[str], ts: datetime, window_minutes: int = 2) -> dict[str, float]:
        specs = self._all_specs()
        return {s: float(specs[s].spread_bps) for s in symbols if s in specs}

    def realtime_prices(self, symbols: list[str]) -> dict[str, Snapshot]:
        if self.now.date() > self.today and self.now.time() < time(9, 30):
            out = {}
            for s in symbols:
                if s not in self._intraday:
                    continue
                d = self._intraday[s]
                close = float(d[[t.date() == self.today for t in d["t"]]]["c"].iloc[-1])
                px = close * (1 + 0.7 * self._premarket_gap[s])
                out[s] = Snapshot(symbol=s, price=px, price_time=self.now - timedelta(minutes=3), prev_close=close)
            return out
        return {s: self._snap(s, self.now) for s in symbols if s in self._intraday}

    def bars(self, symbols, timeframe, start, end, adjustment="raw") -> dict[str, pd.DataFrame]:
        end = min(end, self.now - self.delay)
        out = {}
        for s in symbols:
            if s not in self._intraday:
                continue
            if timeframe == "1Day":
                d = self._daily[s]
                closed = [datetime.combine(t.date(), time(16, 0), tzinfo=ET) <= self.now for t in d["t"]]
                keep = [(start <= t <= end) and c for t, c in zip(d["t"], closed)]
                out[s] = d[keep].reset_index(drop=True)
            else:
                d = self._intraday[s]
                out[s] = d[[(start <= t < end - timedelta(minutes=4)) for t in d["t"]]].reset_index(drop=True)
        return out

    def news(self, symbols, start, end) -> list[NewsItem]:
        base = datetime.combine(self.today, time(8, 5), tzinfo=ET)
        prev = base - timedelta(days=1)
        items = [
            NewsItem("NVDQ awarded multi-year AI datacenter supply contract with hyperscaler", base, ["NVDQ"], "", "Benzinga", "https://example.com/nvdq"),
            NewsItem("Analyst upgrades AVGQ to Buy, raises price target to $260", base + timedelta(minutes=20), ["AVGQ"], "", "Benzinga", "https://example.com/avgq"),
            NewsItem("BNKQ shares rise after analyst upgrade to Outperform", base + timedelta(minutes=40), ["BNKQ"], "", "Benzinga", ""),
            NewsItem("BIOQ announces FDA approval for lead candidate", base - timedelta(hours=1), ["BIOQ"], "", "GlobeNewswire", ""),
            NewsItem("BIOQ announces pricing of $150 million public offering", base + timedelta(hours=7), ["BIOQ"], "", "GlobeNewswire", ""),
            NewsItem("TGTQ agrees to be acquired by larger rival for $44 per share in cash", base - timedelta(minutes=30), ["TGTQ"], "", "Business Wire", ""),
            NewsItem("Semiconductor stocks rally as chip demand outlook improves", base + timedelta(hours=2), ["NVDQ", "AMDQ", "AVGQ", "SOXQ", "SMH"], "", "Benzinga", ""),
            NewsItem("ERNQ to report fourth quarter results", prev, ["ERNQ"], "", "Business Wire", ""),
        ]
        return [n for n in items if start <= n.created_at <= end and set(n.symbols) & set(symbols)]

    # fundamentals ------------------------------------------------------------
    def profile(self, symbol: str) -> Profile | None:
        sc = self.scen.get(symbol)
        if sc is None or sc.mcap_musd is None:
            return Profile(symbol=symbol)
        return Profile(symbol=symbol, name=f"{symbol} Demo Corp", market_cap_musd=sc.mcap_musd, industry=sc.industry)

    def earnings(self, start: date, end: date) -> list[EarningsEvent]:
        nxt = next(s.day for s in self.sessions if s.day > self.today)
        return [EarningsEvent("ERNQ", nxt.isoformat(), "bmo"), EarningsEvent("AMDQ", (nxt + timedelta(days=21)).isoformat(), "amc")]
