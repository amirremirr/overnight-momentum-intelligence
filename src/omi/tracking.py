"""Outcome tracking (did the picks work?) and the next-morning follow-up."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import pandas as pd

from .analysis import catalysts as cat_mod
from .analysis.technical import session_bars
from .config import Config
from .scan import load_calendar
from .storage import Store
from .timeutil import Calendar, to_et

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------- outcomes
def simulate(entry: float, bars: pd.DataFrame, target_pct: float, stop_pct: float) -> tuple[str, float]:
    """Enter at the scan day's official close, hold into the next session.

    Returns (result, return %). If a 5-minute bar touches both levels we assume
    the stop came first (conservative). Gaps through a level fill at the open.
    """
    tgt = entry * (1 + target_pct / 100)
    stp = entry * (1 - stop_pct / 100)
    if bars.empty:
        return "no_data", 0.0
    o = float(bars.iloc[0]["o"])
    if o >= tgt:
        return "target_at_open", (o / entry - 1) * 100
    if o <= stp:
        return "stop_at_open", (o / entry - 1) * 100
    for _, b in bars.iterrows():
        hit_t, hit_s = b["h"] >= tgt, b["l"] <= stp
        if hit_s:
            return "stop", -stop_pct
        if hit_t:
            return "target", target_pct
    return "close", (float(bars.iloc[-1]["c"]) / entry - 1) * 100


def run_outcomes(cfg: Config, md, store: Store, now: datetime) -> list[str]:
    """Evaluate every stored final-scan pick whose next session has finished."""
    now = to_et(now)
    cal = load_calendar(md, now.date())
    targets = cfg["trade_plan"]["targets_pct"]
    stop = cfg["trade_plan"]["stop_pct"]
    delay = timedelta(minutes=cfg["data"]["sip_delay_minutes"] if cfg.free_plan else 1)
    done = []
    for run_date in store.pending_outcome_dates():
        d = date.fromisoformat(run_date)
        sess = cal.get(d)
        nxt = cal.next(d)
        if sess is None or nxt is None or now < nxt.close + delay:
            continue
        rows = store.candidates(run_date, "final", ("Candidate", "Watch", "Avoid"))
        syms = [r["symbol"] for r in rows]
        daily = md.bars(syms, "1Day", sess.open - timedelta(days=3), nxt.close, adjustment="raw")
        intra = md.bars(syms, "5Min", nxt.open, nxt.close)
        for r in rows:
            s = r["symbol"]
            dd = daily.get(s)
            if dd is None or dd.empty:
                continue
            day_rows = dd[dd["t"].dt.date == d]
            if day_rows.empty:
                continue
            entry = float(day_rows.iloc[-1]["c"])
            nb = session_bars(intra.get(s, pd.DataFrame()), nxt.open, nxt.close)
            if nb.empty:
                continue
            res05, ret05 = simulate(entry, nb, targets[0], stop)
            res10, ret10 = simulate(entry, nb, targets[-1], stop)
            store.save_outcome({
                "run_date": run_date, "symbol": s, "verdict": r["verdict"], "score": r["score"],
                "entry_close": entry, "next_date": nxt.day.isoformat(),
                "next_open": float(nb.iloc[0]["o"]), "next_high": float(nb["h"].max()),
                "next_low": float(nb["l"].min()), "next_close": float(nb.iloc[-1]["c"]),
                "gap_pct": round((float(nb.iloc[0]["o"]) / entry - 1) * 100, 3),
                "max_up_pct": round((float(nb["h"].max()) / entry - 1) * 100, 3),
                "max_down_pct": round((float(nb["l"].min()) / entry - 1) * 100, 3),
                "close_to_close_pct": round((float(nb.iloc[-1]["c"]) / entry - 1) * 100, 3),
                "result_05": res05, "ret_05": round(ret05, 3),
                "result_10": res10, "ret_10": round(ret10, 3),
            })
        done.append(run_date)
    return done


def weekly_stats(store: Store, since: str | None = None) -> pd.DataFrame:
    df = store.outcomes(since)
    if df.empty:
        return df
    df["hit_05"] = df["result_05"].str.startswith("target")
    df["hit_10"] = df["result_10"].str.startswith("target")
    g = df.groupby("verdict").agg(
        n=("symbol", "count"),
        hit_05=("hit_05", "mean"),
        avg_ret_05=("ret_05", "mean"),
        hit_10=("hit_10", "mean"),
        avg_ret_10=("ret_10", "mean"),
        avg_gap=("gap_pct", "mean"),
        avg_c2c=("close_to_close_pct", "mean"),
        worst_low=("max_down_pct", "min"),
    )
    order = [v for v in ("Candidate", "Watch", "Avoid") if v in g.index]
    return g.loc[order]


# ----------------------------------------------------------------------- follow-up
@dataclass
class FollowupItem:
    symbol: str
    verdict: str
    score: float
    entry_close: float | None
    premarket: float | None
    premarket_time: datetime | None
    gap_pct: float | None
    status: str
    news: str = ""
    earnings_today: bool = False


@dataclass
class FollowupResult:
    run_date: str              # the scan date being followed up
    today: str
    items: list[FollowupItem] = field(default_factory=list)
    spy_gap: float | None = None
    qqq_gap: float | None = None
    previous_outcomes: list[dict] = field(default_factory=list)
    previous_run_date: str | None = None


def classify_gap(gap: float | None, targets: list[float], stop: float) -> str:
    if gap is None:
        return "No premarket trades yet"
    if gap >= targets[-1]:
        return f"Above +{targets[-1]}% level"
    if gap >= targets[0]:
        return f"Above +{targets[0]}% level"
    if gap >= 0:
        return "Small positive gap"
    if gap > -stop:
        return "Weak premarket"
    return f"Below -{stop}% level"


def run_followup(cfg: Config, md, fund, store: Store, now: datetime) -> FollowupResult | None:
    now = to_et(now)
    today = now.date()
    cal = load_calendar(md, today)
    if not cal.is_trading_day(today):
        return None
    run_date = store.last_final_date(before=today.isoformat())
    if run_date is None:
        return None
    rows = store.candidates(run_date, "final", ("Candidate", "Watch"))
    res = FollowupResult(run_date=run_date, today=today.isoformat())
    prev_run = store.last_final_date(before=run_date)
    if prev_run:
        res.previous_run_date = prev_run
        res.previous_outcomes = [o for o in store.outcomes_for(prev_run) if o["verdict"] in ("Candidate", "Watch")]
    syms = [r["symbol"] for r in rows]
    targets = cfg["trade_plan"]["targets_pct"]
    stop = cfg["trade_plan"]["stop_pct"]
    sess = cal.get(date.fromisoformat(run_date))
    live = md.realtime_prices(syms + ["SPY", "QQQ"])
    daily = md.bars(syms + ["SPY", "QQQ"], "1Day", sess.open - timedelta(days=3), sess.close + timedelta(hours=1), adjustment="raw")

    def close_of(sym: str) -> float | None:
        d = daily.get(sym)
        if d is None or d.empty:
            return None
        rows_ = d[d["t"].dt.date == sess.day]
        return float(rows_.iloc[-1]["c"]) if not rows_.empty else None

    def gap_of(sym: str) -> tuple[float | None, float | None, datetime | None]:
        c = close_of(sym)
        lv = live.get(sym)
        if not c or not lv or not lv.price or not lv.price_time or lv.price_time <= sess.close:
            return c, None, None
        return c, (lv.price / c - 1) * 100, lv.price_time

    _, res.spy_gap, _ = gap_of("SPY")
    _, res.qqq_gap, _ = gap_of("QQQ")
    news = md.news(syms, sess.close, now) if syms else []
    earnings = fund.earnings(today, today) if (fund is not None and syms) else []
    earn_today = {e.symbol for e in earnings if e.date == today.isoformat()}
    for r in rows:
        s = r["symbol"]
        c, gap, ptime = gap_of(s)
        lv = live.get(s)
        a = cat_mod.assess(s, news, sess.close)
        news_line = ""
        if a.fresh and a.headline:
            news_line = f"{a.headline} ({a.source}, {to_et(a.published).strftime('%H:%M ET')})"
        item = FollowupItem(
            symbol=s, verdict=r["verdict"], score=r["score"], entry_close=c,
            premarket=lv.price if (lv and gap is not None) else None, premarket_time=ptime,
            gap_pct=gap, status=classify_gap(gap, targets, stop), news=news_line,
            earnings_today=s in earn_today,
        )
        if "dilution" in a.flags:
            item.status += "; new dilution headline"
        res.items.append(item)
        store.save_followup({
            "run_date": run_date, "symbol": s, "checked_at": now.isoformat(),
            "premarket_price": item.premarket, "gap_pct": gap, "status": item.status, "note": news_line,
        })
    return res
