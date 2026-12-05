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
EXTENDED = ("after_hours", "premarket")


@dataclass
class SimResult:
    result: str            # target | target_gap | stop | stop_gap | close | no_data
    ret: float             # gross return %, before costs
    phase: str = ""        # after_hours | premarket | regular: when the exit happened
    exit_time: datetime | None = None


def bar_phase(ts: datetime, entry_session, next_session) -> str:
    ts = to_et(ts)
    if ts.date() == entry_session.day and ts >= entry_session.close:
        return "after_hours"
    if ts < next_session.open:
        return "premarket"
    return "regular"


def simulate(
    entry: float,
    bars: pd.DataFrame,
    target_pct: float,
    stop_pct: float,
    phase_of=None,
    min_ext_volume: float = 0,
) -> SimResult:
    """Enter at the scan day's close and hold until the next session's close.

    `bars` should cover the whole holding window: after-hours of the scan day,
    premarket of the next day and the next regular session. A bar that opens
    beyond a level fills at its open (gap-through). A bar that touches both
    levels counts as a stop (conservative). Extended-hours bars with volume
    below `min_ext_volume` shares are ignored as triggers: one odd print in a
    thin premarket is not a fill you could have relied on.
    """
    if bars is None or bars.empty:
        return SimResult("no_data", 0.0)
    phase_of = phase_of or (lambda t: "regular")
    tgt = entry * (1 + target_pct / 100)
    stp = entry * (1 - stop_pct / 100)
    for _, b in bars.iterrows():
        ph = phase_of(b["t"])
        if ph in EXTENDED and float(b.get("v", 0) or 0) < min_ext_volume:
            continue
        o = float(b["o"])
        if o <= stp:
            return SimResult("stop_gap", (o / entry - 1) * 100, ph, b["t"])
        if o >= tgt:
            return SimResult("target_gap", (o / entry - 1) * 100, ph, b["t"])
        if b["l"] <= stp:
            return SimResult("stop", -stop_pct, ph, b["t"])
        if b["h"] >= tgt:
            return SimResult("target", target_pct, ph, b["t"])
    last = bars.iloc[-1]
    return SimResult("close", (float(last["c"]) / entry - 1) * 100, phase_of(last["t"]), last["t"])


def trade_cost_pct(spread_bps: float | None, exit_phase: str, costs: dict) -> float:
    """Round-trip cost in %: half the spread in and out, slippage and commission
    on both sides. Exits in extended hours pay a wider spread."""
    s = spread_bps if spread_bps is not None else costs["default_spread_bps"]
    exit_mult = costs["extended_hours_spread_multiplier"] if exit_phase in EXTENDED else 1.0
    bps = s / 2 + s / 2 * exit_mult + 2 * costs["slippage_bps_per_side"] + 2 * costs["commission_bps_per_side"]
    return bps / 100


def run_outcomes(cfg: Config, md, store: Store, now: datetime) -> list[str]:
    """Evaluate every stored final-scan pick whose next session has finished."""
    now = to_et(now)
    cal = load_calendar(md, now.date())
    targets = cfg["trade_plan"]["targets_pct"]
    stop = cfg["trade_plan"]["stop_pct"]
    costs = cfg["costs"]
    min_ext_vol = cfg["trade_plan"].get("min_extended_bar_volume", 0)
    delay = timedelta(minutes=cfg["data"]["sip_delay_minutes"] if cfg.free_plan else 1)
    done = []
    by_date: dict[str, list[int]] = {}
    for run_id, run_date in store.pending_outcome_runs():
        by_date.setdefault(run_date, []).append(run_id)
    for run_date, run_ids in by_date.items():
        d = date.fromisoformat(run_date)
        sess = cal.get(d)
        nxt = cal.next(d)
        if sess is None or nxt is None or now < nxt.close + delay:
            continue
        # Every run of the date is simulated (audit trail); bars are fetched once per date.
        todo = [(rid, r) for rid in run_ids for r in store.candidates_without_outcome(rid, ("Candidate", "Watch", "Avoid"))]
        syms = sorted({r["symbol"] for _, r in todo})
        daily = md.bars(syms, "1Day", sess.open - timedelta(days=3), nxt.close, adjustment="raw")
        # Whole holding window: scan-day after-hours, next-day premarket, next regular session.
        intra = md.bars(syms, "5Min", sess.close, nxt.close)
        phase_of = lambda t: bar_phase(t, sess, nxt)  # noqa: E731
        give_up = now >= nxt.close + timedelta(days=int((cfg.get("review") or {}).get("outcome_grace_days", 3)))

        def missing(run_id: int, sym: str, what: str) -> None:
            # Retried on later runs; written as a terminal row only after the grace period.
            if give_up:
                store.save_outcome({"run_id": run_id, "run_date": run_date, "symbol": sym, "verdict": None, "score": None,
                                    "next_date": nxt.day.isoformat(), "result_05": "missing_data",
                                    "result_10": "missing_data", "phase_05": what})

        for run_id, r in todo:
            s = r["symbol"]
            dd = daily.get(s)
            day_rows = dd[dd["t"].dt.date == d] if dd is not None and not dd.empty else None
            if day_rows is None or day_rows.empty:
                missing(run_id, s, "no scan-day bar")
                continue
            entry = float(day_rows.iloc[-1]["c"])
            window = intra.get(s, pd.DataFrame())
            if window is None or window.empty:
                missing(run_id, s, "no intraday bars")
                continue
            window = window[(window["t"] >= sess.close) & (window["t"] < nxt.close)].reset_index(drop=True)
            rth = session_bars(window, nxt.open, nxt.close)
            if rth.empty:
                missing(run_id, s, "no next-session bars")
                continue
            ext = window[window["t"] < nxt.open]
            row = {
                "run_id": run_id, "run_date": run_date, "symbol": s, "verdict": r["verdict"], "score": r["score"],
                "entry_close": entry, "next_date": nxt.day.isoformat(),
                "next_open": float(rth.iloc[0]["o"]), "next_high": float(rth["h"].max()),
                "next_low": float(rth["l"].min()), "next_close": float(rth.iloc[-1]["c"]),
                "gap_pct": round((float(rth.iloc[0]["o"]) / entry - 1) * 100, 3),
                "max_up_pct": round((float(window["h"].max()) / entry - 1) * 100, 3),
                "max_down_pct": round((float(window["l"].min()) / entry - 1) * 100, 3),
                "ext_max_up_pct": round((float(ext["h"].max()) / entry - 1) * 100, 3) if not ext.empty else None,
                "ext_max_down_pct": round((float(ext["l"].min()) / entry - 1) * 100, 3) if not ext.empty else None,
                "close_to_close_pct": round((float(rth.iloc[-1]["c"]) / entry - 1) * 100, 3),
                "spread_bps_assumed": r.get("spread_bps") if r.get("spread_bps") is not None else costs["default_spread_bps"],
            }
            # fixed horizon: one hour into the next session (bar ending 10:30 ET)
            first_hour = rth[rth["t"] < nxt.open + timedelta(minutes=60)]
            row["ret_1030_pct"] = round((float(first_hour.iloc[-1]["c"]) / entry - 1) * 100, 3) if not first_hour.empty else None
            for tag, tp in (("05", targets[0]), ("10", targets[-1])):
                full = simulate(entry, window, tp, stop, phase_of, min_ext_vol)
                regular = simulate(entry, rth, tp, stop)
                cost = trade_cost_pct(r.get("spread_bps"), full.phase, costs)
                row[f"result_{tag}"] = full.result
                row[f"phase_{tag}"] = full.phase
                row[f"ret_{tag}"] = round(full.ret, 3)
                row[f"net_{tag}"] = round(full.ret - cost, 3)
                row[f"rth_result_{tag}"] = regular.result
                row[f"rth_ret_{tag}"] = round(regular.ret, 3)
            store.save_outcome(row)
        done.append(run_date)
    return done


def weekly_stats(store: Store, since: str | None = None) -> pd.DataFrame:
    """Per-verdict results. Hit rates and net returns use the full overnight
    window (after-hours + premarket + next session); rth_* columns use the
    regular session only, for comparison."""
    df = store.outcomes(since)
    if not df.empty:
        df = df[df["result_05"] != "missing_data"]
    if df.empty:
        return df
    hit = lambda col: df[col].fillna("").str.startswith("target")  # noqa: E731
    df["hit_05"] = hit("result_05")
    df["hit_10"] = hit("result_10")
    df["rth_hit_05"] = hit("rth_result_05")
    df["ext_exit_05"] = df["phase_05"].isin(EXTENDED)
    g = df.groupby("verdict").agg(
        n=("symbol", "count"),
        hit_05=("hit_05", "mean"),
        net_05=("net_05", "mean"),
        rth_hit_05=("rth_hit_05", "mean"),
        ext_exit_05=("ext_exit_05", "mean"),
        hit_10=("hit_10", "mean"),
        net_10=("net_10", "mean"),
        avg_gap=("gap_pct", "mean"),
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
    ai_note: str = ""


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


def run_followup(cfg: Config, md, fund, store: Store, now: datetime, checker="auto",
                 run_id: int | None = None) -> FollowupResult | None:
    now = to_et(now)
    today = now.date()
    cal = load_calendar(md, today)
    if not cal.is_trading_day(today):
        return None
    run_date = store.last_final_date(before=today.isoformat())
    if run_date is None:
        return None
    scan_run_id = store.canonical_run(run_date, "final")
    rows = store.candidates(run_date, "final", ("Candidate", "Watch"), run_id=scan_run_id)
    res = FollowupResult(run_date=run_date, today=today.isoformat())
    if run_id is None:   # tests / ad-hoc use: give this check its own run record
        run_id = store.start_run(today.isoformat(), "followup")
        store.finish_run(run_id, "ok")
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
    earnings = (fund.earnings(today, today) or []) if (fund is not None and syms) else []
    earn_today = {e.symbol for e in earnings if e.date == today.isoformat()}
    aliases = {k.upper(): v for k, v in (cfg.get("issuer_aliases") or {}).items()}
    if checker == "auto":
        from .scan import make_checker

        checker = make_checker(cfg, store)
    assessments = {}
    for r in rows:
        s = r["symbol"]
        prof = store.get_profile(s, max_age_days=3650)
        assessments[s] = (cat_mod.assess(s, news, sess.close, prof.name if prof else "", aliases.get(s)), prof)
    ai: dict[str, list] = {}
    if checker is not None and assessments:
        per_stock, _ = checker.limits()
        items = []
        for s, (a, prof) in assessments.items():
            for i, n in enumerate(a.fresh_items[:per_stock]):
                items.append({"id": f"{s}|{i}", "symbol": s, "company": prof.name if prof else "",
                              "headline": n.headline, "summary": n.summary})
        verdicts = checker.check(items)
        for it in items:
            v = verdicts.get(it["id"])
            if v and v.about_company == "yes":
                ai.setdefault(it["symbol"], []).append((it["headline"], v))
    for r in rows:
        s = r["symbol"]
        c, gap, ptime = gap_of(s)
        lv = live.get(s)
        a, prof = assessments[s]
        news_line = ""
        if a.fresh and a.headline:
            src = f"{a.source}, " if a.source else ""
            news_line = f"{a.headline} ({src}{to_et(a.published).strftime('%H:%M ET')})"
        item = FollowupItem(
            symbol=s, verdict=r["verdict"], score=r["score"], entry_close=c,
            premarket=lv.price if (lv and gap is not None) else None, premarket_time=ptime,
            gap_pct=gap, status=classify_gap(gap, targets, stop), news=news_line,
            earnings_today=s in earn_today,
        )
        if "dilution" in a.flags:
            item.status += "; new dilution headline"
        for headline, v in ai.get(s, []):
            if v.impact == "negative" and v.materiality != "low":
                item.status += f"; AI: negative overnight news ({v.reason})"
            elif v.impact in ("positive", "mixed") and v.materiality == "high":
                item.ai_note = f"AI: {v.impact} overnight news ({v.reason})"
        res.items.append(item)
        store.save_followup({
            "run_id": run_id, "scan_run_id": scan_run_id, "run_date": run_date, "symbol": s, "checked_at": now.isoformat(),
            "premarket_price": item.premarket, "gap_pct": gap, "status": item.status, "note": news_line,
        })
    return res
