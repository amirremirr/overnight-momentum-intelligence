"""The closing scan: discover, analyse, score and store today's candidates."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .analysis import catalysts as cat_mod
from .analysis.classify import category, momentum_type
from .analysis.scoring import (
    MarketContext,
    assign_verdicts,
    build_scorecard,
    earnings_risk,
    upcoming_earnings,
)
from .analysis.technical import Features, compute_features, session_bars
from .adaptive.regime import classify_regime
from .adaptive.versioning import StrategyIdentity, identify
from .config import Config
from .data.models import Profile, Snapshot
from .storage import Store
from .timeutil import Calendar, Session, default_calendar_range, to_et

log = logging.getLogger(__name__)


@dataclass
class ScanResult:
    run_date: str
    mode: str
    session: Session
    next_session: Session | None
    now: datetime
    data_through: datetime | None
    market: MarketContext
    rows: list[dict]
    n_universe: int = 0
    n_prefiltered: int = 0
    n_scored: int = 0
    macro_events: list[str] = field(default_factory=list)
    earnings_watch: list[str] = field(default_factory=list)
    correlated: list[tuple[str, str, float]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    observations: dict = field(default_factory=dict)   # symbol -> funnel record (incl. rejected stocks)
    regime: str = "unknown"
    identity: StrategyIdentity | None = None


def sector_for(industry: str, mapping: dict[str, str]) -> str | None:
    ind = (industry or "").lower()
    for key, etf in mapping.items():
        if key in ind:
            return etf
    return None


def choose_spread(
    snap: Snapshot | None,
    live: Snapshot | None,
    now: datetime,
    max_age: timedelta,
    free_plan: bool,
    nbbo_median: float | None = None,
) -> tuple[float | None, str]:
    """Prefer the current quote. On the free plan the current quote is IEX's own
    book: IEX's bid can't be above the national best bid nor its ask below the
    national best offer, so its spread is an upper bound on the real (NBBO)
    spread. Only if no current quote exists do we fall back to the ~15-minute-old
    NBBO from the delayed snapshot."""
    if live is not None and live.spread_bps is not None and live.quote_time is not None and now - live.quote_time <= max_age:
        return live.spread_bps, ("live_iex" if free_plan else "live_sip")
    if nbbo_median is not None:
        return nbbo_median, "delayed_sip"
    if snap is not None and snap.spread_bps is not None:
        fresh = snap.quote_time is not None and now - snap.quote_time <= max_age
        return snap.spread_bps, ("live_sip" if (fresh and not free_plan) else "delayed_sip")
    return None, "missing"


def missing_inputs(
    f: Features,
    prof: Profile | None,
    earnings_known: bool,
    news_known: bool,
    live_price_used: bool,
    catalyst_relevance: str = "verified",
) -> list[str]:
    miss = []
    if catalyst_relevance == "unverified":
        miss.append("catalyst_verified")
    if not earnings_known:
        miss.append("earnings_calendar")
    if f.spread_bps is None:
        miss.append("spread")
    if f.rvol is None:
        miss.append("rvol")
    if f.gap_p90_pct is None:
        miss.append("gap_history")
    if prof is None or prof.market_cap_musd is None:
        miss.append("profile")
    if not news_known:
        miss.append("news")
    if not live_price_used:
        miss.append("live_price")
    return miss


def load_calendar(md, today) -> Calendar:
    start, end = default_calendar_range(today)
    return Calendar(md.calendar(start, end))


def get_profiles(symbols: list[str], fund, store: Store) -> dict[str, Profile]:
    out: dict[str, Profile] = {}
    for s in symbols:
        p = store.get_profile(s)
        if p is None and fund is not None:
            p = fund.profile(s)
            if p is not None:
                store.put_profile(p)
        if p is not None:
            out[s] = p
    return out


def market_context(md, cfg: Config, live: dict[str, Snapshot], snaps: dict[str, Snapshot]) -> MarketContext:
    m = MarketContext()

    def pct(sym: str) -> float | None:
        s = snaps.get(sym)
        if not s or not s.prev_close:
            return None
        price = s.price
        lv = live.get(sym)
        if lv and lv.price:
            price = lv.price
        return (price / s.prev_close - 1) * 100 if price else None

    m.spy_pct, m.qqq_pct, m.iwm_pct = pct("SPY"), pct("QQQ"), pct("IWM")
    m.vixy_pct, m.tlt_pct = pct("VIXY"), pct("TLT")
    for etf in sorted(set(cfg["sector_etfs"].values())):
        v = pct(etf)
        if v is not None:
            m.sector_pcts[etf] = round(v, 2)
    return m


def replay_market_context(md, cfg: Config, session: Session, syms: list[str]) -> MarketContext | None:
    """Session close vs previous close from daily bars (snapshots would include
    after-hours and weekend trades)."""
    bars = md.bars(syms, "1Day", session.open - timedelta(days=10), session.close + timedelta(hours=1))
    pcts: dict[str, float] = {}
    for sym, d in bars.items():
        d = d[d["t"].dt.date <= session.day]
        if len(d) >= 2 and d["t"].iloc[-1].date() == session.day:
            pcts[sym] = (float(d["c"].iloc[-1]) / float(d["c"].iloc[-2]) - 1) * 100
    if "SPY" not in pcts:
        return None
    m = MarketContext(
        spy_pct=pcts.get("SPY"), qqq_pct=pcts.get("QQQ"), iwm_pct=pcts.get("IWM"),
        vixy_pct=pcts.get("VIXY"), tlt_pct=pcts.get("TLT"),
    )
    for etf in sorted(set(cfg["sector_etfs"].values())):
        if etf in pcts:
            m.sector_pcts[etf] = round(pcts[etf], 2)
    return m


def macro_events_for(cfg: Config, day) -> list[str]:
    out = []
    for e in cfg.events:
        if str(e.get("date")) == day.isoformat() and e.get("impact", "high") == "high":
            out.append(f"{e.get('name')} {e.get('time_et', '')} ET".strip())
    return out


def correlations(features: dict[str, Features], symbols: list[str], threshold: float = 0.65) -> list[tuple[str, str, float]]:
    rets = {s: features[s].daily_returns for s in symbols if features[s].daily_returns is not None}
    keys = [k for k, v in rets.items() if len(v) >= 15]
    out = []
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            n = min(len(rets[a]), len(rets[b]))
            x, y = rets[a].tail(n).to_numpy(), rets[b].tail(n).to_numpy()
            if np.std(x) == 0 or np.std(y) == 0:
                continue
            r = float(np.corrcoef(x, y)[0, 1])
            if r >= threshold:
                out.append((a, b, round(r, 2)))
    return out


def make_checker(cfg: Config, store: Store):
    lc = cfg.get("llm_check") or {}
    if not lc.get("enabled") or not cfg.secrets.openai_key:
        return None
    from .data.llm import NewsChecker

    return NewsChecker(cfg.secrets.openai_key, lc, store)


def run_scan(cfg: Config, md, fund, store: Store, now: datetime, mode: str = "final", checker="auto") -> ScanResult | None:
    now = to_et(now)
    today = now.date()
    if checker == "auto":
        checker = make_checker(cfg, store)
    cal = load_calendar(md, today)
    session = cal.get(today)
    replay = False
    if session is None or now < session.open + timedelta(minutes=30):
        # Weekend, holiday or before the open: replay the last completed session.
        if mode != "final":
            log.info("no session in progress; nothing to scan")
            return None
        session = cal.previous(today)
        if session is None:
            return None
        replay = True
        today = session.day
        now = session.close + timedelta(minutes=1)
    prev = cal.previous(today)
    nxt = cal.next(today)
    f_cfg, u_cfg, d_cfg = cfg["filters"], cfg["universe"], cfg["data"]
    watch = [s.upper() for s in (u_cfg.get("watchlist") or [])]

    # 1. universe ------------------------------------------------------------
    universe: set[str] = set(watch)
    if u_cfg.get("scan_full_market", True):
        universe |= set(md.assets(u_cfg["exchanges"]))
    if u_cfg.get("include_movers", True):
        universe |= set(md.movers(50)) | set(md.most_actives(100))
    market_syms = list(cfg["market_symbols"]) + sorted(set(cfg["sector_etfs"].values()))
    log.info("universe: %d symbols", len(universe))

    # 2. snapshot pre-filter (cheap: one call per 200 symbols) ----------------
    snaps = md.snapshots(sorted(universe | set(market_syms)))
    # On the free plan the full-market snapshot is ~15 minutes old, so a stock that
    # moved into range in the last 15 minutes would be missed. A second, real-time
    # pass on IEX prices (vs the official previous close) catches those late entrants.
    live: dict[str, Snapshot] = {}
    if not replay:
        live = md.realtime_prices(sorted(universe | set(market_syms))) if cfg.free_plan else {}
    pre: list[tuple[str, float]] = []
    lo, hi = f_cfg["min_pct"] - 1.5, f_cfg["max_pct"] + 3.0
    o_cfg = cfg.get("observation") or {}
    obs: dict[str, dict] = {}

    def note(sym: str, **kw) -> None:
        obs.setdefault(sym, {"symbol": sym}).update(kw)

    for sym in universe:
        s = snaps.get(sym)
        if not s or not s.price or not s.prev_close:
            continue
        pcts = [s.pct or 0]
        lv = live.get(sym)
        live_pct = None
        if lv and lv.price and lv.price_time and (now - lv.price_time) <= timedelta(minutes=20):
            live_pct = (lv.price / s.prev_close - 1) * 100
            pcts.append(live_pct)
        dv = (s.day_volume or 0) * s.price
        in_range = any(lo <= p <= hi for p in pcts)
        reason = None
        if sym not in watch:
            if not in_range:
                reason = "pct_below_band" if max(pcts) < lo else "pct_above_band"
            elif s.price < f_cfg["min_price"] * 0.8:
                reason = "price_below_min"
            elif dv < f_cfg["min_today_dollar_volume"] * 0.3:
                reason = "low_dollar_volume_today"
        if reason is None:
            pre.append((sym, dv))
        in_band = (
            max(pcts) >= o_cfg.get("min_pct", 0.0) and min(pcts) <= o_cfg.get("max_pct", 20.0)
            and s.price >= o_cfg.get("min_price", 2.0) and dv >= o_cfg.get("min_dollar_volume", 2e6)
        )
        if in_band or reason is None:
            note(sym, stage="prefilter", reject_reason=reason, snap_price=s.price, snap_pct=_r(s.pct, 3),
                 live_pct=_r(live_pct, 3), snap_dollar_volume=round(dv), snap_spread_bps=_r(s.spread_bps, 1))
    pre.sort(key=lambda x: (x[0] not in watch, -x[1]))
    symbols = [s for s, _ in pre[: f_cfg["max_candidates_deep_dive"]]]
    for s_, _ in pre[f_cfg["max_candidates_deep_dive"]:]:
        note(s_, reject_reason="deep_dive_cap")
    log.info("pre-filter kept %d symbols", len(symbols))
    result = ScanResult(
        run_date=today.isoformat(), mode=mode, session=session, next_session=nxt, now=now,
        data_through=None, market=MarketContext(), rows=[], n_universe=len(universe), n_prefiltered=len(symbols),
    )
    result.observations = obs
    result.identity = identify(cfg.raw)
    if not replay and not cfg.free_plan:
        live = md.realtime_prices(sorted(set(symbols) | set(market_syms)))
    if replay:
        result.notes.append(f"Run outside market hours: replay of the {today:%a %d %b} session.")
    result.market = market_context(md, cfg, live, snaps)
    if replay:
        result.market = replay_market_context(md, cfg, session, market_syms) or result.market
    result.macro_events = macro_events_for(cfg, nxt.day) if nxt else []
    try:
        spy = md.bars(["SPY"], "1Day", now - timedelta(days=60), session.open - timedelta(minutes=1), adjustment="split").get("SPY")
        spy = spy[spy["t"].dt.date < today] if spy is not None else None
        result.regime = classify_regime(spy, result.market.spy_pct, result.market.vixy_pct)
    except Exception as exc:  # noqa: BLE001
        log.warning("regime classification failed: %s", exc)
    if not symbols:
        result.notes.append("No stocks passed the pre-filter today.")
        return result

    # 3. daily bars (prior sessions only) ------------------------------------
    d_start = now - timedelta(days=d_cfg["daily_lookback_days"])
    daily = md.bars(symbols, "1Day", d_start, session.open - timedelta(minutes=1), adjustment="split")
    daily = {k: v[v["t"].dt.date < today].reset_index(drop=True) for k, v in daily.items()}
    keep = []
    for s in symbols:
        d = daily.get(s)
        if d is None or len(d) < 15:
            note(s, stage="history", reject_reason="insufficient_history")
            continue
        adv = float((d["c"] * d["v"]).tail(20).mean())
        note(s, stage="history", adv20=round(adv))
        if s in watch or adv >= f_cfg["min_avg_dollar_volume"]:
            keep.append(s)
        else:
            note(s, reject_reason="low_avg_dollar_volume")
    symbols = keep

    # 4. intraday bars: today + N prior sessions for relative volume ----------
    hist_sessions = cal.last_n_before(today, d_cfg["rvol_lookback_sessions"])
    i_start = hist_sessions[0].open if hist_sessions else session.open
    intraday = md.bars(symbols, d_cfg["intraday_timeframe"], i_start, min(now, session.close))

    # 5. features -------------------------------------------------------------
    quote_age = timedelta(minutes=cfg["confidence"]["live_quote_max_age_minutes"])
    live_used: set[str] = set()
    # Historical NBBO spreads: in a replay the snapshot quote is an after-hours or
    # weekend quote, so measure 20 minutes before that session's close instead.
    nbbo: dict[str, float] = {}
    if replay:
        nbbo = md.spread_at(symbols, session.close - timedelta(minutes=20))
    elif cfg.free_plan:
        nbbo = md.spread_at(symbols, now - timedelta(minutes=cfg["data"]["sip_delay_minutes"]))
    feats: dict[str, Features] = {}
    for s in symbols:
        bars = intraday.get(s)
        if bars is None or bars.empty:
            note(s, stage="intraday", reject_reason="no_intraday_data")
            continue
        today_bars = session_bars(bars, session.open, session.close)
        hist = {h.open: session_bars(bars, h.open, h.close) for h in hist_sessions}
        prev_close = float(daily[s]["c"].iloc[-1])
        lv = live.get(s)
        live_price = None
        if lv and lv.price and lv.price_time and (now - lv.price_time) <= timedelta(minutes=20):
            live_price = lv.price
            live_used.add(s)
        snap = snaps.get(s)
        spread, source = choose_spread(snap, lv, now, quote_age, cfg.free_plan, nbbo.get(s))
        f = compute_features(s, today_bars, hist, daily[s], prev_close, live_price, spread, session.open, session.close)
        if f is None:
            note(s, stage="intraday", reject_reason="features_unavailable")
            continue
        f.spread_source = source
        if cfg.free_plan or replay:
            f.spread_delayed_bps = nbbo.get(s, snap.spread_bps if snap else None)
        note(s, stage="range", **feature_fields(f))
        if s in watch or f_cfg["min_pct"] <= f.pct <= f_cfg["max_pct"]:
            feats[s] = f
        else:
            note(s, reject_reason="pct_out_of_range")
    if feats:
        result.data_through = max(f.data_through for f in feats.values() if f.data_through)

    # 6. fundamentals, earnings, news ----------------------------------------
    profiles = get_profiles(sorted(feats), fund, store)
    if u_cfg.get("exclude_etfs", True) and fund is not None:
        for s in list(feats):
            p = profiles.get(s)
            if s not in watch and (p is None or p.market_cap_musd is None):
                feats.pop(s)
                note(s, stage="profile", reject_reason="no_company_profile")
    earnings = fund.earnings(today, today + timedelta(days=8)) if fund is not None else None
    earnings_known = earnings is not None
    if not earnings_known:
        result.notes.append("Earnings calendar unavailable: no stock can be a Candidate today.")
    try:
        news = md.news(sorted(feats), now - timedelta(days=d_cfg["news_lookback_days"]), now) if feats else []
        news_known = True
    except Exception as exc:  # noqa: BLE001
        log.warning("news fetch failed: %s", exc)
        news, news_known = [], False
        result.notes.append("News feed unavailable: catalysts could not be checked.")
    earnings = earnings or []
    fresh_since = prev.close if prev else session.open - timedelta(hours=17)

    # 7. score ----------------------------------------------------------------
    issuer_aliases = {k.upper(): v for k, v in (cfg.get("issuer_aliases") or {}).items()}
    details = {}

    def score_one(s: str, c) -> tuple:
        f, prof = feats[s], profiles.get(s)
        etf = sector_for(prof.industry if prof else "", cfg["sector_etfs"])
        sector_pct = result.market.sector_pcts.get(etf) if etf else None
        mtype = momentum_type(f, c)
        code = category(f, prof, c, sector_pct)
        e_risk = earnings_risk(s, earnings, today, nxt.day if nxt else None)
        e_soon = upcoming_earnings(s, earnings, nxt.day if nxt else today)
        missing = missing_inputs(f, prof, earnings_known, news_known, (s in live_used) or replay, c.relevance)
        card = build_scorecard(f, mtype, code, c, result.market, etf, e_risk, e_soon, result.macro_events, cfg.raw, missing)
        details[s] = (f, prof, c, etf, sector_pct, mtype, code)
        return card, mtype, e_risk, e_soon

    scored = {}
    for s in feats:
        prof = profiles.get(s)
        c = cat_mod.assess(s, news, fresh_since, prof.name if prof else "", issuer_aliases.get(s))
        scored[s] = score_one(s, c)

    # Optional language-model check, best-scored stocks first: the chosen headline
    # plus up to N-1 other fresh headlines per stock (fewer near the monthly budget).
    if checker is not None:
        per_stock, cap = checker.limits()
        items, by_stock = [], {}
        for s in sorted(scored, key=lambda s: -scored[s][0].overall):
            c = details[s][2]
            heads = ([c] if c.headline else []) + [n for n in c.fresh_items if n.headline != c.headline]
            company = profiles[s].name if profiles.get(s) else ""
            for i, h in enumerate(heads[:per_stock]):
                item = {"id": f"{s}|{i}", "symbol": s, "company": company, "headline": h.headline, "summary": h.summary}
                items.append(item)
                by_stock.setdefault(s, []).append(item)
        items = items[:cap]
        verdicts = checker.check(items)
        for s, its in by_stock.items():
            c = details[s][2]
            for it in its:
                v = verdicts.get(it["id"])
                if v is None:
                    continue
                if it["id"].endswith("|0") and it["headline"] == c.headline:
                    c = cat_mod.apply_llm(c, v.about_company, v.impact, v.event, v.reason, v.materiality)
                else:
                    c = cat_mod.apply_llm_secondary(c, it["headline"], v.about_company, v.impact, v.reason, v.materiality)
            if any(it["id"] in verdicts for it in its):
                scored[s] = score_one(s, c)
        if items and not verdicts:
            result.notes.append("AI news check unavailable this run; rules only.")
        elif checker.degraded:
            result.notes.append("AI news check in budget-saving mode (near the monthly cap).")

    cards = []
    for s, (card, mtype, e_risk, e_soon) in scored.items():
        cards.append((s, card, mtype))
        if e_soon and not e_risk:
            result.earnings_watch.append(f"{s} {e_soon}")
    assign_verdicts(cards, cfg.raw)
    result.n_scored = len(cards)

    for rank, (s, card, mtype) in enumerate(cards, start=1):
        f, prof, c, etf, sector_pct, mtype, code = details[s]
        result.rows.append({
            "run_date": result.run_date, "mode": mode, "symbol": s, "rank": rank,
            "verdict": card.verdict, "score": card.overall,
            "s_price": card.layers["price"], "s_volume": card.layers["volume"],
            "s_catalyst": card.layers["catalyst"], "s_market": card.layers["market"],
            "s_risk": card.layers["risk"], "s_execution": card.layers["execution"],
            "category": code, "momentum_type": mtype,
            "price": round(f.price, 4), "prev_close": f.prev_close, "pct": round(f.pct, 2),
            "rvol": _r(f.rvol), "vwap_dist_pct": _r(f.vwap_dist_pct), "close_location": _r(f.close_location),
            "rsi_daily": _r(f.rsi_daily, 1), "atr_pct": _r(f.atr_pct), "move_atr": _r(f.move_atr),
            "dollar_volume": round(f.projected_dollar_volume), "spread_bps": _r(f.spread_bps, 1),
            "gap_median_pct": _r(f.gap_median_pct), "gap_p90_pct": _r(f.gap_p90_pct),
            "market_cap_musd": prof.market_cap_musd if prof else None,
            "industry": prof.industry if prof else "", "sector_etf": etf, "sector_pct": sector_pct,
            "catalyst": c.category, "catalyst_fresh": c.fresh, "headline": c.headline,
            "headline_source": c.source, "headline_url": c.url,
            "headline_time": c.published.isoformat() if c.published else None,
            "headline_summary": (c.summary or "")[:400], "news_relevance": c.relevance,
            "llm_about": c.llm_about or None, "llm_impact": c.llm_impact or None,
            "llm_event": c.llm_event or None, "llm_reason": c.llm_reason or None,
            "llm_materiality": c.llm_materiality or None,
            "strategy_version": result.identity.version if result.identity else None, "regime": result.regime,
            "news_unverified": c.n_unverified + c.n_foreign,
            "spread_source": f.spread_source, "confidence": card.confidence, "missing": card.missing,
            "pros": card.pros, "cons": card.cons, "vetoes": card.vetoes,
            "data_through": f.data_through.isoformat() if f.data_through else None,
        })
    for r in result.rows:
        note(r["symbol"], stage="scored", verdict=r["verdict"], score=r["score"],
             reject_reason=("veto: " + "; ".join(r["vetoes"])) if r["vetoes"] else None,
             momentum_type=r["momentum_type"], category=r["category"], catalyst=r["catalyst"],
             market_cap_musd=r["market_cap_musd"])
    picks = [r["symbol"] for r in result.rows if r["verdict"] in ("Candidate", "Watch")]
    result.correlated = correlations({s: details[s][0] for s in picks}, picks)
    # A lower-ranked pick that moves with a higher-ranked one is the same bet: say so.
    rank_of = {r["symbol"]: r["rank"] for r in result.rows}
    by_sym = {r["symbol"]: r for r in result.rows}
    for a, b, rho in result.correlated:
        hi_, lo_ = (a, b) if rank_of[a] < rank_of[b] else (b, a)
        by_sym[lo_]["cons"].insert(0, f"moves with {hi_} (30d corr {rho:.2f}): same bet, not diversification")
    return result


def feature_fields(f: Features) -> dict:
    """Scan-time features kept for every analysed stock, scored or rejected."""
    return {
        "pct": _r(f.pct, 3), "rvol": _r(f.rvol), "vwap_dist_pct": _r(f.vwap_dist_pct),
        "close_location": _r(f.close_location), "rsi_daily": _r(f.rsi_daily, 1), "atr_pct": _r(f.atr_pct),
        "move_atr": _r(f.move_atr), "gap_p90_pct": _r(f.gap_p90_pct), "spread_bps": _r(f.spread_bps, 1),
    }


def _r(x, nd: int = 2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(float(x), nd)


def persist(store: Store, res: ScanResult, run_id: int | None = None) -> int:
    """Store a scan. `run_id` links observations to the run that produced them;
    without one (tests, ad-hoc use) a completed run record is created."""
    if run_id is None:
        run_id = store.start_run(res.run_date, res.mode)
        store.finish_run(run_id, "ok", run_date=res.run_date,
                         strategy_version=res.identity.version if res.identity else None, regime=res.regime)
    for r in res.rows:
        r["run_id"] = run_id
    store.save_candidates(res.run_date, res.mode, res.rows)
    version = res.identity.version if res.identity else None
    store.save_observations(run_id, [
        {**o, "run_date": res.run_date, "mode": res.mode, "strategy_version": version, "regime": res.regime}
        for o in res.observations.values()
    ])
    store.save_market(res.run_date, res.mode, {
        "spy": res.market.spy_pct, "qqq": res.market.qqq_pct, "iwm": res.market.iwm_pct,
        "vixy": res.market.vixy_pct, "tlt": res.market.tlt_pct, "sectors": res.market.sector_pcts,
        "tone": res.market.tone, "macro": res.macro_events, "regime": res.regime,
    })
    return run_id
