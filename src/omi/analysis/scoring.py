"""Six-layer scorecard (weights from the design document) plus vetoes.

Each layer returns a 1-5 score and short reasons. Positive reasons feed the
"Why" line, negative ones the "Risks" line. The overall score maps each layer
from 1-5 onto 0-100 and applies the configured weights. The score is a way to
organise judgment, not a validated prediction; outcome tracking measures it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from ..data.models import EarningsEvent, Profile
from .catalysts import CAUTION, NEGATIVE, NON_CATALYST, CatalystAssessment
from .technical import Features

LAYERS = ("price", "volume", "catalyst", "market", "risk", "execution")


def _clamp(x: float) -> float:
    return round(max(1.0, min(5.0, x)), 1)


@dataclass
class MarketContext:
    spy_pct: float | None = None
    qqq_pct: float | None = None
    iwm_pct: float | None = None
    vixy_pct: float | None = None
    tlt_pct: float | None = None
    sector_pcts: dict[str, float] = field(default_factory=dict)

    @property
    def tone(self) -> str:
        s = (self.spy_pct or 0) + (self.qqq_pct or 0)
        v = self.vixy_pct or 0
        if s >= 0.6 and v <= 3:
            return "Supportive"
        if s <= -0.8 or v >= 6:
            return "Hostile"
        return "Neutral"


@dataclass
class Scorecard:
    layers: dict[str, float]
    overall: float
    pros: list[str]
    cons: list[str]
    vetoes: list[str]
    verdict: str = "Pass"
    confidence: str = "High"           # High | Medium | Low (data coverage, not conviction)
    missing: list[str] = field(default_factory=list)


def score_price(f: Features, mtype: str) -> tuple[float, list, list]:
    pts, pros, cons = 3.0, [], []
    adj = {"gradual": 1.5, "news": 0.5, "mixed": 0.0, "late": -0.5, "exhaustion": -2.0}[mtype]
    pts += adj
    if mtype == "gradual":
        pros.append("steady intraday rise")
    if mtype == "late":
        cons.append("most of the gain came in the last hour")
    if mtype == "exhaustion":
        cons.append(f"gave back {f.retrace_from_high:.0%} of the day's high-water gain")
    if f.vwap_dist_pct is not None:
        if f.vwap_dist_pct > 0:
            pts += 0.5
            pros.append(f"{f.vwap_dist_pct:+.1f}% above VWAP")
        else:
            pts -= 1.0
            cons.append("trading below VWAP")
    if f.close_location is not None:
        if f.close_location >= 0.8:
            pts += 0.5
            pros.append("holding near the day's high")
        elif f.close_location < 0.5:
            pts -= 1.0
            cons.append("closing in the lower half of the day's range")
    if f.ret_60m is not None:
        if f.ret_60m > 0.1:
            pts += 0.25
        elif f.ret_60m < -0.5:
            pts -= 0.5
            cons.append(f"fading in the last hour ({f.ret_60m:+.1f}%)")
    if f.move_atr is not None and f.move_atr > 2.5:
        pts -= 0.5
        cons.append(f"stretched: move is {f.move_atr:.1f}x ATR")
    if f.above_20d_high:
        pts += 0.25
        pros.append("breaking above its 20-day high")
    # A late spike or an exhaustion pattern caps the layer however strong the rest looks.
    if mtype == "late":
        pts = min(pts, 3.0)
    elif mtype == "exhaustion":
        pts = min(pts, 2.0)
    return _clamp(pts), pros, cons


def score_volume(f: Features) -> tuple[float, list, list]:
    pros, cons = [], []
    r = f.rvol
    if r is None:
        pts = 2.0
        cons.append("relative volume unavailable")
    elif r < 1.0:
        pts = 1.5
        cons.append(f"below-normal volume (RVOL {r:.1f}x)")
    elif r < 1.5:
        pts = 2.5
    elif r < 2.5:
        pts = 4.0
        pros.append(f"RVOL {r:.1f}x")
    elif r < 5:
        pts = 4.5
        pros.append(f"strong participation (RVOL {r:.1f}x)")
    else:
        pts = 4.0
        cons.append(f"extreme RVOL {r:.1f}x can mean a crowded trade")
    dv = f.projected_dollar_volume
    if dv < 10e6:
        pts -= 1.5
        cons.append("thin dollar volume")
    elif dv < 25e6:
        pts -= 0.5
    elif dv > 100e6:
        pts += 0.5
    if f.spread_bps is not None:
        if f.spread_bps > 50:
            pts -= 1.0
        elif f.spread_bps > 25:
            pts -= 0.5
    return _clamp(pts), pros, cons


def score_catalyst(c: CatalystAssessment) -> tuple[float, list, list]:
    pros, cons = [], []
    if "dilution" in c.flags:
        cons.append("fresh share offering / dilution headline")
        return 1.0, pros, cons
    if c.category == "acquisition_target" and c.fresh:
        cons.append("acquisition target: price likely pinned to the deal price")
        return 1.5, pros, cons
    if c.relevance == "rejected":
        cons.append(f"AI check: headline is not about this company ({c.llm_reason})" if c.llm_reason else "AI check: headline is about another company")
        return 2.0, pros, cons
    if c.relevance == "unverified":
        cons.append("news found, but not confirmed to be about this company")
        return 2.0, pros, cons
    if not c.fresh:
        if c.n_recent:
            cons.append("no fresh news since the last close")
            return 2.5, pros, cons
        cons.append("no identifiable catalyst")
        return 2.0, pros, cons
    label = c.category.replace("_", " ")
    if c.polarity < 0:
        detail = f": {c.llm_reason}" if c.category == "ai_negative" and c.llm_reason else ""
        cons.append(f"fresh negative news ({label}{detail})")
        return 1.5, pros, cons
    if c.category in ("earnings_mixed", "mixed"):
        cons.append("fresh news is mixed (positive and negative in the same release)")
        return 2.5, pros, cons
    if c.category == "earnings_unclear":
        cons.append("results or guidance released, direction not clear from the headline: read it")
        return 2.5, pros, cons
    if c.category == "ai_positive":
        pros.append(f"AI read as positive: {c.llm_reason}" if c.llm_reason else "AI read as positive")
        cons.append("rules found no clear catalyst; positive reading rests on the AI check only")
        return 3.0, pros, cons
    if c.category == "disputed":
        cons.append(f"rules read this as negative, the AI check as positive ({c.llm_reason}): read it")
        return 2.0, pros, cons
    if c.category == "ai_neutral":
        cons.append(f"AI check: no clear price effect ({c.llm_reason})" if c.llm_reason else "AI check: no clear price effect")
        return 2.5, pros, cons
    if c.category == "pt_cut":
        cons.append("analyst price-target cut")
        return 2.0, pros, cons
    if c.category in NON_CATALYST:
        # an award, an insider sale, a price-target tweak with no direction: not a reason for the move
        if c.category == "insider_sale":
            cons.append("fresh insider share sale")
        cons.append("no identifiable catalyst")
        return 2.0, pros, cons
    pts = c.strength
    if c.polarity > 0:
        pros.append(f"fresh catalyst: {label}")
    conflicting = [x for x in c.flags if x in NEGATIVE or x in ("earnings_mixed", "mixed")]
    if conflicting and c.polarity > 0:
        pts = min(pts, 2.5)
        cons.append(f"conflicting fresh news ({', '.join(x.replace('_', ' ') for x in conflicting)})")
    for note in c.ai_notes:
        cons.append(note)
    if "speculative" in c.flags:
        pts -= 1
        cons.append("social-media / squeeze chatter")
    return _clamp(pts), pros, cons


def score_market(f: Features, m: MarketContext, sector_etf: str | None) -> tuple[float, list, list]:
    pts, pros, cons = 3.0, [], []
    broad = [x for x in (m.spy_pct, m.qqq_pct) if x is not None]
    if broad:
        b = sum(broad) / len(broad)
        if b > 0.3:
            pts += 0.5
        elif b < -0.5:
            pts -= 1.0
            cons.append(f"broad market down ({b:+.1f}%)")
    sp = m.sector_pcts.get(sector_etf) if sector_etf else None
    if sp is not None:
        if sp >= 0.75:
            pts += 1.0
            pros.append(f"sector {sector_etf} {sp:+.1f}%")
        elif sp < -0.5:
            pts -= 0.5
            cons.append(f"moving against its sector ({sector_etf} {sp:+.1f}%)")
    if m.spy_pct is not None and f.pct - m.spy_pct > 2:
        pts += 0.25
    if m.vixy_pct is not None and m.vixy_pct > 5:
        pts -= 0.5
        cons.append("volatility rising (VIXY up)")
    return _clamp(pts), pros, cons


def earnings_risk(symbol: str, events: list[EarningsEvent], today: date, next_day: date | None) -> str | None:
    """Return a description if earnings fall inside the overnight holding window."""
    for e in events:
        if e.symbol != symbol:
            continue
        if e.date == today.isoformat() and e.hour in ("amc", "", "dmh"):
            return "earnings after today's close" if e.hour == "amc" else "earnings today (time unconfirmed)"
        if next_day and e.date == next_day.isoformat():
            return "earnings before tomorrow's open" if e.hour == "bmo" else "earnings tomorrow"
    return None


def upcoming_earnings(symbol: str, events: list[EarningsEvent], after: date, within_days: int = 5) -> str | None:
    for e in events:
        if e.symbol == symbol and e.date > after.isoformat():
            d = date.fromisoformat(e.date)
            if (d - after).days <= within_days:
                return e.date
    return None


def score_risk(
    f: Features,
    c: CatalystAssessment,
    cat_code: str,
    earn_risk: str | None,
    earn_soon: str | None,
    macro: list[str],
    earnings_known: bool = True,
) -> tuple[float, list, list, list]:
    pts, pros, cons, vetoes = 5.0, [], [], []
    if not earnings_known:
        pts -= 1.5
        cons.append("earnings calendar unavailable: overnight earnings risk unknown")
    if earn_risk:
        pts = 1.0
        cons.append(earn_risk)
        vetoes.append(earn_risk)
    elif earn_soon:
        pts -= 1.0
        cons.append(f"earnings on {earn_soon}")
    if "dilution" in c.flags:
        pts -= 3.0
        vetoes.append("dilution headline")
    if any(x in c.flags for x in ("regulatory_negative", "guidance_cut", "earnings_miss", "analyst_downgrade", "ai_negative")):
        pts -= 1.0
    elif any(x in c.flags for x in ("earnings_mixed", "mixed")):
        pts -= 0.5
    for ev in macro:
        pts -= 1.0
        cons.append(f"macro event: {ev}")
    if f.rsi_daily is not None:
        if f.rsi_daily > 80:
            pts -= 1.0
            cons.append(f"daily RSI {f.rsi_daily:.0f} (overbought)")
        elif f.rsi_daily > 75:
            pts -= 0.5
    if f.move_atr is not None and f.move_atr > 3:
        pts -= 1.0
    if cat_code in ("B", "E"):
        pts -= 1.0
    if not cons and pts >= 4.5:
        pros.append("no scheduled event in the overnight window")
    return _clamp(pts), pros, cons, vetoes


def score_execution(f: Features, target_pct: float, max_spread_bps: float) -> tuple[float, list, list, list]:
    pros, cons, vetoes = [], [], []
    s = f.spread_bps
    if s is None:
        sp = 2.0
        cons.append("no spread data")
    elif s <= 10:
        sp = 5.0
    elif s <= 20:
        sp = 4.0
    elif s <= 40:
        sp = 3.0
    elif s <= 80:
        sp = 2.0
    else:
        sp = 1.0
    if s is not None and s > max_spread_bps:
        delayed = f.spread_delayed_bps
        if f.spread_source == "live_iex" and delayed is not None and delayed <= max_spread_bps:
            # IEX's own book overstates the real spread; the NBBO 15 min ago was fine.
            cons.append(f"spread uncertain: IEX quote {s:.0f} bps, NBBO ~15 min ago {delayed:.0f} bps")
        else:
            vetoes.append(f"spread {s:.0f} bps")
    if f.spread_source == "delayed_sip" and s is not None:
        cons.append("spread from a ~15-minute-old quote")
    if s is not None and s > 40:
        cons.append(f"wide spread ({s:.0f} bps) eats most of a {target_pct}% target")
    p90 = f.gap_p90_pct
    if p90 is None:
        gp = 2.0
        cons.append("no overnight-gap history")
    elif p90 <= 2:
        gp = 5.0
    elif p90 <= 3:
        gp = 4.0
    elif p90 <= 4.5:
        gp = 3.0
    elif p90 <= 6:
        gp = 2.0
    else:
        gp = 1.0
    if p90 is not None and p90 > 4.5:
        cons.append(f"overnight gaps are large (1 in 10 nights > {p90:.1f}%)")
    elif p90 is not None and p90 <= 2:
        pros.append("historically small overnight gaps")
    pts = (sp + gp) / 2
    if f.price < 5:
        pts -= 1
    return _clamp(pts), pros, cons, vetoes


def overall(layers: dict[str, float], weights: dict[str, float]) -> float:
    return round(sum(weights[k] * (layers[k] - 1) / 4 for k in LAYERS) * 100, 1)


def build_scorecard(
    f: Features,
    mtype: str,
    cat_code: str,
    c: CatalystAssessment,
    m: MarketContext,
    sector_etf: str | None,
    earn_risk: str | None,
    earn_soon: str | None,
    macro: list[str],
    cfg: dict,
    missing: list[str] | None = None,
) -> Scorecard:
    missing = list(missing or [])
    weights = cfg["scoring"]["weights"]
    filters = cfg["filters"]
    targets = cfg["trade_plan"]["targets_pct"]
    target_mid = sum(targets) / len(targets)
    pros, cons, vetoes = [], [], []
    layers = {}
    layers["price"], p, n = score_price(f, mtype)
    pros += p; cons += n
    layers["volume"], p, n = score_volume(f)
    pros += p; cons += n
    layers["catalyst"], p, n = score_catalyst(c)
    pros += p; cons += n
    layers["market"], p, n = score_market(f, m, sector_etf)
    pros += p; cons += n
    layers["risk"], p, n, v = score_risk(f, c, cat_code, earn_risk, earn_soon, macro, "earnings_calendar" not in missing)
    pros += p; cons += n; vetoes += v
    layers["execution"], p, n, v = score_execution(f, target_mid, filters["max_spread_bps"])
    pros += p; cons += n; vetoes += v

    if f.price < filters["min_price"]:
        vetoes.append(f"price below ${filters['min_price']:.0f}")
    if f.projected_dollar_volume < filters["min_today_dollar_volume"]:
        vetoes.append("insufficient dollar volume")
    if mtype == "exhaustion" and (f.retrace_from_high or 0) >= 0.6:
        vetoes.append("exhaustion spike")
    if c.fresh and c.category == "acquisition_target":
        vetoes.append("acquisition target (price pinned to deal)")
    card = Scorecard(layers=layers, overall=overall(layers, weights), pros=pros, cons=cons, vetoes=vetoes, missing=missing)
    card.confidence = confidence_label(missing, cfg.get("confidence", {}))
    return card


def confidence_label(missing: list[str], conf_cfg: dict) -> str:
    """Data coverage: Low if any critical input or 2+ important inputs are missing."""
    critical = set(conf_cfg.get("critical", ["earnings_calendar", "spread", "rvol"]))
    important = set(conf_cfg.get("important", ["gap_history", "profile", "news", "live_price"]))
    if any(m in critical for m in missing):
        return "Low"
    n_imp = sum(m in important for m in missing)
    if n_imp >= 2:
        return "Low"
    if n_imp == 1:
        return "Medium"
    return "High"


def assign_verdicts(cards: list[tuple[str, Scorecard, str]], cfg: dict) -> None:
    """cards: (symbol, scorecard, momentum_type), sorted by score desc in place."""
    sc = cfg["scoring"]
    cards.sort(key=lambda x: x[1].overall, reverse=True)
    n_cand = n_watch = 0
    for _, card, mtype in cards:
        if card.vetoes:
            card.verdict = "Avoid"
        elif card.overall >= sc["candidate_min"] and card.confidence == "Low" and n_watch < sc["max_watch"]:
            card.verdict = "Watch"
            card.cons.insert(0, "scored as a candidate but key data is missing (" + ", ".join(card.missing) + ")")
            n_watch += 1
        elif card.overall >= sc["candidate_min"] and mtype != "exhaustion" and n_cand < sc["max_candidates"]:
            card.verdict = "Candidate"
            n_cand += 1
        elif card.overall >= sc["watch_min"] and n_watch < sc["max_watch"]:
            card.verdict = "Watch"
            n_watch += 1
        else:
            card.verdict = "Pass"
