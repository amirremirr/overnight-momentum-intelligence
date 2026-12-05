"""Message formatting (Telegram-compatible HTML; reused for email)."""
from __future__ import annotations

import html
import json
from datetime import datetime

import pandas as pd

from ..analysis.classify import CATEGORY_LABELS, MOMENTUM_LABELS
from ..scan import ScanResult
from ..timeutil import ANKARA, fmt_et, to_et
from ..tracking import FollowupResult

DISCLAIMER = "Decision aid only, not trade advice. Scores are unvalidated until outcome tracking builds a record."


def e(x) -> str:
    return html.escape(str(x), quote=False)


def pct(x, nd: int = 1) -> str:
    return "n/a" if x is None else f"{x:+.{nd}f}%"


def _list(v) -> list:
    if isinstance(v, list):
        return v
    if not v:
        return []
    try:
        return json.loads(v)
    except (TypeError, ValueError):
        return [str(v)]


def _when(ts: datetime) -> str:
    et = to_et(ts)
    return f"{et.strftime('%H:%M')} ET / {et.astimezone(ANKARA).strftime('%H:%M')} Ankara"


def market_block(res: ScanResult) -> list[str]:
    m = res.market
    lines = [
        f"<b>Market: {e(m.tone)}</b>",
        f"SPY {pct(m.spy_pct, 2)} | QQQ {pct(m.qqq_pct, 2)} | IWM {pct(m.iwm_pct, 2)} | VIXY {pct(m.vixy_pct)} | TLT {pct(m.tlt_pct, 2)}",
    ]
    if m.sector_pcts:
        ranked = sorted(m.sector_pcts.items(), key=lambda kv: kv[1], reverse=True)
        top = ", ".join(f"{k} {v:+.1f}%" for k, v in ranked[:3])
        bottom = ", ".join(f"{k} {v:+.1f}%" for k, v in ranked[-2:])
        lines.append(f"Leading: {e(top)} | Lagging: {e(bottom)}")
    return lines


def stock_block(r: dict, idx: int, targets: list[float], stop: float, detail: bool = True) -> list[str]:
    mt = MOMENTUM_LABELS.get(r["momentum_type"], r["momentum_type"])
    cat = CATEGORY_LABELS.get(r["category"], r["category"])
    head = f"<b>{idx}. {e(r['symbol'])}  {r['score']:.0f}/100  {pct(r['pct'])}</b>  <i>{e(cat)} | {e(mt)}</i>"
    lines = [head]
    stats = []
    if r.get("rvol") is not None:
        stats.append(f"RVOL {r['rvol']:.1f}x")
    if r.get("vwap_dist_pct") is not None:
        stats.append(f"VWAP {pct(r['vwap_dist_pct'])}")
    if r.get("close_location") is not None:
        stats.append(f"range pos {r['close_location']:.2f}")
    if r.get("rsi_daily") is not None:
        stats.append(f"RSI(d) {r['rsi_daily']:.0f}")
    if r.get("atr_pct") is not None:
        stats.append(f"ATR {r['atr_pct']:.1f}%")
    if r.get("dollar_volume"):
        stats.append(f"${r['dollar_volume'] / 1e6:,.0f}M vol")
    if r.get("spread_bps") is not None:
        src = {"live_iex": "IEX now", "live_sip": "now", "delayed_sip": "15m old"}.get(r.get("spread_source") or "", "")
        stats.append(f"spread {r['spread_bps']:.0f}bp" + (f" ({src})" if src else ""))
    lines.append(" | ".join(stats))
    missing = _list(r.get("missing"))
    if r.get("confidence") and (r["confidence"] != "High" or missing):
        lines.append(f"Data confidence: {e(r['confidence'])} (missing: {e(', '.join(missing))})")
    if not detail:
        cons = _list(r.get("vetoes")) or _list(r.get("cons"))
        if cons:
            lines.append(f"Why not: {e('; '.join(cons[:2]))}")
        return lines
    pros = _list(r.get("pros"))
    cons = _list(r.get("cons"))
    if pros:
        lines.append(f"Why: {e('; '.join(pros[:4]))}")
    if r.get("headline"):
        t = ""
        if r.get("headline_time"):
            t = to_et(datetime.fromisoformat(r["headline_time"])).strftime("%b %d %H:%M ET")
        fresh = "" if r.get("catalyst_fresh") else " [older]"
        if r.get("catalyst") == "unverified":
            fresh = " [unverified: may be another company]"
        h = e(r["headline"][:160])
        if r.get("headline_url"):
            h = f'<a href="{e(r["headline_url"])}">{h}</a>'
        lines.append(f"News{fresh}: {h} ({e(r.get('headline_source') or '')}, {t})")
    if r.get("llm_impact"):
        about = "" if r.get("llm_about") == "yes" else f", about company: {r.get('llm_about')}"
        size = f", {r['llm_materiality']} materiality" if r.get("llm_materiality") else ""
        lines.append(f"AI check: {e(r['llm_impact'])}{e(size)}{e(about)} ({e(r.get('llm_reason') or '')})")
    if cons:
        lines.append(f"Risks: {e('; '.join(cons[:4]))}")
    p = r["price"]
    lv = " / ".join(f"+{t}% {p * (1 + t / 100):.2f}" for t in targets)
    gap = f" | typical overnight gap {r['gap_median_pct']:.1f}% (p90 {r['gap_p90_pct']:.1f}%)" if r.get("gap_p90_pct") is not None else ""
    lines.append(f"Levels from {p:.2f}: {lv} | -{stop}% {p * (1 - stop / 100):.2f}{gap}")
    layers = " ".join(f"{k[0].upper()}{r['s_' + k]:.0f}" for k in ("price", "volume", "catalyst", "market", "risk", "execution"))
    lines.append(f"<code>{layers}</code>")
    return lines


def scan_report(res: ScanResult, cfg: dict) -> str:
    targets = cfg["trade_plan"]["targets_pct"]
    stop = cfg["trade_plan"]["stop_pct"]
    title = "Closing scan" if res.mode == "final" else "Early momentum alert"
    if res.mode == "final" and res.now >= res.session.close:
        title = "Post-close scan"
    day = res.session.day.strftime("%a %d %b %Y")
    out = [f"<b>{title}: US market, {day}</b>"]
    thru = f", data through {fmt_et(res.data_through)}" if res.data_through else ""
    out.append(f"<i>Run {_when(res.now)}{thru}. {res.n_universe} scanned, {res.n_prefiltered} analysed, {res.n_scored} in range.</i>")
    out.append("")
    out += market_block(res)
    groups = {v: [r for r in res.rows if r["verdict"] == v] for v in ("Candidate", "Watch", "Avoid")}
    if res.mode != "final":
        groups["Watch"] = []
        groups["Avoid"] = []
    out.append("")
    if groups["Candidate"]:
        out.append("<b>TOP OPPORTUNITIES</b>")
        for i, r in enumerate(groups["Candidate"], 1):
            out += stock_block(r, i, targets, stop)
            out.append("")
    else:
        out.append("<b>No stock met the candidate threshold today.</b> Not every day needs a trade.")
        out.append("")
    if groups["Watch"]:
        out.append("<b>WATCH ONLY</b>")
        for i, r in enumerate(groups["Watch"], 1):
            out += stock_block(r, i, targets, stop, detail=False)
        out.append("")
    avoid = sorted(groups["Avoid"], key=lambda r: -(r.get("dollar_volume") or 0))[:4]
    if avoid:
        out.append("<b>AVOID (notable movers that failed a filter)</b>")
        for r in avoid:
            v = _list(r.get("vetoes"))
            out.append(f"{e(r['symbol'])} {pct(r['pct'])}: {e('; '.join(v[:2]))}")
        out.append("")
    if res.correlated:
        pairs = ", ".join(f"{a}/{b} ({rho:.2f})" for a, b, rho in res.correlated[:5])
        out.append(f"<b>Correlation:</b> {e(pairs)}. These move together; buying both is one bet, not two.")
    nxt = res.next_session
    if nxt:
        cal = [f"<b>Next session {nxt.day.strftime('%a %d %b')}</b>" + (f" (early close {nxt.close.strftime('%H:%M')} ET)" if nxt.early_close else "")]
        if res.macro_events:
            cal.append("Macro: " + e("; ".join(res.macro_events)))
        if res.earnings_watch:
            cal.append("Earnings soon: " + e(", ".join(res.earnings_watch[:8])))
        if len(cal) == 1:
            cal.append("No high-impact macro event on file (check config/events.yaml for CPI/jobs dates).")
        out += cal
    for n in res.notes:
        out.append(e(n))
    out.append("")
    out.append(f"<i>{DISCLAIMER}</i>")
    return "\n".join(out)


def followup_report(fr: FollowupResult, cfg: dict) -> str:
    out = [f"<b>Morning check: picks from {fr.run_date}</b>"]
    out.append(f"SPY premarket {pct(fr.spy_gap, 2)} | QQQ premarket {pct(fr.qqq_gap, 2)} (vs prior close, IEX trades)")
    out.append("")
    if not fr.items:
        out.append("No candidates or watch names were flagged in the last closing scan.")
    for it in fr.items:
        tag = "C" if it.verdict == "Candidate" else "W"
        px = f"{it.premarket:.2f}" if it.premarket else "n/a"
        line = f"[{tag}] <b>{e(it.symbol)}</b> close {it.entry_close or 0:.2f} -> {px} ({pct(it.gap_pct, 2)}): {e(it.status)}"
        out.append(line)
        if it.earnings_today:
            out.append("    earnings today")
        if it.news:
            out.append(f"    new: {e(it.news[:180])}")
        if it.ai_note:
            out.append(f"    {e(it.ai_note)}")
    if fr.previous_outcomes:
        out.append("")
        out.append(f"<b>Result of the {fr.previous_run_date} picks (next session)</b>")
        for o in fr.previous_outcomes:
            ph = f" ({o['phase_05'].replace('_', '-')})" if o.get("phase_05") and o.get("phase_05") != "regular" else ""
            out.append(
                f"{e(o['symbol'])} ({o['verdict'][0]}): gap {pct(o['gap_pct'], 2)}, high {pct(o['max_up_pct'], 2)}, "
                f"low {pct(o['max_down_pct'], 2)}, close {pct(o['close_to_close_pct'], 2)} | "
                f"+0.5%: {e(o['result_05'])}{e(ph)} net {pct(o.get('net_05'), 2)} | +1%: {e(o['result_10'])}"
            )
    out.append("")
    out.append("<i>Yesterday's signal is not today's signal. Recheck opening liquidity before acting.</i>")
    return "\n".join(out)


def weekly_report(stats: pd.DataFrame, since: str, cfg: dict) -> str:
    stop = cfg["trade_plan"]["stop_pct"]
    out = [f"<b>Weekly scorecard (outcomes since {since})</b>"]
    if stats.empty:
        out.append("No completed outcomes yet.")
        return "\n".join(out)
    out.append(
        f"Entry = scan-day close. Exit = target, -{stop}% stop, or next close. Window includes "
        "after-hours and premarket. Net = after spread, slippage and commission."
    )
    out.append("<pre>")
    out.append(f"{'':10}{'n':>4}{'hit.5':>7}{'net.5':>7}{'rth.5':>7}{'ext%':>6}{'hit1':>6}{'net1':>7}{'worst':>7}")
    for v, row in stats.iterrows():
        out.append(
            f"{v:10}{int(row['n']):>4}{row['hit_05']:>7.0%}{row['net_05']:>+7.2f}{row['rth_hit_05']:>7.0%}"
            f"{row['ext_exit_05']:>6.0%}{row['hit_10']:>6.0%}{row['net_10']:>+7.2f}{row['worst_low']:>+7.1f}"
        )
    out.append("</pre>")
    out.append(
        "<i>hit = target reached (full window), rth = regular session only, ext% = share of +0.5% exits "
        "that happened outside regular hours. If Candidates do not beat Watch and Avoid on net return "
        "over a few months, the scoring needs changing.</i>"
    )
    return "\n".join(out)
