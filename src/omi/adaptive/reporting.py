"""Evaluation report: short Telegram text plus a detailed Excel workbook."""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ..notify.report import e
from ..storage import Store
from .evaluator import Evaluation, Finding

LABEL_MARK = {"worth investigating": "INVESTIGATE", "noise": "noise", "insufficient": "too little data"}


def _fmt(f: Finding) -> str:
    eff = f"IC {f.effect:+.3f}" if f.kind == "factor" else f"{f.effect:+.2f}%/day"
    return f"{f.name}: {eff}, t {f.t:+.1f}, {f.n_obs} obs / {f.n_days} days [{LABEL_MARK[f.label]}]"


def telegram_text(ev: Evaluation) -> str:
    h = ev.health
    out = [f"<b>OMI evaluation: strategy v{e(ev.strategy_version)}</b>", ""]
    new_span = f"{ev.period_start} to {ev.period_end}" if ev.n_sessions else "none"
    out.append(f"<b>New since the last report</b> ({e(new_span)}): {h['new_sessions']} sessions, "
               f"{h['new_observations']:,} observations, {h['new_scored']} scored, {h['new_candidates']} candidates.")
    if not ev.new_verdict_table.empty:
        parts = [f"{v}: excess {row['mean_excess']:+.2f}% (n {int(row['n'])})" for v, row in ev.new_verdict_table.iterrows()]
        out.append("  New sessions by verdict: " + e("; ".join(parts)))
    out.append(f"<b>History used for all statistics below</b> ({e(ev.history_start)} to {e(ev.period_end)}): "
               f"{h['history_sessions']} sessions, {h['history_observations']:,} observations, {h['history_scored']} scored, "
               f"{h['history_candidates']} candidates (cumulative, one scan per day, current version only).")
    out.append(f"Health: failed runs {h['failed_runs']}, outcomes pending {h['pending_outcomes']}, "
               f"gave up (missing data) {h['missing_data_outcomes']}, unverified news among scored {h['unverified_news_share']:.0%}, "
               f"AI spend this month ${h['ai_spend_month_usd']:.3f}.")
    out.append("")
    out.append("<b>Outcome measure:</b> next-day close-to-close, net of costs, minus SPY.")
    if not ev.score_terciles.empty:
        t = ev.score_terciles
        parts = [f"{k} {row['mean_excess']:+.2f}% (n {int(row['n'])})" for k, row in t.iterrows()]
        out.append("<b>Does the score rank stocks?</b> By score third within each day: " + e(", ".join(parts)))
    sc = next((f for f in ev.factors if f.name == "score"), None)
    if sc:
        out.append("  " + e(_fmt(sc)))
    if not ev.verdict_table.empty and "mean_excess" in ev.verdict_table:
        vt = ev.verdict_table
        parts = []
        for v, row in vt.iterrows():
            n = int(row["n"]) if "n" in row and pd.notna(row.get("n")) else 0
            net5 = f", sim net +0.5% plan {row['net_05']:+.2f}%" if "net_05" in row and pd.notna(row.get("net_05")) else ""
            parts.append(f"{v}: excess {row['mean_excess']:+.2f}%{net5}" + (f" (n {n})" if n else ""))
        out.append("<b>By verdict:</b> " + e("; ".join(parts)))
    out.append("")
    out.append("<b>Strongest factor signals</b> (daily rank correlation with the outcome, full history)")
    for f in ev.factors[:5]:
        out.append("  " + e(_fmt(f)))
    out.append("<b>Groups</b>")
    for f in ev.groups[:4]:
        out.append("  " + e(_fmt(f)) + (f" ({e(f.detail)})" if f.detail else ""))
    out.append("<b>Filters (did they reject better stocks?)</b>")
    for f in ev.filters[:4]:
        out.append("  " + e(_fmt(f)) + (f" ({e(f.detail)})" if f.detail else ""))
    out.append("")
    out.append(f"<b>Conclusion:</b> {e(ev.conclusion)}")
    for line in ev.investigate[:5]:
        out.append("  " + e(line))
    out.append("<i>Stage 2: the engine reports only. No setting was changed. Full tables in the attached workbook.</i>")
    return "\n".join(out)


def write_workbook(ev: Evaluation, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"omi_evaluation_{ev.period_end or 'empty'}.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame([{"strategy_version": ev.strategy_version,
                       "new_period_start": ev.period_start, "new_period_end": ev.period_end, "new_sessions": ev.n_sessions,
                       "history_start (statistics use all of this)": ev.history_start, "history_sessions": ev.n_history_sessions,
                       "conclusion": ev.conclusion, **ev.health}]).T.to_excel(xw, sheet_name="summary", header=False)
        for name, df in (("NEW_by_verdict", ev.new_verdict_table), ("NEW_filter_outcomes", ev.new_filter_table)):
            (df if not df.empty else pd.DataFrame({"note": ["no new sessions"]})).to_excel(xw, sheet_name=name)
        for name, items in (("ALL_factors", ev.factors), ("ALL_groups", ev.groups), ("ALL_filters", ev.filters)):
            pd.DataFrame([asdict(f) for f in items]).to_excel(xw, sheet_name=name, index=False)
        for name, df in (("ALL_by_verdict", ev.verdict_table), ("ALL_score_terciles", ev.score_terciles),
                         ("ALL_filter_outcomes", ev.filter_table), ("ALL_pct_buckets", ev.pct_table), ("ALL_regimes", ev.regime_table)):
            (df if not df.empty else pd.DataFrame({"note": ["no data yet"]})).to_excel(xw, sheet_name=name)
    return path


def record(store: Store, ev: Evaluation) -> None:
    store.save_evaluation({
        "created_at": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds"),
        "period_start": ev.period_start, "period_end": ev.period_end, "strategy_version": ev.strategy_version,
        "n_sessions": ev.n_sessions, "conclusion": ev.conclusion,
        "payload": json.dumps({"health": ev.health, "investigate": ev.investigate,
                               "factors": [asdict(f) for f in ev.factors], "groups": [asdict(f) for f in ev.groups],
                               "filters": [asdict(f) for f in ev.filters]}, default=float),
    })
