"""Stage 2: performance evaluator. Reads stored observations and outcomes,
reports what appears to work, and changes nothing.

Statistical choices (deliberately conservative):
  * Outcome = next-session close-to-close return, net of estimated costs, minus
    SPY's return the same day ("excess"). Market-wide moves are not stock skill.
  * Days, not stocks, are the unit of evidence. Stocks scanned on the same day
    share one market shock, so 30 stocks from one day are closer to one data
    point than to 30. Factors use the daily cross-sectional rank correlation with
    the outcome (information coefficient, IC), averaged over days; groups use the
    daily difference between the group and everything else.
  * A finding is "worth investigating" only with enough observations AND enough
    distinct days, |t| above the threshold, and the same sign in the first and
    second half of the period. Everything else is "insufficient evidence" or
    "noise". The default conclusion is no change.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..storage import Store
from ..tracking import weekly_stats

FACTORS = [
    "score", "s_price", "s_volume", "s_catalyst", "s_market", "s_risk", "s_execution",
    "pct", "rvol", "vwap_dist_pct", "close_location", "rsi_daily", "atr_pct", "move_atr", "gap_p90_pct", "spread_bps",
]
GROUPINGS = ["verdict", "momentum_type", "category", "catalyst_class", "llm_impact", "confidence", "regime"]
PCT_BUCKETS = [0, 2, 4, 6, 8, 12, 20.01]

CATALYST_CLASS = {
    "earnings_beat": "earnings beat", "earnings_miss": "earnings miss/cut", "guidance_cut": "earnings miss/cut",
    "earnings_mixed": "mixed", "mixed": "mixed", "earnings_unclear": "results, unclear",
    "analyst_upgrade": "rating change", "analyst_downgrade": "rating change",
    "pt_raise": "price target", "pt_cut": "price target", "pt_adjusted": "price target",
    "contract": "business event", "regulatory_positive": "business event", "product": "business event",
    "acquirer_mna": "business event", "ai_positive": "AI-only positive",
    "none": "no news", "other_news": "no catalyst", "recognition": "no catalyst", "insider_sale": "no catalyst",
    "ai_neutral": "no catalyst", "unverified": "unverified/other co.", "sector_move": "no catalyst",
}


@dataclass
class Finding:
    kind: str          # factor | group | filter
    name: str
    effect: float      # mean IC (factor) or mean daily excess difference in % (group)
    t: float
    n_obs: int
    n_days: int
    first_half: float
    second_half: float
    label: str         # insufficient | noise | worth investigating
    detail: str = ""


@dataclass
class Evaluation:
    period_start: str          # first session NEW since the previous report
    period_end: str            # last session with outcomes
    strategy_version: str
    n_sessions: int            # new sessions in this report
    health: dict
    verdict_table: pd.DataFrame
    score_terciles: pd.DataFrame
    factors: list[Finding]
    groups: list[Finding]
    filters: list[Finding]
    filter_table: pd.DataFrame
    pct_table: pd.DataFrame
    regime_table: pd.DataFrame
    conclusion: str
    investigate: list[str] = field(default_factory=list)
    history_start: str = ""    # first session of the cumulative history used for statistics
    n_history_sessions: int = 0
    new_verdict_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    new_filter_table: pd.DataFrame = field(default_factory=pd.DataFrame)


# --------------------------------------------------------------------------- data
CANONICAL_RUNS = """
    SELECT o.run_date, MAX(o.run_id) AS run_id
    FROM observations o JOIN runs r ON r.id = o.run_id AND r.status = 'ok'
    WHERE o.mode = 'final' GROUP BY o.run_date
"""


def load_dataset(store: Store) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(universe, scored): every observation with an outcome; scored adds layer
    scores, catalyst/AI fields and the intraday strategy simulation.

    One scan per date counts: the latest successful final run of that date (reruns
    are preserved in the database but not double-counted)."""
    universe = store.query(f"""
        WITH canon AS ({CANONICAL_RUNS})
        SELECT o.*, x.gap_pct, x.mfe_pct, x.mae_pct, x.c2c_pct, x.net_c2c_pct, x.spy_c2c_pct, x.excess_c2c_pct
        FROM observations o
        JOIN canon ON canon.run_id = o.run_id
        JOIN obs_outcomes x ON x.run_id = o.run_id AND x.symbol = o.symbol
        WHERE x.status = 'ok' AND x.excess_c2c_pct IS NOT NULL
    """)
    # Same run on both sides: the scored rows come from the run whose observations are used.
    scored = store.query("""
        SELECT c.run_id, c.symbol, c.s_price, c.s_volume, c.s_catalyst, c.s_market, c.s_risk, c.s_execution,
               c.confidence, c.llm_impact, c.news_relevance,
               t.net_05, t.net_10, t.result_05, t.result_10, t.phase_05, t.ret_1030_pct
        FROM candidates c LEFT JOIN outcomes t ON t.run_id = c.run_id AND t.symbol = c.symbol
        WHERE c.mode = 'final'
    """)
    s = universe[universe["stage"] == "scored"].merge(scored, on=["run_id", "symbol"], how="left")
    s["catalyst_class"] = s["catalyst"].map(CATALYST_CLASS).fillna(s["catalyst"])
    return universe, s


# --------------------------------------------------------------------------- statistics
def _label(n_obs: int, n_days: int, t: float, h1: float, h2: float, cfg: dict) -> str:
    if n_obs < cfg.get("min_obs_for_evidence", 60) or n_days < cfg.get("min_days_for_evidence", 10):
        return "insufficient"
    if abs(t) < cfg.get("min_abs_t", 2.5) or np.isnan(h1) or np.isnan(h2) or np.sign(h1) != np.sign(h2):
        return "noise"
    return "worth investigating"


def _t(values: np.ndarray) -> float:
    v = values[~np.isnan(values)]
    if len(v) < 3 or np.std(v, ddof=1) == 0:
        return 0.0
    return float(np.mean(v) / (np.std(v, ddof=1) / np.sqrt(len(v))))


def _halves(daily: pd.Series) -> tuple[float, float]:
    daily = daily.dropna().sort_index()
    if len(daily) < 2:
        return float("nan"), float("nan")
    mid = len(daily) // 2
    return float(daily.iloc[:mid].mean()), float(daily.iloc[mid:].mean())


def factor_ic(df: pd.DataFrame, factor: str, outcome: str, cfg: dict) -> Finding | None:
    d = df[["run_date", factor, outcome]].dropna()
    if d.empty:
        return None
    ics = {}
    for day, g in d.groupby("run_date"):
        if len(g) >= 4 and g[factor].nunique() > 1 and g[outcome].nunique() > 1:
            ics[day] = g[factor].rank().corr(g[outcome].rank())
    ic = pd.Series(ics, dtype=float)
    h1, h2 = _halves(ic)
    t = _t(ic.to_numpy())
    mean_ic = float(ic.mean()) if len(ic) else float("nan")
    return Finding("factor", factor, mean_ic, t, len(d), len(ic), h1, h2, _label(len(d), len(ic), t, h1, h2, cfg))


def group_vs_rest(df: pd.DataFrame, col: str, value, outcome: str, cfg: dict, kind: str = "group") -> Finding | None:
    d = df[["run_date", col, outcome]].dropna(subset=[outcome])
    inside = d[col] == value
    if inside.sum() == 0:
        return None
    diffs = {}
    for day, g in d.groupby("run_date"):
        a, b = g.loc[g[col] == value, outcome], g.loc[g[col] != value, outcome]
        if len(a) and len(b):
            diffs[day] = a.mean() - b.mean()
    diff = pd.Series(diffs, dtype=float)
    h1, h2 = _halves(diff)
    t = _t(diff.to_numpy())
    n_obs = int(inside.sum())
    detail = f"mean {d.loc[inside, outcome].mean():+.2f}% vs rest {d.loc[~inside, outcome].mean():+.2f}%"
    return Finding(kind, f"{col} = {value}", float(diff.mean()) if len(diff) else float("nan"), t, n_obs,
                   len(diff), h1, h2, _label(n_obs, len(diff), t, h1, h2, cfg), detail)


def _table(df: pd.DataFrame, by: str | list, outcome: str = "excess_c2c_pct") -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    g = df.groupby(by, dropna=False)
    out = g.agg(n=("symbol", "count"), days=("run_date", "nunique"),
                mean_excess=(outcome, "mean"), median_excess=(outcome, "median"),
                hit_c2c=("c2c_pct", lambda x: float((x > 0.5).mean())),
                avg_mfe=("mfe_pct", "mean"), avg_mae=("mae_pct", "mean"), worst_mae=("mae_pct", "min"))
    return out.round(3)


# --------------------------------------------------------------------------- main
def evaluate(store: Store, review_cfg: dict, since: str | None = None) -> Evaluation:
    universe, scored = load_dataset(store)
    runs = store.query("SELECT run_date, mode, status, strategy_version FROM runs")
    final_ok = runs[(runs["mode"] == "final") & (runs["status"] == "ok")]
    version = final_ok["strategy_version"].dropna().iloc[-1] if final_ok["strategy_version"].notna().any() else "unknown"
    base = version.split("+")[0]
    # Learn only from the current strategy's rules (plus any "+modified" runs are excluded).
    universe = universe[universe["strategy_version"] == base] if base != "unknown" else universe
    scored = scored[scored["strategy_version"] == base] if base != "unknown" else scored
    dates = sorted(universe["run_date"].unique())
    period = [d for d in dates if since is None or d > since]
    new_u = universe[universe["run_date"].isin(period)]
    new_s = scored[scored["run_date"].isin(period)]
    missing = store.query("SELECT COUNT(*) n FROM obs_outcomes WHERE status = 'missing_data'")["n"].iloc[0]
    health = {
        "new_sessions": len(period),
        "new_observations": int(len(new_u)),
        "new_scored": int(len(new_s)),
        "new_candidates": int((new_s["verdict"] == "Candidate").sum()) if len(new_s) else 0,
        "history_sessions": len(dates),
        "history_observations": int(len(universe)),
        "history_scored": int(len(scored)),
        "history_candidates": int((scored["verdict"] == "Candidate").sum()) if len(scored) else 0,
        "failed_runs": int((runs["status"] == "error").sum()),
        "pending_outcomes": store.pending_observation_count(),
        "missing_data_outcomes": int(missing),
        "unverified_news_share": float((scored["news_relevance"].isin(["unverified", "rejected"])).mean()) if len(scored) else 0.0,
        "ai_spend_month_usd": round(store.llm_spend_this_month(), 4),
    }
    out = "excess_c2c_pct"
    factors = [f for f in (factor_ic(scored, c, out, review_cfg) for c in FACTORS if c in scored) if f]
    factors.sort(key=lambda f: -abs(f.t))
    groups = []
    for col in GROUPINGS:
        if col in scored:
            for v in scored[col].dropna().unique():
                g = group_vs_rest(scored, col, v, out, review_cfg)
                if g:
                    groups.append(g)
    groups.sort(key=lambda f: -abs(f.t))

    # Filters: compare each rejection reason with the stocks that were scored.
    u = universe.copy()
    u["filter_group"] = np.where(u["stage"] == "scored", "scored (passed filters)", u["reject_reason"].fillna("passed filters, not scored"))
    filters = []
    for v in u["filter_group"].unique():
        if v != "scored (passed filters)":
            g = group_vs_rest(u[u["filter_group"].isin([v, "scored (passed filters)"])], "filter_group", v, out, review_cfg, "filter")
            if g:
                filters.append(g)
    filters.sort(key=lambda f: -abs(f.t))
    filter_table = _table(u, "filter_group")
    u["pct_bucket"] = pd.cut(u["snap_pct"], PCT_BUCKETS, right=False).astype(str)
    pct_table = _table(u, "pct_bucket")

    vt = weekly_stats(store)
    if len(scored):
        ex = scored.groupby("verdict")["excess_c2c_pct"].mean().rename("mean_excess")
        vt = vt.join(ex, how="outer") if not vt.empty else ex.to_frame()
    terciles = pd.DataFrame()
    if len(scored) >= 9:
        sc = scored.dropna(subset=["score"]).copy()
        sc["score_third"] = sc.groupby("run_date")["score"].transform(
            lambda x: pd.qcut(x.rank(method="first"), 3, labels=["bottom", "middle", "top"]) if len(x) >= 3 else np.nan)
        terciles = _table(sc.dropna(subset=["score_third"]), "score_third")
    regime_table = _table(scored, ["regime", "verdict"]) if len(scored) else pd.DataFrame()

    worth = [f for f in factors + groups + filters if f.label == "worth investigating"]
    investigate = [f"{f.name} ({'IC' if f.kind == 'factor' else 'diff'} {f.effect:+.3f}, t {f.t:+.1f}, {f.n_days} days)" for f in worth]
    if not health["history_observations"]:
        conclusion = "No completed outcomes yet. No strategy change recommended."
    elif not worth:
        conclusion = "Insufficient evidence. No strategy change recommended."
    else:
        conclusion = (f"No change applied (observe-and-report stage). {len(worth)} finding(s) passed the evidence "
                      "bar and are worth testing as challengers once Stage 3 exists.")
    nv = _table(new_s, "verdict") if len(new_s) else pd.DataFrame()
    nu = new_u.copy()
    if len(nu):
        nu["filter_group"] = np.where(nu["stage"] == "scored", "scored (passed filters)", nu["reject_reason"].fillna("passed filters, not scored"))
    nf = _table(nu, "filter_group") if len(nu) else pd.DataFrame()
    return Evaluation(
        period_start=period[0] if period else "", period_end=dates[-1] if dates else "",
        history_start=dates[0] if dates else "", n_history_sessions=len(dates),
        new_verdict_table=nv, new_filter_table=nf,
        strategy_version=version, n_sessions=len(period), health=health, verdict_table=vt, score_terciles=terciles,
        factors=factors, groups=groups, filters=filters, filter_table=filter_table, pct_table=pct_table,
        regime_table=regime_table, conclusion=conclusion, investigate=investigate,
    )


def sessions_since_last_evaluation(store: Store) -> int:
    """New trading sessions with resolved outcomes (canonical scans only) since the last report."""
    last = store.last_evaluation_end()
    q = f"""WITH canon AS ({CANONICAL_RUNS})
            SELECT COUNT(DISTINCT canon.run_date) n FROM canon
            JOIN obs_outcomes x ON x.run_id = canon.run_id AND x.status = 'ok'""" + (" WHERE canon.run_date > ?" if last else "")
    df = store.query(q, (last,) if last else ())
    return int(df["n"].iloc[0]) if not df.empty else 0
