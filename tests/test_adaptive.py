"""Stage 1-2 learning framework: versioning, regime, observations, outcomes, evaluator."""
from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd
import pytest
import yaml

from omi.adaptive.evaluator import evaluate, sessions_since_last_evaluation
from omi.adaptive.regime import classify_regime
from omi.adaptive.versioning import freeze, identify, settings_hash
from omi.config import load_config
from omi.storage import Store
from omi.timeutil import ET

DAY = datetime(2026, 12, 4, 15, 40, tzinfo=ET)
REVIEW = {"min_obs_for_evidence": 60, "min_days_for_evidence": 10, "min_abs_t": 2.5}


# ------------------------------------------------------------------ versioning
def test_version_label_detects_unversioned_edits(tmp_path):
    raw = load_config().raw
    freeze(raw, tmp_path)
    assert identify(raw, tmp_path).version == raw["strategy"]["version"]
    edited = {**raw, "filters": {**raw["filters"], "min_pct": 2.5}}
    assert identify(edited, tmp_path).version.endswith("+modified")
    # operational sections don't count as strategy
    assert settings_hash({**raw, "notify": {"telegram": False}}) == settings_hash(raw)
    with pytest.raises(FileExistsError):
        freeze(edited, tmp_path)


def test_repo_ships_frozen_v1():
    cfg = load_config()
    assert identify(cfg.raw).version == "1.0"


# ------------------------------------------------------------------ regime
def _spy(trend, vol, n=30):
    rng = np.random.default_rng(1)
    rets = trend / n + rng.normal(0, vol / np.sqrt(252), n)
    return pd.DataFrame({"c": 500 * np.exp(np.cumsum(rets))})


def test_regimes():
    assert classify_regime(_spy(0.15, 0.03), 0.3, -1) == "bullish"
    assert classify_regime(_spy(-0.15, 0.03), -0.3, 1) == "bearish"
    assert classify_regime(_spy(0.0, 0.03), 0.1, 0) == "sideways"
    assert classify_regime(_spy(0.0, 0.45), 0.1, 0) == "volatile"
    assert classify_regime(_spy(0.15, 0.03), -2.5, 9) == "volatile"
    assert classify_regime(None, 0, 0) == "unknown"


# ------------------------------------------------------------------ observations end to end (demo market)
def test_observations_include_rejected_and_get_outcomes(tmp_path):
    from omi.adaptive.observer import run_observation_outcomes
    from omi.data.demo import DemoMarket
    from omi.scan import persist, run_scan

    cfg = load_config()
    store = Store(tmp_path / "o.sqlite")
    md = DemoMarket(DAY.date(), DAY)
    res = run_scan(cfg, md, md, store, DAY, "final", checker=None)
    persist(store, res)
    obs = {o["symbol"]: o for o in store.observations_for(res.run_date)}
    assert obs["SOXQ"]["reject_reason"] == "no_company_profile"          # ETF: rejected, still observed
    assert obs["MSFQ"]["reject_reason"] == "pct_below_band"              # +0.4%: below the range, still observed
    assert obs["NVDQ"]["stage"] == "scored" and obs["NVDQ"]["verdict"] == "Candidate"
    assert obs["ERNQ"]["reject_reason"].startswith("veto: earnings")
    assert all(o["strategy_version"] == "1.0" and o["regime"] for o in obs.values())
    assert obs["NVDQ"]["rvol"] is not None                                # scan-time features kept

    md.now = datetime.combine(date(2026, 12, 7), time(17, 0), tzinfo=ET)
    assert run_observation_outcomes(cfg, md, store, md.now) == [res.run_date]
    out = store.query("SELECT * FROM obs_outcomes")
    assert {"SOXQ", "MSFQ", "NVDQ"} <= set(out["symbol"])
    r = out.set_index("symbol").loc["NVDQ"]
    assert r["mae_pct"] <= r["c2c_pct"] <= r["mfe_pct"]
    assert r["net_c2c_pct"] < r["c2c_pct"]
    assert r["excess_c2c_pct"] == pytest.approx(r["net_c2c_pct"] - r["spy_c2c_pct"], abs=1e-3)


def test_outcomes_not_computed_before_next_close(tmp_path):
    from omi.adaptive.observer import run_observation_outcomes
    from omi.data.demo import DemoMarket
    from omi.scan import persist, run_scan

    cfg = load_config()
    store = Store(tmp_path / "o2.sqlite")
    md = DemoMarket(DAY.date(), DAY)
    persist(store, run_scan(cfg, md, md, store, DAY, "final", checker=None))
    md.now = datetime.combine(date(2026, 12, 7), time(12, 0), tzinfo=ET)
    assert run_observation_outcomes(cfg, md, store, md.now) == []


# ------------------------------------------------------------------ evaluator on planted data
def _synthetic_store(path, n_days, effect, seed=0):
    """n_days sessions x 30 scored stocks + 40 rejected. Excess return depends on
    rvol by `effect`; 'atr_pct' is pure noise; rejected 'pct_above_band' stocks are
    slightly better than scored ones."""
    rng = np.random.default_rng(seed)
    store = Store(path)
    days = pd.bdate_range("2026-09-01", periods=n_days)
    obs_rows, out_rows, cand_rows = [], [], []
    with store.conn() as c:
        for d in days:
            ds = d.date().isoformat()
            c.execute("INSERT INTO runs(run_date, mode, started_at, status, strategy_version) VALUES (?,?,?,?,?)",
                      (ds, "final", ds, "ok", "1.0"))
    for d in days:
        ds = d.date().isoformat()
        market = rng.normal(0, 1)            # shared daily shock
        for i in range(70):
            scored = i < 30
            sym = f"S{i}"
            rvol = rng.uniform(0.8, 4)
            atr = rng.uniform(1, 6)
            noise = rng.normal(0, 1.2)
            excess = effect * (rvol - 2.4) + noise + (0.3 if not scored and i >= 60 else 0)
            obs_rows.append({
                "run_date": ds, "mode": "final", "symbol": sym, "strategy_version": "1.0", "regime": "bullish",
                "stage": "scored" if scored else "prefilter",
                "reject_reason": None if scored else ("pct_above_band" if i >= 60 else "low_dollar_volume_today"),
                "verdict": ("Candidate" if i < 3 else "Watch" if i < 8 else "Pass") if scored else None,
                "score": 50 + 10 * rvol + rng.normal(0, 5) if scored else None,
                "snap_pct": rng.uniform(2, 8) if scored else (rng.uniform(11, 18) if i >= 60 else rng.uniform(2, 8)),
                "rvol": rvol if scored else None, "atr_pct": atr if scored else None,
                "momentum_type": rng.choice(["gradual", "news", "mixed"]) if scored else None,
                "category": "A" if scored else None, "catalyst": "earnings_beat" if scored and i % 4 == 0 else "none",
            })
            c2c = excess + market
            out_rows.append({"run_date": ds, "symbol": sym, "entry_close": 100, "next_date": ds, "next_open": 100,
                             "next_high": 101, "next_low": 99, "next_close": 100, "gap_pct": 0.1,
                             "mfe_pct": max(c2c, 0) + 0.5, "mae_pct": min(c2c, 0) - 0.5, "c2c_pct": c2c,
                             "net_c2c_pct": c2c - 0.2, "spy_c2c_pct": market, "excess_c2c_pct": excess - 0.2})
            if scored:
                cand_rows.append({"run_date": ds, "mode": "final", "symbol": sym, "rank": i + 1,
                                  "verdict": obs_rows[-1]["verdict"], "score": obs_rows[-1]["score"],
                                  "s_price": 3, "s_volume": 3, "s_catalyst": 3, "s_market": 3, "s_risk": 3, "s_execution": 3,
                                  "confidence": "High", "news_relevance": "verified"})
    store.save_obs_outcomes(out_rows)
    for d in days:
        ds = d.date().isoformat()
        store.save_observations(ds, "final", [r for r in obs_rows if r["run_date"] == ds])
        store.save_candidates(ds, "final", [r for r in cand_rows if r["run_date"] == ds])
    return store


def test_evaluator_finds_planted_effect_and_ignores_noise(tmp_path):
    store = _synthetic_store(tmp_path / "e.sqlite", n_days=25, effect=0.5)
    ev = evaluate(store, REVIEW)
    f = {x.name: x for x in ev.factors}
    assert f["rvol"].label == "worth investigating" and f["rvol"].effect > 0.2
    assert f["atr_pct"].label == "noise"
    assert any("rvol" in s for s in ev.investigate)
    assert "No change applied" in ev.conclusion
    assert ev.health["observations"] == 25 * 70 and ev.health["scored"] == 25 * 30
    assert not ev.filter_table.empty and not ev.pct_table.empty
    assert list(ev.score_terciles.index) == ["bottom", "middle", "top"]


def test_evaluator_says_insufficient_with_few_days(tmp_path):
    store = _synthetic_store(tmp_path / "e2.sqlite", n_days=6, effect=0.5)
    ev = evaluate(store, REVIEW)
    assert all(x.label == "insufficient" for x in ev.factors + ev.groups + ev.filters)
    assert ev.conclusion.startswith("Insufficient evidence. No strategy change recommended.")


def test_evaluator_finds_nothing_when_there_is_nothing(tmp_path):
    store = _synthetic_store(tmp_path / "e3.sqlite", n_days=25, effect=0.0, seed=3)
    ev = evaluate(store, REVIEW)
    assert not [x for x in ev.factors if x.label == "worth investigating"]


def test_report_and_schedule(tmp_path):
    from omi.adaptive import reporting

    store = _synthetic_store(tmp_path / "e4.sqlite", n_days=12, effect=0.5)
    assert sessions_since_last_evaluation(store) == 12
    ev = evaluate(store, REVIEW)
    text = reporting.telegram_text(ev)
    assert "No setting was changed" in text and chr(8212) not in text
    path = reporting.write_workbook(ev, tmp_path)
    import openpyxl

    assert {"summary", "factors", "filters", "filter_outcomes"} <= set(openpyxl.load_workbook(path).sheetnames)
    reporting.record(store, ev)
    assert sessions_since_last_evaluation(store) == 0
