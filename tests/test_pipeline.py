"""End-to-end run on the synthetic market: scan -> follow-up -> outcomes -> weekly -> export."""
from datetime import datetime, time

import pytest

from omi.config import load_config
from omi.data.demo import DemoMarket
from omi.export import export_excel
from omi.notify import report
from omi.scan import persist, run_scan
from omi.storage import Store
from omi.timeutil import ET
from omi.tracking import run_followup, run_outcomes, weekly_stats

DAY = datetime(2026, 12, 4, 15, 40, tzinfo=ET)   # a Friday
NEXT = datetime(2026, 12, 7, tzinfo=ET).date()   # the Monday after


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("omi")
    cfg = load_config()
    cfg.export_dir = tmp
    store = Store(tmp / "t.sqlite")
    md = DemoMarket(DAY.date(), DAY)
    res = run_scan(cfg, md, md, store, DAY, "final")
    persist(store, res)
    run_id = store.start_run(res.run_date, "final")
    store.finish_run(run_id, "ok")
    return cfg, store, md, res


def verdicts(res):
    return {r["symbol"]: r for r in res.rows}


def test_scan_verdicts(world):
    cfg, store, md, res = world
    v = verdicts(res)
    assert v["NVDQ"]["verdict"] == "Candidate"
    assert v["ERNQ"]["verdict"] == "Avoid" and any("earnings" in x for x in v["ERNQ"]["vetoes"])
    assert v["BIOQ"]["verdict"] == "Avoid" and "dilution headline" in v["BIOQ"]["vetoes"]
    assert v["TGTQ"]["verdict"] == "Avoid"
    assert v["FADQ"]["momentum_type"] == "exhaustion"
    assert v["XYZQ"]["momentum_type"] == "late" and v["XYZQ"]["verdict"] != "Candidate"
    assert v["THNQ"]["verdict"] == "Avoid"
    assert "SOXQ" not in v            # leveraged ETF: no company profile
    assert "LOSQ" not in v and "MSFQ" not in v   # outside the 2-8% window
    assert sum(r["verdict"] == "Candidate" for r in res.rows) <= cfg["scoring"]["max_candidates"]
    assert all(0 <= r["score"] <= 100 for r in res.rows)


def test_correlated_names_flagged(world):
    _, _, _, res = world
    assert res.correlated
    v = verdicts(res)
    assert any("same bet" in c for c in v["AMDQ"]["cons"])


def test_report_text(world):
    cfg, _, _, res = world
    text = report.scan_report(res, cfg.raw)
    assert "NVDQ" in text and "TOP OPPORTUNITIES" in text
    assert chr(8212) not in text   # no em dashes in user-facing output


def test_followup_and_outcomes(world):
    cfg, store, md, res = world
    md.now = datetime.combine(NEXT, time(9, 10), tzinfo=ET)
    fr = run_followup(cfg, md, md, store, md.now)
    assert fr is not None and fr.run_date == "2026-12-04"
    assert fr.items and all(i.entry_close for i in fr.items)
    assert any(i.gap_pct is not None for i in fr.items)
    text = report.followup_report(fr, cfg.raw)
    assert "Morning check" in text

    md.now = datetime.combine(NEXT, time(17, 0), tzinfo=ET)
    done = run_outcomes(cfg, md, store, md.now)
    assert done == ["2026-12-04"]
    out = store.outcomes()
    assert len(out) >= 3
    assert set(out["result_05"]) <= {"target_gap", "stop_gap", "stop", "target", "close"}
    assert out["net_05"].notna().all() and (out["net_05"] < out["ret_05"]).all()
    assert out["rth_result_05"].notna().all()
    stats = weekly_stats(store)
    assert "Candidate" in stats.index
    assert "Weekly scorecard" in report.weekly_report(stats, "2026-11-30", cfg.raw)


def test_outcomes_wait_for_next_close(world):
    cfg, store, md, res = world
    s2 = Store(store.path.parent / "t2.sqlite")
    persist(s2, res)
    md.now = datetime.combine(NEXT, time(15, 0), tzinfo=ET)
    assert run_outcomes(cfg, md, s2, md.now) == []


def test_excel_export(world):
    cfg, store, _, res = world
    path = export_excel(store, cfg.export_dir, res.run_date)
    import openpyxl

    wb = openpyxl.load_workbook(path)
    assert {"latest_scan", "candidates", "outcomes", "runs"} <= set(wb.sheetnames)


def test_weekend_run_replays_last_session(tmp_path):
    cfg = load_config()
    store = Store(tmp_path / "w.sqlite")
    saturday = datetime(2026, 12, 5, 10, 0, tzinfo=ET)
    md = DemoMarket(DAY.date(), saturday)
    res = run_scan(cfg, md, md, store, saturday, "final")
    assert res is not None and res.run_date == "2026-12-04"
    assert any("replay" in n for n in res.notes)
    assert {r["symbol"] for r in res.rows if r["verdict"] == "Candidate"}
    assert run_scan(cfg, md, md, store, saturday, "early") is None



class _NoEarnings(DemoMarket):
    def earnings(self, start, end):
        return None   # calendar request failed


def test_unknown_earnings_blocks_candidates(tmp_path):
    cfg = load_config()
    md = _NoEarnings(DAY.date(), DAY)
    res = run_scan(cfg, md, md, Store(tmp_path / "e.sqlite"), DAY, "final")
    assert not [r for r in res.rows if r["verdict"] == "Candidate"]
    nvdq = {r["symbol"]: r for r in res.rows}["NVDQ"]
    assert nvdq["confidence"] == "Low" and "earnings_calendar" in nvdq["missing"]
    assert any("Earnings calendar unavailable" in n for n in res.notes)


def test_late_entrant_caught_by_live_prefilter(tmp_path):
    """Delayed snapshot shows NVDQ flat; the live IEX price shows it up 4%."""
    cfg = load_config()
    md = DemoMarket(DAY.date(), DAY)
    real = md.snapshots

    def stale(symbols):
        out = real(symbols)
        s = out["NVDQ"]
        s.price = s.prev_close   # 15-minute-old view: not moving yet
        return out

    md.snapshots = stale
    res = run_scan(cfg, md, md, Store(tmp_path / "l.sqlite"), DAY, "final")
    assert "NVDQ" in {r["symbol"] for r in res.rows}


def test_rows_record_spread_source_and_confidence(world):
    _, _, _, res = world
    for r in res.rows:
        assert r["spread_source"] in {"live_iex", "live_sip", "delayed_sip", "missing"}
        assert r["confidence"] in {"High", "Medium", "Low"}


def test_replay_uses_historical_spreads_and_daily_closes(tmp_path):
    cfg = load_config()
    saturday = datetime(2026, 12, 5, 10, 0, tzinfo=ET)
    md = DemoMarket(DAY.date(), saturday)
    real = md.snapshots

    def weekend_quotes(symbols):
        out = real(symbols)
        for s in out.values():          # wide after-hours quotes on a weekend
            if s.price:
                s.bid, s.ask = s.price * 0.98, s.price * 1.02
        return out

    md.snapshots = weekend_quotes
    res = run_scan(cfg, md, md, Store(tmp_path / "r.sqlite"), saturday, "final")
    v = {r["symbol"]: r for r in res.rows}
    assert v["NVDQ"]["spread_bps"] < 10 and v["NVDQ"]["spread_source"] == "delayed_sip"
    assert res.market.spy_pct is not None
