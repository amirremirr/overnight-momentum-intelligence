"""Every run-level table keeps every run: candidates, intraday outcomes, market,
follow-ups, observations. Readers that want 'the' result of a day use the latest
successful run, so nothing is double-counted."""
import copy
from datetime import date, datetime, time

import pytest

from omi.config import load_config
from omi.data.demo import DemoMarket
from omi.scan import persist, run_scan
from omi.storage import Store
from omi.timeutil import ET
from omi.tracking import run_followup, run_outcomes, weekly_stats

DAY = datetime(2026, 12, 4, 15, 40, tzinfo=ET)
MONDAY_EVENING = datetime.combine(date(2026, 12, 7), time(17, 0), tzinfo=ET)


def scan(store, md, cfg):
    res = run_scan(cfg, md, md, store, DAY, "final", checker=None)
    return res, persist(store, res)


def test_two_configurations_same_day_are_both_kept(tmp_path):
    store = Store(tmp_path / "a.sqlite")
    md = DemoMarket(DAY.date(), DAY)
    cfg_a = load_config()
    cfg_b = load_config()
    cfg_b.raw = copy.deepcopy(cfg_b.raw)
    cfg_b.raw["scoring"]["candidate_min"] = 95          # a stricter challenger
    res_a, run_a = scan(store, md, cfg_a)
    res_b, run_b = scan(store, md, cfg_b)
    a = {r["symbol"]: r["verdict"] for r in store.candidates(res_a.run_date, run_id=run_a)}
    b = {r["symbol"]: r["verdict"] for r in store.candidates(res_b.run_date, run_id=run_b)}
    assert a.keys() == b.keys()
    assert "Candidate" in a.values() and "Candidate" not in b.values()   # same day, different rules, both stored
    # the default reader returns the latest run
    assert {r["run_id"] for r in store.candidates(res_a.run_date)} == {run_b}
    assert store.query("SELECT COUNT(*) n FROM market")["n"].iloc[0] == 2


def test_intraday_outcomes_per_run_and_counted_once(tmp_path):
    cfg = load_config()
    store = Store(tmp_path / "b.sqlite")
    md = DemoMarket(DAY.date(), DAY)
    _, first = scan(store, md, cfg)
    _, second = scan(store, md, cfg)
    md.now = MONDAY_EVENING
    run_outcomes(cfg, md, store, md.now)
    all_rows = store.outcomes(all_runs=True)
    assert set(all_rows["run_id"]) == {first, second}                    # both runs simulated
    canon = store.outcomes()
    assert set(canon["run_id"]) == {second}                               # statistics use one run per date
    n_per_run = len(all_rows) // 2
    assert weekly_stats(store)["n"].sum() == n_per_run
    assert store.pending_outcome_runs() == []


def test_followup_records_its_own_run_and_the_scan_it_checked(tmp_path):
    cfg = load_config()
    store = Store(tmp_path / "c.sqlite")
    md = DemoMarket(DAY.date(), DAY)
    _, first = scan(store, md, cfg)
    _, second = scan(store, md, cfg)
    md.now = datetime.combine(date(2026, 12, 7), time(9, 10), tzinfo=ET)
    run_followup(cfg, md, md, store, md.now, checker=None)
    run_followup(cfg, md, md, store, md.now, checker=None)               # a forced re-check
    f = store.query("SELECT run_id, scan_run_id FROM followups")
    assert set(f["scan_run_id"]) == {second}
    assert f["run_id"].nunique() == 2                                     # both checks preserved


def test_old_database_rekeys_all_run_tables(tmp_path):
    import sqlite3

    p = tmp_path / "old.sqlite"
    con = sqlite3.connect(p)
    con.executescript("""
        CREATE TABLE runs (id INTEGER PRIMARY KEY AUTOINCREMENT, run_date TEXT, mode TEXT, started_at TEXT, status TEXT);
        INSERT INTO runs(run_date, mode, started_at, status) VALUES
            ('2026-12-03','final','t','ok'), ('2026-12-04','final','t','ok'), ('2026-12-04','final','t','ok'),
            ('2026-12-07','followup','t','ok');
        CREATE TABLE candidates (run_date TEXT, mode TEXT, symbol TEXT, verdict TEXT, run_id INTEGER, PRIMARY KEY (run_date, mode, symbol));
        INSERT INTO candidates VALUES ('2026-12-04','final','AAA','Candidate', NULL), ('2026-12-04','final','BBB','Watch', 3),
                                      ('2026-11-01','final','AAA','Pass', NULL), ('2026-11-02','final','AAA','Pass', NULL);
        CREATE TABLE outcomes (run_date TEXT, symbol TEXT, result_05 TEXT, PRIMARY KEY (run_date, symbol));
        INSERT INTO outcomes VALUES ('2026-12-03','AAA','target');
        CREATE TABLE market (run_date TEXT, mode TEXT, payload TEXT, PRIMARY KEY (run_date, mode));
        INSERT INTO market VALUES ('2026-12-04','final','{}');
        CREATE TABLE followups (run_date TEXT, symbol TEXT, status TEXT, PRIMARY KEY (run_date, symbol));
        INSERT INTO followups VALUES ('2026-12-04','AAA','ok');
    """)
    con.commit()
    con.close()
    store = Store(p)
    cand = store.query("SELECT run_id, run_date, symbol FROM candidates ORDER BY run_date, symbol")
    dec4 = cand[cand["run_date"] == "2026-12-04"].set_index("symbol")["run_id"]
    assert dec4["AAA"] == 3 and dec4["BBB"] == 3                         # latest ok run of the date
    orphans = cand[cand["run_date"] < "2026-12"]["run_id"]
    assert (orphans < 0).all() and orphans.nunique() == 2                # no matching run: unique, never colliding
    assert store.query("SELECT run_id FROM outcomes")["run_id"].iloc[0] == 1
    assert store.query("SELECT run_id FROM market")["run_id"].iloc[0] == 3
    f = store.query("SELECT run_id, scan_run_id FROM followups").iloc[0]
    assert f["run_id"] == 4 and f["scan_run_id"] == 3
    # and the upgraded tables really are keyed by run
    import sqlite3 as s3

    with s3.connect(p) as c:
        for t in ("candidates", "outcomes", "market", "followups"):
            pk = [r[1] for r in c.execute(f"PRAGMA table_info({t})") if r[5]]
            assert "run_id" in pk, t
