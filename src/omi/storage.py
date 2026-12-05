"""SQLite storage. One file (data/omi.sqlite) committed back to the repo by the workflow.

Set DATABASE_URL-style Postgres later if the history outgrows a single file;
the table layout is deliberately plain so it ports directly.
"""
from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from .data.models import Profile

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_date TEXT NOT NULL,
    mode TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    data_through TEXT,
    n_scanned INTEGER,
    n_scored INTEGER,
    notes TEXT,
    strategy_version TEXT,
    config_hash TEXT,
    git_sha TEXT,
    regime TEXT,
    n_observations INTEGER
);
CREATE TABLE IF NOT EXISTS candidates (
    run_id INTEGER NOT NULL,
    run_date TEXT NOT NULL,
    mode TEXT NOT NULL,
    symbol TEXT NOT NULL,
    rank INTEGER,
    verdict TEXT,
    score REAL,
    s_price REAL, s_volume REAL, s_catalyst REAL, s_market REAL, s_risk REAL, s_execution REAL,
    category TEXT,
    momentum_type TEXT,
    price REAL,
    prev_close REAL,
    pct REAL,
    rvol REAL,
    vwap_dist_pct REAL,
    close_location REAL,
    rsi_daily REAL,
    atr_pct REAL,
    move_atr REAL,
    dollar_volume REAL,
    spread_bps REAL,
    gap_median_pct REAL,
    gap_p90_pct REAL,
    market_cap_musd REAL,
    industry TEXT,
    sector_etf TEXT,
    sector_pct REAL,
    catalyst TEXT,
    catalyst_fresh INTEGER,
    headline TEXT,
    headline_source TEXT,
    headline_url TEXT,
    headline_time TEXT,
    headline_summary TEXT,
    llm_about TEXT,
    llm_impact TEXT,
    llm_event TEXT,
    llm_reason TEXT,
    llm_materiality TEXT,
    news_relevance TEXT,
    news_unverified INTEGER,
    spread_source TEXT,
    confidence TEXT,
    missing TEXT,
    pros TEXT,
    cons TEXT,
    vetoes TEXT,
    data_through TEXT,
    strategy_version TEXT,
    regime TEXT,
    PRIMARY KEY (run_id, symbol)
);
CREATE INDEX IF NOT EXISTS ix_candidates_date ON candidates(run_date, mode);
CREATE TABLE IF NOT EXISTS observations (
    run_id INTEGER NOT NULL,
    run_date TEXT NOT NULL,
    mode TEXT NOT NULL,
    symbol TEXT NOT NULL,
    strategy_version TEXT,
    regime TEXT,
    stage TEXT,
    reject_reason TEXT,
    verdict TEXT,
    score REAL,
    snap_price REAL,
    snap_pct REAL,
    live_pct REAL,
    snap_dollar_volume REAL,
    snap_spread_bps REAL,
    pct REAL,
    adv20 REAL,
    rvol REAL,
    vwap_dist_pct REAL,
    close_location REAL,
    rsi_daily REAL,
    atr_pct REAL,
    move_atr REAL,
    gap_p90_pct REAL,
    spread_bps REAL,
    momentum_type TEXT,
    category TEXT,
    catalyst TEXT,
    market_cap_musd REAL,
    PRIMARY KEY (run_id, symbol)
);
CREATE INDEX IF NOT EXISTS ix_observations_date ON observations(run_date, mode);
CREATE TABLE IF NOT EXISTS obs_outcomes (
    run_id INTEGER NOT NULL,
    run_date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ok',      -- ok | missing_data (terminal: gave up after the grace period)
    note TEXT,
    entry_close REAL,
    next_date TEXT,
    next_open REAL,
    next_high REAL,
    next_low REAL,
    next_close REAL,
    gap_pct REAL,
    mfe_pct REAL,
    mae_pct REAL,
    c2c_pct REAL,
    net_c2c_pct REAL,
    spy_c2c_pct REAL,
    excess_c2c_pct REAL,
    PRIMARY KEY (run_id, symbol)
);
CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    period_start TEXT,
    period_end TEXT,
    strategy_version TEXT,
    n_sessions INTEGER,
    conclusion TEXT,
    payload TEXT
);
CREATE TABLE IF NOT EXISTS market (
    run_id INTEGER NOT NULL,
    run_date TEXT NOT NULL,
    mode TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (run_id)
);
CREATE TABLE IF NOT EXISTS outcomes (
    run_id INTEGER NOT NULL,
    run_date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    verdict TEXT,
    score REAL,
    entry_close REAL,
    next_date TEXT,
    next_open REAL,
    next_high REAL,
    next_low REAL,
    next_close REAL,
    gap_pct REAL,
    max_up_pct REAL,
    max_down_pct REAL,
    close_to_close_pct REAL,
    ext_max_up_pct REAL,
    ext_max_down_pct REAL,
    spread_bps_assumed REAL,
    result_05 TEXT,
    phase_05 TEXT,
    ret_05 REAL,
    net_05 REAL,
    rth_result_05 TEXT,
    rth_ret_05 REAL,
    result_10 TEXT,
    phase_10 TEXT,
    ret_10 REAL,
    net_10 REAL,
    rth_result_10 TEXT,
    rth_ret_10 REAL,
    ret_1030_pct REAL,
    PRIMARY KEY (run_id, symbol)
);
CREATE TABLE IF NOT EXISTS followups (
    run_id INTEGER NOT NULL,          -- the morning-check run itself
    scan_run_id INTEGER,              -- the scan run whose picks were checked
    run_date TEXT NOT NULL,           -- date of that scan
    symbol TEXT NOT NULL,
    checked_at TEXT,
    premarket_price REAL,
    gap_pct REAL,
    status TEXT,
    note TEXT,
    PRIMARY KEY (run_id, symbol)
);
CREATE TABLE IF NOT EXISTS llm_cache (
    key TEXT PRIMARY KEY,
    result TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS llm_usage (
    ts TEXT NOT NULL,
    model TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    cost_usd REAL
);
CREATE TABLE IF NOT EXISTS profiles (
    symbol TEXT PRIMARY KEY,
    name TEXT,
    market_cap_musd REAL,
    industry TEXT,
    exchange TEXT,
    fetched_at TEXT NOT NULL
);
"""


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.conn() as c:
            self._rekey_old_tables(c)
            c.executescript(SCHEMA)
            self._migrate(c)

    # How to attach an old, date-keyed row to a run: the latest successful run of
    # its date (the only run whose rows survived under the old keys). Rows with no
    # matching run get a unique negative id so nothing collides or is lost.
    _LATEST = "(SELECT MAX(r.id) FROM runs r WHERE r.run_date = o.run_date AND r.mode = {mode} AND r.status = 'ok')"
    _REKEY = {
        "observations": {"run_id": _LATEST.format(mode="o.mode")},
        "obs_outcomes": {"run_id": _LATEST.format(mode="'final'")},
        "candidates": {"run_id": _LATEST.format(mode="o.mode")},
        "outcomes": {"run_id": _LATEST.format(mode="'final'")},
        "market": {"run_id": _LATEST.format(mode="o.mode")},
        "followups": {
            "run_id": "(SELECT MIN(r.id) FROM runs r WHERE r.mode = 'followup' AND r.status = 'ok' AND r.run_date > o.run_date)",
            "scan_run_id": _LATEST.format(mode="'final'"),
        },
    }

    @classmethod
    def _rekey_old_tables(cls, c: sqlite3.Connection) -> None:
        """Rebuild tables created before run_id became part of their primary key."""
        def exists(t: str) -> bool:
            return c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (t,)).fetchone() is not None

        for table, exprs in cls._REKEY.items():
            if not exists(table):
                continue
            info = c.execute(f"PRAGMA table_info({table})").fetchall()
            pk = [r[1] for r in info if r[5]]
            if "run_id" in pk:
                continue
            cols = [r[1] for r in info]
            c.execute(f"ALTER TABLE {table} RENAME TO {table}_old")
            create = SCHEMA[SCHEMA.index(f"CREATE TABLE IF NOT EXISTS {table} ("):]
            c.execute(create[: create.index(");") + 2])
            new_cols = [r[1] for r in c.execute(f"PRAGMA table_info({table})")]
            fill = {}
            for col, expr in exprs.items():
                existing = f"o.{col}, " if col in cols else ""
                fill[col] = f"COALESCE({existing}{expr}, -o.rowid)" if col == "run_id" else f"COALESCE({existing}{expr})" if existing else expr
            if "mode" in new_cols and "mode" not in cols:
                fill["mode"] = "'final'"
            common = [x for x in cols if x in new_cols and x not in fill]
            targets = common + list(fill)
            values = [f"o.{x}" for x in common] + list(fill.values())
            c.execute(f"INSERT INTO {table} ({', '.join(targets)}) SELECT {', '.join(values)} FROM {table}_old o")
            c.execute(f"DROP TABLE {table}_old")

    @staticmethod
    def _migrate(c: sqlite3.Connection) -> None:
        """Add columns introduced after a database was first created."""
        expected = {}
        for stmt in SCHEMA.split(";"):
            if "CREATE TABLE" not in stmt:
                continue
            name = stmt.split("EXISTS")[1].split("(")[0].strip()
            body = stmt[stmt.index("(") + 1 : stmt.rindex(")")]
            body = re.sub(r"--[^\n]*", "", body)
            body = re.sub(r"PRIMARY KEY\s*\([^)]*\)", "", body)
            cols = []
            for part in body.split(","):
                tokens = part.split()
                if len(tokens) >= 2:
                    cols.append((tokens[0], tokens[1]))
            expected[name] = cols
        for table, cols in expected.items():
            have = {r[1] for r in c.execute(f"PRAGMA table_info({table})").fetchall()}
            for col, typ in cols:
                if col not in have:
                    c.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")

    @contextmanager
    def conn(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        finally:
            con.close()

    # ---------------------------------------------------------------- runs
    def run_completed(self, run_date: str, mode: str) -> bool:
        with self.conn() as c:
            row = c.execute(
                "SELECT 1 FROM runs WHERE run_date=? AND mode=? AND status='ok' LIMIT 1", (run_date, mode)
            ).fetchone()
        return row is not None

    def start_run(self, run_date: str, mode: str) -> int:
        with self.conn() as c:
            cur = c.execute(
                "INSERT INTO runs(run_date, mode, started_at, status) VALUES (?,?,?,?)",
                (run_date, mode, _utcnow().isoformat(timespec="seconds"), "running"),
            )
            return int(cur.lastrowid)

    def finish_run(self, run_id: int, status: str, **fields: Any) -> None:
        sets = ["finished_at=?", "status=?"]
        vals: list[Any] = [_utcnow().isoformat(timespec="seconds"), status]
        for k, v in fields.items():
            sets.append(f"{k}=?")
            vals.append(v)
        vals.append(run_id)
        with self.conn() as c:
            c.execute(f"UPDATE runs SET {', '.join(sets)} WHERE id=?", vals)

    # ---------------------------------------------------------------- canonical runs
    def canonical_run(self, run_date: str, mode: str = "final", table: str = "candidates") -> int | None:
        """The run that represents a date: the latest run with rows in `table`
        that did not fail. Earlier runs stay in the database for the audit trail."""
        with self.conn() as c:
            row = c.execute(
                f"""SELECT MAX(t.run_id) FROM {table} t JOIN runs r ON r.id = t.run_id
                    WHERE t.run_date = ? AND t.mode = ? AND r.status != 'error'""",
                (run_date, mode),
            ).fetchone()
        return row[0] if row and row[0] is not None else None

    CANONICAL_FINAL = """
        SELECT c.run_date, MAX(c.run_id) AS run_id FROM candidates c
        JOIN runs r ON r.id = c.run_id AND r.status = 'ok'
        WHERE c.mode = 'final' GROUP BY c.run_date
    """

    # ---------------------------------------------------------------- candidates
    def save_candidates(self, run_id: int, rows: list[dict]) -> None:
        """Candidates of one scan run. Reruns get new run ids; nothing is replaced."""
        if not rows:
            return
        cols = sorted({k for r in rows for k in r} | {"run_id"})
        with self.conn() as c:
            c.executemany(
                f"INSERT OR REPLACE INTO candidates({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                [[_jsonable(run_id if k == "run_id" else r.get(k)) for k in cols] for r in rows],
            )

    def candidates(self, run_date: str, mode: str = "final", verdicts: tuple[str, ...] | None = None,
                   run_id: int | None = None) -> list[dict]:
        if run_id is None:
            run_id = self.canonical_run(run_date, mode)
        q = "SELECT * FROM candidates WHERE run_id=?"
        args: list[Any] = [run_id]
        if verdicts:
            q += f" AND verdict IN ({', '.join('?' * len(verdicts))})"
            args += list(verdicts)
        with self.conn() as c:
            return [dict(r) for r in c.execute(q + " ORDER BY rank", args).fetchall()]

    def candidates_without_outcome(self, run_id: int, verdicts: tuple[str, ...]) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                f"""SELECT c.* FROM candidates c WHERE c.run_id = ? AND c.verdict IN ({', '.join('?' * len(verdicts))})
                    AND NOT EXISTS (SELECT 1 FROM outcomes o WHERE o.run_id = c.run_id AND o.symbol = c.symbol)
                    ORDER BY c.rank""", (run_id, *verdicts)).fetchall()]

    def last_final_date(self, before: str | None = None) -> str | None:
        q = "SELECT MAX(run_date) FROM runs WHERE mode='final' AND status='ok'"
        args: list[Any] = []
        if before:
            q += " AND run_date < ?"
            args.append(before)
        with self.conn() as c:
            row = c.execute(q, args).fetchone()
        return row[0] if row and row[0] else None

    def save_market(self, run_id: int, run_date: str, mode: str, payload: dict) -> None:
        with self.conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO market(run_id, run_date, mode, payload) VALUES (?,?,?,?)",
                (run_id, run_date, mode, json.dumps(payload)),
            )

    # ---------------------------------------------------------------- outcomes (scored stocks, intraday simulation)
    def pending_outcome_runs(self) -> list[tuple[int, str]]:
        """(run_id, run_date) of successful final scans with a Candidate/Watch/Avoid
        stock that has no outcome row yet. Completion is per stock and per run."""
        q = """
        SELECT DISTINCT c.run_id, c.run_date FROM candidates c
        JOIN runs r ON r.id = c.run_id AND r.status = 'ok'
        WHERE c.mode = 'final' AND c.verdict IN ('Candidate','Watch','Avoid')
          AND NOT EXISTS (SELECT 1 FROM outcomes o WHERE o.run_id = c.run_id AND o.symbol = c.symbol)
        ORDER BY c.run_date, c.run_id
        """
        with self.conn() as c:
            return [(int(r[0]), r[1]) for r in c.execute(q).fetchall()]

    def save_outcome(self, row: dict) -> None:
        cols = list(row.keys())
        with self.conn() as c:
            c.execute(
                f"INSERT OR REPLACE INTO outcomes({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                [row[k] for k in cols],
            )

    def outcomes(self, since: str | None = None, all_runs: bool = False) -> pd.DataFrame:
        """Outcomes of the canonical scan of each date (or of every run with all_runs=True)."""
        if all_runs:
            q, args = "SELECT * FROM outcomes o WHERE 1=1", []
        else:
            q, args = f"WITH canon AS ({self.CANONICAL_FINAL}) SELECT o.* FROM outcomes o JOIN canon ON canon.run_id = o.run_id WHERE 1=1", []
        if since:
            q += " AND o.run_date >= ?"
            args.append(since)
        with self.conn() as c:
            return pd.read_sql_query(q + " ORDER BY o.run_date, o.symbol", c, params=args)

    def outcomes_for(self, run_date: str, run_id: int | None = None) -> list[dict]:
        if run_id is None:
            run_id = self.canonical_run(run_date, "final")
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM outcomes WHERE run_id=? ORDER BY score DESC", (run_id,)
            ).fetchall()]

    def save_followup(self, row: dict) -> None:
        cols = list(row.keys())
        with self.conn() as c:
            c.execute(
                f"INSERT OR REPLACE INTO followups({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                [row[k] for k in cols],
            )

    # ---------------------------------------------------------------- profiles
    def get_profile(self, symbol: str, max_age_days: int = 30) -> Profile | None:
        with self.conn() as c:
            row = c.execute("SELECT * FROM profiles WHERE symbol=?", (symbol,)).fetchone()
        if not row:
            return None
        if datetime.fromisoformat(row["fetched_at"]) < _utcnow() - timedelta(days=max_age_days):
            return None
        return Profile(
            symbol=symbol,
            name=row["name"] or "",
            market_cap_musd=row["market_cap_musd"],
            industry=row["industry"] or "",
            exchange=row["exchange"] or "",
        )

    def put_profile(self, p: Profile) -> None:
        with self.conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO profiles(symbol, name, market_cap_musd, industry, exchange, fetched_at) VALUES (?,?,?,?,?,?)",
                (p.symbol, p.name, p.market_cap_musd, p.industry, p.exchange, _utcnow().isoformat(timespec="seconds")),
            )

    # ---------------------------------------------------------------- observations
    def save_observations(self, run_id: int, rows: list[dict]) -> None:
        """Observations of one scan run. A rerun gets its own run_id, so earlier
        scans of the same day are preserved, never replaced."""
        if not rows:
            return
        cols = sorted({k for r in rows for k in r} | {"run_id"})
        with self.conn() as c:
            c.executemany(
                f"INSERT OR REPLACE INTO observations({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                [[_jsonable(run_id if k == "run_id" else r.get(k)) for k in cols] for r in rows],
            )

    def pending_observation_runs(self) -> list[tuple[int, str]]:
        """(run_id, run_date) of final scans that still have observations without
        an outcome row. Completion is per stock: a run stays pending until every
        observation has an outcome or a terminal 'missing_data' row."""
        q = """
        SELECT DISTINCT o.run_id, o.run_date FROM observations o
        JOIN runs r ON r.id = o.run_id AND r.status = 'ok'
        WHERE o.mode = 'final'
          AND NOT EXISTS (SELECT 1 FROM obs_outcomes x WHERE x.run_id = o.run_id AND x.symbol = o.symbol)
        ORDER BY o.run_date, o.run_id
        """
        with self.conn() as c:
            return [(int(r[0]), r[1]) for r in c.execute(q).fetchall()]

    def pending_observation_count(self) -> int:
        q = """
        SELECT COUNT(*) FROM observations o JOIN runs r ON r.id = o.run_id AND r.status = 'ok'
        WHERE o.mode = 'final'
          AND NOT EXISTS (SELECT 1 FROM obs_outcomes x WHERE x.run_id = o.run_id AND x.symbol = o.symbol)
        """
        with self.conn() as c:
            return int(c.execute(q).fetchone()[0])

    def observations_without_outcome(self, run_id: int) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                """SELECT o.* FROM observations o WHERE o.run_id = ?
                   AND NOT EXISTS (SELECT 1 FROM obs_outcomes x WHERE x.run_id = o.run_id AND x.symbol = o.symbol)""",
                (run_id,)).fetchall()]

    def observations_for(self, run_date: str, mode: str = "final", run_id: int | None = None) -> list[dict]:
        """Observations of one run (default: the latest run of that date and mode)."""
        with self.conn() as c:
            if run_id is None:
                row = c.execute("SELECT MAX(run_id) FROM observations WHERE run_date=? AND mode=?", (run_date, mode)).fetchone()
                run_id = row[0] if row else None
            return [dict(r) for r in c.execute("SELECT * FROM observations WHERE run_id=?", (run_id,)).fetchall()]

    def save_obs_outcomes(self, rows: list[dict]) -> None:
        if not rows:
            return
        cols = sorted({k for r in rows for k in r})
        with self.conn() as c:
            c.executemany(
                f"INSERT OR REPLACE INTO obs_outcomes({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                [[r.get(k) for k in cols] for r in rows],
            )

    def query(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        with self.conn() as c:
            return pd.read_sql_query(sql, c, params=params)

    def save_evaluation(self, row: dict) -> None:
        cols = list(row.keys())
        with self.conn() as c:
            c.execute(f"INSERT INTO evaluations({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                      [_jsonable(row[k]) for k in cols])

    def last_evaluation_end(self) -> str | None:
        with self.conn() as c:
            row = c.execute("SELECT MAX(period_end) FROM evaluations").fetchone()
        return row[0] if row and row[0] else None

    # ---------------------------------------------------------------- language-model check
    def get_llm_cache(self, key: str) -> dict | None:
        with self.conn() as c:
            row = c.execute("SELECT result FROM llm_cache WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put_llm_cache(self, key: str, result: dict) -> None:
        with self.conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO llm_cache(key, result, created_at) VALUES (?,?,?)",
                (key, json.dumps(result), _utcnow().isoformat(timespec="seconds")),
            )

    def log_llm_usage(self, model: str, prompt_tokens: int, completion_tokens: int, cost: float) -> None:
        with self.conn() as c:
            c.execute(
                "INSERT INTO llm_usage(ts, model, prompt_tokens, completion_tokens, cost_usd) VALUES (?,?,?,?,?)",
                (_utcnow().isoformat(timespec="seconds"), model, prompt_tokens, completion_tokens, cost),
            )

    def llm_spend_this_month(self) -> float:
        month = _utcnow().strftime("%Y-%m")
        with self.conn() as c:
            row = c.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM llm_usage WHERE substr(ts, 1, 7)=?", (month,)).fetchone()
        return float(row[0] or 0)

    # ---------------------------------------------------------------- export helpers
    def table(self, name: str) -> pd.DataFrame:
        with self.conn() as c:
            return pd.read_sql_query(f"SELECT * FROM {name}", c)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _jsonable(v: Any) -> Any:
    if isinstance(v, (list, dict)):
        return json.dumps(v)
    if isinstance(v, datetime):
        return v.isoformat()
    if isinstance(v, bool):
        return int(v)
    return v
