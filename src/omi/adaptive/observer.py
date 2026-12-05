"""Outcomes for every observation, including stocks the filters rejected.

Daily bars only (cheap for hundreds of symbols): entry at the scan day's official
close, then the next session's open gap, high (best case, MFE), low (worst case,
MAE) and close. The close-to-close return is also shown net of estimated costs
and in excess of SPY, so market-wide moves don't masquerade as stock skill.
Intraday target/stop simulation for scored stocks stays in tracking.py.
"""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta

from ..config import Config
from ..scan import load_calendar
from ..storage import Store
from ..timeutil import to_et
from ..tracking import trade_cost_pct

log = logging.getLogger(__name__)


def run_observation_outcomes(cfg: Config, md, store: Store, now: datetime) -> list[str]:
    """Fill outcomes stock by stock. A stock whose bars are missing is retried on
    later runs; after `outcome_grace_days` past the next session it gets a terminal
    'missing_data' row, so a run is complete only when every observation is resolved."""
    now = to_et(now)
    cal = load_calendar(md, now.date())
    delay = timedelta(minutes=cfg["data"]["sip_delay_minutes"] if cfg.free_plan else 1)
    grace = timedelta(days=int((cfg.get("review") or {}).get("outcome_grace_days", 3)))
    costs = cfg["costs"]
    touched: list[str] = []
    pending = store.pending_observation_runs()
    by_date: dict[str, list[int]] = {}
    for run_id, run_date in pending:
        by_date.setdefault(run_date, []).append(run_id)
    for run_date, run_ids in by_date.items():
        d = date.fromisoformat(run_date)
        sess, nxt = cal.get(d), cal.next(d)
        if sess is None or nxt is None or now < nxt.close + delay:
            continue
        todo = {rid: store.observations_without_outcome(rid) for rid in run_ids}
        syms = sorted({o["symbol"] for obs in todo.values() for o in obs} | {"SPY"})
        bars = md.bars(syms, "1Day", sess.open - timedelta(days=4), nxt.close + timedelta(hours=1), adjustment="raw")

        def pair(sym):
            b = bars.get(sym)
            if b is None or b.empty:
                return None, None
            e = b[b["t"].dt.date == d]
            n = b[b["t"].dt.date == nxt.day]
            return (e.iloc[-1] if not e.empty else None), (n.iloc[-1] if not n.empty else None)

        spy_e, spy_n = pair("SPY")
        spy_c2c = (float(spy_n["c"]) / float(spy_e["c"]) - 1) * 100 if spy_e is not None and spy_n is not None else None
        give_up = now >= nxt.close + grace
        for run_id, obs in todo.items():
            rows, missing = [], 0
            for o in obs:
                e, n = pair(o["symbol"])
                base = {"run_id": run_id, "run_date": run_date, "symbol": o["symbol"], "next_date": nxt.day.isoformat()}
                if e is None or n is None or spy_c2c is None:
                    missing += 1
                    if give_up:
                        what = "SPY" if spy_c2c is None else ("scan-day bar" if e is None else "next-day bar")
                        rows.append({**base, "status": "missing_data", "note": f"no {what} after grace period"})
                    continue
                entry = float(e["c"])
                c2c = (float(n["c"]) / entry - 1) * 100
                spread = o.get("spread_bps") if o.get("spread_bps") is not None else o.get("snap_spread_bps")
                net = c2c - trade_cost_pct(spread, "regular", costs)
                rows.append({
                    **base, "status": "ok", "entry_close": entry,
                    "next_open": float(n["o"]), "next_high": float(n["h"]), "next_low": float(n["l"]), "next_close": float(n["c"]),
                    "gap_pct": round((float(n["o"]) / entry - 1) * 100, 3),
                    "mfe_pct": round((float(n["h"]) / entry - 1) * 100, 3),
                    "mae_pct": round((float(n["l"]) / entry - 1) * 100, 3),
                    "c2c_pct": round(c2c, 3), "net_c2c_pct": round(net, 3),
                    "spy_c2c_pct": round(spy_c2c, 3), "excess_c2c_pct": round(net - spy_c2c, 3),
                })
            store.save_obs_outcomes(rows)
            log.info("observation outcomes run %s (%s): %d resolved, %d still missing%s", run_id, run_date,
                     len(rows), missing if not give_up else 0, " (marked missing_data)" if give_up and missing else "")
        touched.append(run_date)
    return touched
