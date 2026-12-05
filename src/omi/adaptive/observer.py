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
    now = to_et(now)
    cal = load_calendar(md, now.date())
    delay = timedelta(minutes=cfg["data"]["sip_delay_minutes"] if cfg.free_plan else 1)
    costs = cfg["costs"]
    done = []
    for run_date in store.pending_observation_dates():
        d = date.fromisoformat(run_date)
        sess, nxt = cal.get(d), cal.next(d)
        if sess is None or nxt is None or now < nxt.close + delay:
            continue
        obs = store.observations_for(run_date, "final")
        syms = sorted({o["symbol"] for o in obs} | {"SPY"})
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
        rows = []
        for o in obs:
            e, n = pair(o["symbol"])
            if e is None or n is None:
                continue
            entry = float(e["c"])
            c2c = (float(n["c"]) / entry - 1) * 100
            spread = o.get("spread_bps") if o.get("spread_bps") is not None else o.get("snap_spread_bps")
            net = c2c - trade_cost_pct(spread, "regular", costs)
            rows.append({
                "run_date": run_date, "symbol": o["symbol"], "entry_close": entry, "next_date": nxt.day.isoformat(),
                "next_open": float(n["o"]), "next_high": float(n["h"]), "next_low": float(n["l"]), "next_close": float(n["c"]),
                "gap_pct": round((float(n["o"]) / entry - 1) * 100, 3),
                "mfe_pct": round((float(n["h"]) / entry - 1) * 100, 3),
                "mae_pct": round((float(n["l"]) / entry - 1) * 100, 3),
                "c2c_pct": round(c2c, 3), "net_c2c_pct": round(net, 3),
                "spy_c2c_pct": round(spy_c2c, 3) if spy_c2c is not None else None,
                "excess_c2c_pct": round(net - spy_c2c, 3) if spy_c2c is not None else None,
            })
        store.save_obs_outcomes(rows)
        log.info("observation outcomes for %s: %d of %d stocks", run_date, len(rows), len(obs))
        done.append(run_date)
    return done
