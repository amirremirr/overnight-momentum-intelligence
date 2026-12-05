"""Market regime label for each scan, from information available at scan time.

Uses SPY's prior-session daily bars (20-session return and realized volatility)
plus today's SPY and VIXY moves. Nothing from after the scan is used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REGIMES = ("bullish", "bearish", "volatile", "sideways")


def classify_regime(spy_daily: pd.DataFrame | None, spy_today_pct: float | None, vixy_today_pct: float | None) -> str:
    if spy_daily is None or len(spy_daily) < 21:
        return "unknown"
    closes = spy_daily["c"].astype(float).to_numpy()
    rets = np.diff(np.log(closes[-21:]))
    vol20 = float(np.std(rets, ddof=1) * np.sqrt(252))
    ret20 = float(closes[-1] / closes[-21] - 1)
    if vol20 > 0.25 or (vixy_today_pct or 0) > 8 or abs(spy_today_pct or 0) > 2.0:
        return "volatile"
    if ret20 > 0.02:
        return "bullish"
    if ret20 < -0.02:
        return "bearish"
    return "sideways"
