"""Indicator and intraday-structure calculations.

Bar frames have columns t (ET-aware timestamp), o, h, l, c, v, vw.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd


def rsi(closes: pd.Series, period: int = 14) -> float | None:
    closes = pd.Series(closes, dtype=float).dropna()
    if len(closes) < period + 1:
        return None
    delta = closes.diff().dropna()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean().iloc[-1]
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean().iloc[-1]
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return float(100 - 100 / (1 + rs))


def macd_hist(closes: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> float | None:
    closes = pd.Series(closes, dtype=float).dropna()
    if len(closes) < slow + signal:
        return None
    macd = closes.ewm(span=fast, adjust=False).mean() - closes.ewm(span=slow, adjust=False).mean()
    sig = macd.ewm(span=signal, adjust=False).mean()
    return float((macd - sig).iloc[-1])


def atr(daily: pd.DataFrame, period: int = 14) -> float | None:
    if daily is None or len(daily) < period + 1:
        return None
    h, l, c = daily["h"].astype(float), daily["l"].astype(float), daily["c"].astype(float)
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1).dropna()
    return float(tr.ewm(alpha=1 / period, adjust=False).mean().iloc[-1])


def overnight_gaps(daily: pd.DataFrame, lookback: int = 40) -> tuple[float | None, float | None]:
    """Median and 90th percentile of |open / previous close - 1| in percent."""
    if daily is None or len(daily) < 10:
        return None, None
    d = daily.tail(lookback + 1)
    gaps = (d["o"].astype(float) / d["c"].astype(float).shift(1) - 1).abs().dropna() * 100
    if gaps.empty:
        return None, None
    return float(gaps.median()), float(gaps.quantile(0.9))


def trend_r2(values: np.ndarray) -> float:
    y = np.asarray(values, dtype=float)
    if len(y) < 4 or np.allclose(y, y[0]):
        return 0.0
    x = np.arange(len(y))
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot else 0.0
    return max(0.0, r2) if slope > 0 else -max(0.0, r2)


def session_bars(bars: pd.DataFrame, open_ts: datetime, close_ts: datetime) -> pd.DataFrame:
    if bars is None or bars.empty:
        return pd.DataFrame(columns=["t", "o", "h", "l", "c", "v", "vw"])
    m = (bars["t"] >= open_ts) & (bars["t"] < close_ts)
    return bars.loc[m].reset_index(drop=True)


def cumulative_volume_at(bars: pd.DataFrame, minutes_since_open: float, open_ts: datetime) -> float:
    if bars.empty:
        return 0.0
    mins = (bars["t"] - open_ts).dt.total_seconds() / 60
    return float(bars.loc[mins < minutes_since_open, "v"].sum())


@dataclass
class Features:
    symbol: str
    price: float
    prev_close: float
    pct: float
    day_open: float
    day_high: float
    day_low: float
    data_through: datetime | None = None
    vwap: float | None = None
    vwap_dist_pct: float | None = None
    close_location: float | None = None       # 0 = at low, 1 = at high
    trend_r2: float = 0.0                       # signed R^2 of intraday closes
    ret_15m: float | None = None
    ret_30m: float | None = None
    ret_60m: float | None = None
    gap_share: float | None = None              # share of today's gain that came from the open gap
    late_share: float | None = None             # share of today's gain made in the last 60 minutes
    retrace_from_high: float | None = None      # share of the high-water gain given back
    max_bar_vol_share: float | None = None      # largest 5-min bar / session volume
    volume_today: float = 0.0
    dollar_volume_today: float = 0.0
    projected_dollar_volume: float = 0.0
    rvol: float | None = None                   # relative volume at time of day
    avg_dollar_volume_20d: float | None = None
    rsi_daily: float | None = None
    macd_hist_daily: float | None = None
    atr_pct: float | None = None
    move_atr: float | None = None               # today's move in ATR multiples
    gap_median_pct: float | None = None
    gap_p90_pct: float | None = None
    spread_bps: float | None = None
    spread_source: str = "missing"              # live_sip | live_iex | delayed_sip | missing
    spread_delayed_bps: float | None = None     # NBBO spread ~15 min ago (free plan)
    above_20d_high: bool = False
    daily_returns: pd.Series | None = field(default=None, repr=False)


def compute_features(
    symbol: str,
    today: pd.DataFrame,
    history: dict,
    daily: pd.DataFrame,
    prev_close: float,
    live_price: float | None,
    spread_bps: float | None,
    open_ts: datetime,
    close_ts: datetime,
) -> Features | None:
    """Compute all per-stock features.

    today:   regular-session intraday bars for the current session (may lag 15 min)
    history: {session_open_ts: regular-session bars} for prior sessions (rvol profile)
    daily:   daily bars for prior sessions only (not including today)
    """
    if today is None or today.empty or not prev_close:
        return None
    last_bar = today.iloc[-1]
    price = float(live_price) if live_price else float(last_bar["c"])
    day_open = float(today.iloc[0]["o"])
    day_high = max(float(today["h"].max()), price)
    day_low = min(float(today["l"].min()), price)
    pct = (price / prev_close - 1) * 100

    vol = today["v"].astype(float)
    total_vol = float(vol.sum())
    vwap = float((today["vw"].astype(float) * vol).sum() / total_vol) if total_vol else None
    bar_minutes = _bar_minutes(today)
    data_through = last_bar["t"].to_pydatetime() + pd.Timedelta(minutes=bar_minutes)

    f = Features(
        symbol=symbol,
        price=price,
        prev_close=prev_close,
        pct=pct,
        day_open=day_open,
        day_high=day_high,
        day_low=day_low,
        data_through=data_through,
        vwap=vwap,
        spread_bps=spread_bps,
    )
    if vwap:
        f.vwap_dist_pct = (price / vwap - 1) * 100
    rng = day_high - day_low
    f.close_location = (price - day_low) / rng if rng > 0 else 0.5
    f.trend_r2 = trend_r2(today["c"].to_numpy())

    closes = today.set_index("t")["c"].astype(float)
    for minutes, attr in ((15, "ret_15m"), (30, "ret_30m"), (60, "ret_60m")):
        cutoff = closes.index[-1] - pd.Timedelta(minutes=minutes)
        base = closes[closes.index <= cutoff]
        if not base.empty:
            setattr(f, attr, (price / float(base.iloc[-1]) - 1) * 100)

    gain = price - prev_close
    if gain > 0:
        f.gap_share = max(0.0, min(1.5, (day_open - prev_close) / gain))
        cutoff = closes.index[-1] - pd.Timedelta(minutes=60)
        base = closes[closes.index <= cutoff]
        if not base.empty:
            f.late_share = max(-1.0, min(1.5, (price - float(base.iloc[-1])) / gain))
    hw_gain = day_high - prev_close
    if hw_gain > 0:
        f.retrace_from_high = max(0.0, (day_high - price) / hw_gain)
    if total_vol:
        f.max_bar_vol_share = float(vol.max() / total_vol)

    f.volume_today = total_vol
    f.dollar_volume_today = float((today["vw"].astype(float) * vol).sum())
    elapsed = (data_through - open_ts).total_seconds() / 60
    session_len = (close_ts - open_ts).total_seconds() / 60

    # relative volume at time of day
    past = []
    for sess_open, bars in history.items():
        if bars is None or bars.empty:
            continue
        past.append(cumulative_volume_at(bars, elapsed, sess_open))
    past = [p for p in past if p > 0]
    if past:
        avg_at_time = float(np.mean(past))
        f.rvol = total_vol / avg_at_time if avg_at_time else None
        # project full-day dollar volume from the typical intraday volume curve
        full_days = [float(b["v"].sum()) for b in history.values() if b is not None and not b.empty]
        if full_days and avg_at_time:
            curve = avg_at_time / float(np.mean(full_days))
            f.projected_dollar_volume = f.dollar_volume_today / max(curve, 0.05)
    if not f.projected_dollar_volume and elapsed > 0:
        f.projected_dollar_volume = f.dollar_volume_today * session_len / elapsed

    if daily is not None and len(daily) >= 5:
        d = daily.copy()
        dv = (d["c"].astype(float) * d["v"].astype(float)).tail(20)
        f.avg_dollar_volume_20d = float(dv.mean())
        closes_d = pd.concat([d["c"].astype(float), pd.Series([price])], ignore_index=True)
        f.rsi_daily = rsi(closes_d)
        f.macd_hist_daily = macd_hist(closes_d)
        a = atr(d)
        if a:
            f.atr_pct = a / prev_close * 100
            f.move_atr = (price - prev_close) / a
        f.gap_median_pct, f.gap_p90_pct = overnight_gaps(d)
        f.above_20d_high = price > float(d["h"].astype(float).tail(20).max())
        f.daily_returns = closes_d.pct_change().dropna().tail(30).reset_index(drop=True)
    return f


def _bar_minutes(bars: pd.DataFrame) -> float:
    if len(bars) < 2:
        return 5.0
    diffs = bars["t"].diff().dropna().dt.total_seconds() / 60
    return float(diffs.mode().iloc[0]) if not diffs.empty else 5.0
