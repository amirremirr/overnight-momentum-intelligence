from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from omi.analysis.catalysts import assess, classify_headline
from omi.analysis.scoring import overall
from omi.analysis.technical import atr, rsi, trend_r2
from omi.data.models import NewsItem
from omi.notify.telegram import split_message
from omi.timeutil import ET, UTC, within_window
from omi.tracking import classify_gap, simulate


def test_rsi_extremes():
    assert rsi(pd.Series(range(1, 40))) == 100.0
    assert rsi(pd.Series(range(40, 1, -1))) < 1


def test_atr_positive():
    df = pd.DataFrame({"h": np.linspace(11, 12, 30), "l": np.linspace(9, 10, 30), "c": np.linspace(10, 11, 30)})
    assert atr(df) == pytest.approx(2.0, rel=0.1)


def test_trend_r2_sign():
    assert trend_r2(np.linspace(1, 2, 50)) > 0.99
    assert trend_r2(np.linspace(2, 1, 50)) < -0.99


@pytest.mark.parametrize(
    "headline,expected",
    [
        ("XYZ announces pricing of $50 million public offering", "dilution"),
        ("ABC agrees to be acquired by Megacorp for $30 per share", "acquisition_target"),
        ("Analyst upgrades DEF to Buy, raises price target", "analyst_upgrade"),
        ("GHI Q3 revenue beats estimates, raises full-year guidance", "earnings_beat"),
        ("JKL receives FDA approval for lead drug", "regulatory_positive"),
        ("MNO awarded $200M Navy contract", "contract"),
    ],
)
def test_headline_classification(headline, expected):
    assert expected in [h[0] for h in classify_headline(headline)]


def test_assess_freshness_and_flags():
    t0 = datetime(2026, 12, 3, 16, 0, tzinfo=ET)
    items = [
        NewsItem("XYZ wins contract with agency", t0 - timedelta(days=1), ["XYZ"]),
        NewsItem("XYZ announces $40M registered direct offering", t0 + timedelta(hours=14), ["XYZ"]),
    ]
    a = assess("XYZ", items, t0)
    assert a.fresh and "dilution" in a.flags
    old_only = assess("XYZ", items[:1], t0)
    assert not old_only.fresh and old_only.n_recent == 1


def test_overall_bounds():
    w = {"price": 0.25, "volume": 0.2, "catalyst": 0.2, "market": 0.15, "risk": 0.1, "execution": 0.1}
    assert overall({k: 1 for k in w}, w) == 0
    assert overall({k: 5 for k in w}, w) == 100
    assert overall({k: 3 for k in w}, w) == 50


def _bars(rows, start=None):
    t0 = start or datetime(2026, 12, 7, 9, 30, tzinfo=ET)
    return pd.DataFrame([
        {"t": t0 + timedelta(minutes=5 * i), "o": o, "h": h, "l": l, "c": c, "v": 10_000}
        for i, (o, h, l, c) in enumerate(rows)
    ])


def test_simulate_paths():
    assert simulate(100, _bars([(100.6, 101, 100.5, 100.8)]), 0.5, 1.5).result == "target_gap"
    assert simulate(100, _bars([(98, 99, 97.5, 98)]), 0.5, 1.5).result == "stop_gap"
    # both levels inside one bar: assume the stop came first
    r = simulate(100, _bars([(100, 100.6, 98.4, 99)]), 0.5, 1.5)
    assert r.result == "stop" and r.ret == -1.5
    r = simulate(100, _bars([(100, 100.2, 99.8, 100.1), (100.1, 100.3, 100.0, 100.2)]), 0.5, 1.5)
    assert r.result == "close" and r.ret == pytest.approx(0.2)


def _overnight_window():
    """Scan day Fri Dec 4: after-hours flat, Monday premarket spikes to +0.8%,
    then the regular session opens flat and sells off through the stop."""
    from omi.timeutil import Session

    sess = Session.build(datetime(2026, 12, 4).date(), "09:30", "16:00")
    nxt = Session.build(datetime(2026, 12, 7).date(), "09:30", "16:00")
    ah = _bars([(100, 100.1, 99.9, 100)] * 3, datetime(2026, 12, 4, 16, 0, tzinfo=ET))
    pm = _bars([(100.2, 100.8, 100.1, 100.6), (100.6, 100.7, 100.3, 100.4)], datetime(2026, 12, 7, 8, 0, tzinfo=ET))
    rth = _bars([(100.0, 100.2, 99.5, 99.6), (99.6, 99.7, 98.2, 98.4)], datetime(2026, 12, 7, 9, 30, tzinfo=ET))
    return sess, nxt, ah, pm, rth


def test_overnight_target_hit_in_premarket_counts():
    from omi.tracking import bar_phase

    sess, nxt, ah, pm, rth = _overnight_window()
    window = pd.concat([ah, pm, rth], ignore_index=True)
    phase_of = lambda t: bar_phase(t, sess, nxt)  # noqa: E731
    full = simulate(100, window, 0.5, 1.5, phase_of)
    assert full.result == "target" and full.phase == "premarket" and full.ret == 0.5
    # the regular-session-only view misses it and records the stop instead
    assert simulate(100, rth, 0.5, 1.5).result == "stop"


def test_thin_premarket_print_is_not_a_fill():
    from omi.tracking import bar_phase

    sess, nxt, ah, pm, rth = _overnight_window()
    pm["v"] = 300  # one odd-lot style print
    window = pd.concat([ah, pm, rth], ignore_index=True)
    r = simulate(100, window, 0.5, 1.5, lambda t: bar_phase(t, sess, nxt), min_ext_volume=2000)
    assert r.result == "stop" and r.phase == "regular"


def test_stop_in_after_hours():
    from omi.tracking import bar_phase

    sess, nxt, ah, pm, rth = _overnight_window()
    ah = ah.astype({"o": float, "h": float, "l": float, "c": float})
    ah.loc[1, ["o", "h", "l", "c"]] = [100.0, 100.0, 98.3, 98.4]
    window = pd.concat([ah, pm, rth], ignore_index=True)
    r = simulate(100, window, 0.5, 1.5, lambda t: bar_phase(t, sess, nxt))
    assert r.result == "stop" and r.phase == "after_hours"


def test_costs_reduce_returns_and_extended_exits_cost_more():
    from omi.tracking import trade_cost_pct

    costs = {"default_spread_bps": 20, "slippage_bps_per_side": 3, "commission_bps_per_side": 0,
             "extended_hours_spread_multiplier": 2.5}
    reg = trade_cost_pct(10, "regular", costs)
    ext = trade_cost_pct(10, "premarket", costs)
    assert reg == pytest.approx((5 + 5 + 6) / 100)
    assert ext == pytest.approx((5 + 12.5 + 6) / 100)
    assert trade_cost_pct(None, "regular", costs) == pytest.approx((10 + 10 + 6) / 100)


def test_classify_gap():
    assert classify_gap(None, [0.5, 1.0], 1.5).startswith("No premarket")
    assert "1.0" in classify_gap(1.2, [0.5, 1.0], 1.5)
    assert "Below" in classify_gap(-2.0, [0.5, 1.0], 1.5)


@pytest.mark.parametrize(
    "utc,mode,expected",
    [
        # winter (EST = UTC-5)
        ("2026-12-07T20:40", "final", True),
        ("2026-12-07T19:40", "final", False),
        ("2026-12-07T19:45", "early", True),
        ("2026-12-07T14:10", "followup", True),
        ("2026-12-07T13:10", "followup", False),
        ("2026-12-07T21:50", "outcomes", True),
        ("2026-12-07T22:50", "outcomes", False),
        # summer (EDT = UTC-4)
        ("2027-07-07T19:40", "final", True),
        ("2027-07-07T20:40", "final", False),
        ("2027-07-07T18:45", "early", True),
        ("2027-07-07T19:45", "early", False),
        ("2027-07-07T13:10", "followup", True),
        ("2027-07-07T14:10", "followup", False),
        ("2027-07-07T20:50", "outcomes", True),
        ("2027-07-07T21:50", "outcomes", False),
    ],
)
def test_schedule_windows_cover_both_dst_variants(utc, mode, expected):
    import yaml

    from omi.config import ROOT

    sched = yaml.safe_load(open(ROOT / "config" / "config.yaml"))["schedule"]
    now = datetime.fromisoformat(utc).replace(tzinfo=UTC)
    assert within_window(now, sched[mode]["start"], sched[mode]["end"]) is expected


def test_split_message():
    text = "\n\n".join("x" * 1500 for _ in range(6))
    parts = split_message(text)
    assert all(len(p) <= 4000 for p in parts)
    assert "".join(parts).count("x") == 9000


def test_alpaca_parsers():
    from omi.data.alpaca import AlpacaClient, bars_to_frame

    snap = AlpacaClient._parse_snapshot("ABC", {
        "latestTrade": {"t": "2026-12-04T20:40:00Z", "p": 10.5},
        "latestQuote": {"bp": 10.49, "ap": 10.51},
        "dailyBar": {"o": 10, "h": 10.6, "l": 9.9, "c": 10.5, "v": 1_000_000},
        "prevDailyBar": {"c": 10.0},
    })
    assert snap.pct == pytest.approx(5.0)
    assert snap.spread_bps == pytest.approx(19.05, rel=0.01)
    assert snap.price_time.hour == 15  # 20:40 UTC is 15:40 ET in December
    df = bars_to_frame([{"t": "2026-12-04T14:30:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 100, "vw": 1.2}])
    assert str(df["t"].dt.tz) == "America/New_York" and df["t"].iloc[0].hour == 9



# ---------------------------------------------------------------- spread source
def _snap(spread_bps, age_min, now):
    from omi.data.models import Snapshot

    mid = 100.0
    half = mid * spread_bps / 2e4
    return Snapshot("X", price=mid, bid=mid - half, ask=mid + half, quote_time=now - timedelta(minutes=age_min))


def test_current_quote_preferred_over_delayed():
    from omi.scan import choose_spread

    now = datetime(2026, 12, 4, 15, 40, tzinfo=ET)
    s, src = choose_spread(_snap(8, 16, now), _snap(30, 1, now), now, timedelta(minutes=5), free_plan=True)
    assert src == "live_iex" and s == pytest.approx(30, rel=0.01)
    s, src = choose_spread(_snap(8, 16, now), _snap(30, 9, now), now, timedelta(minutes=5), free_plan=True)
    assert src == "delayed_sip" and s == pytest.approx(8, rel=0.01)
    s, src = choose_spread(None, None, now, timedelta(minutes=5), True)
    assert s is None and src == "missing"
    s, src = choose_spread(_snap(8, 1, now), _snap(9, 1, now), now, timedelta(minutes=5), free_plan=False)
    assert src == "live_sip"


def _features(**kw):
    from omi.analysis.technical import Features

    base = dict(symbol="X", price=50, prev_close=48, pct=4.2, day_open=48.5, day_high=50.2, day_low=48.3,
                rvol=2.0, projected_dollar_volume=80e6, gap_median_pct=0.5, gap_p90_pct=1.5)
    base.update(kw)
    return Features(**base)


def test_wide_iex_spread_alone_does_not_veto():
    from omi.analysis.scoring import score_execution

    f = _features(spread_bps=90, spread_source="live_iex", spread_delayed_bps=12)
    _, _, cons, vetoes = score_execution(f, 0.75, 60)
    assert not vetoes and any("uncertain" in c for c in cons)
    f = _features(spread_bps=90, spread_source="live_iex", spread_delayed_bps=80)
    assert score_execution(f, 0.75, 60)[3]
    f = _features(spread_bps=90, spread_source="live_sip")
    assert score_execution(f, 0.75, 60)[3]


# ---------------------------------------------------------------- earnings headlines
@pytest.mark.parametrize(
    "headline,expected",
    [
        ("XYZ Q3 EPS misses estimates as margins shrink", "earnings_miss"),
        ("XYZ quarterly revenue falls short of analyst expectations", "earnings_miss"),
        ("XYZ beats estimates but cuts full-year guidance", "earnings_mixed"),
        ("XYZ tops Q3 views, lowers outlook on weak demand", "earnings_mixed"),
        ("XYZ lowers full-year revenue forecast", "guidance_cut"),
        ("XYZ reports third quarter results", "earnings_unclear"),
        ("XYZ raises full-year guidance after strong quarter", "earnings_beat"),
        ("XYZ Q3 revenue beats estimates", "earnings_beat"),
        ("XYZ beats estimates, announces $200M public offering", "dilution"),
    ],
)
def test_earnings_priority(headline, expected):
    from omi.analysis.catalysts import resolve

    assert resolve(classify_headline(headline))[0] == expected


def test_negative_earnings_never_scores_as_positive_catalyst():
    from omi.analysis.scoring import score_catalyst

    t0 = datetime(2026, 12, 3, 16, 0, tzinfo=ET)
    fresh = t0 + timedelta(hours=14)
    miss = assess("XYZ", [NewsItem("XYZ Q3 earnings miss estimates", fresh, ["XYZ"])], t0)
    assert miss.polarity < 0 and score_catalyst(miss)[0] <= 1.5
    # a positive headline next to a fresh miss is capped, and the conflict is named
    both = assess("XYZ", [
        NewsItem("XYZ Q3 earnings miss estimates", fresh, ["XYZ"]),
        NewsItem("Analyst upgrades XYZ to Buy", fresh + timedelta(minutes=30), ["XYZ"]),
    ], t0)
    score, _, cons = score_catalyst(both)
    assert "earnings_miss" in both.flags and score <= 2.5 and any("conflicting" in c for c in cons)
    unclear = assess("XYZ", [NewsItem("XYZ reports third quarter results", fresh, ["XYZ"])], t0)
    assert score_catalyst(unclear)[0] == 2.5


# ---------------------------------------------------------------- missing data
def test_missing_inputs_are_uncertain_not_neutral():
    from omi.analysis.scoring import confidence_label, score_execution, score_volume

    assert score_volume(_features(rvol=None))[0] < 3
    assert score_execution(_features(spread_bps=None, gap_p90_pct=None), 0.75, 60)[0] < 3
    cfg = {"critical": ["earnings_calendar", "spread", "rvol"], "important": ["gap_history", "profile", "news", "live_price"]}
    assert confidence_label([], cfg) == "High"
    assert confidence_label(["profile"], cfg) == "Medium"
    assert confidence_label(["profile", "news"], cfg) == "Low"
    assert confidence_label(["earnings_calendar"], cfg) == "Low"
