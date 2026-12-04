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


def _bars(rows):
    t0 = datetime(2026, 12, 7, 9, 30, tzinfo=ET)
    return pd.DataFrame([{"t": t0 + timedelta(minutes=5 * i), "o": o, "h": h, "l": l, "c": c} for i, (o, h, l, c) in enumerate(rows)])


def test_simulate_paths():
    assert simulate(100, _bars([(100.6, 101, 100.5, 100.8)]), 0.5, 1.5)[0] == "target_at_open"
    assert simulate(100, _bars([(98, 99, 97.5, 98)]), 0.5, 1.5)[0] == "stop_at_open"
    # both levels inside one bar: assume the stop came first
    res, ret = simulate(100, _bars([(100, 100.6, 98.4, 99)]), 0.5, 1.5)
    assert res == "stop" and ret == -1.5
    res, ret = simulate(100, _bars([(100, 100.2, 99.8, 100.1), (100.1, 100.3, 100.0, 100.2)]), 0.5, 1.5)
    assert res == "close" and ret == pytest.approx(0.2)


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
