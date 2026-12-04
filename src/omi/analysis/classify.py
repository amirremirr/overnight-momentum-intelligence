"""Momentum-type and stock-category classification (from the design document)."""
from __future__ import annotations

from ..data.models import Profile
from .catalysts import CatalystAssessment
from .technical import Features

MOMENTUM_LABELS = {
    "gradual": "Type 1 gradual accumulation",
    "news": "Type 2 news-driven repricing",
    "late": "Type 3 late-day explosion",
    "exhaustion": "Type 4 exhaustion / spike",
    "mixed": "Mixed / unclear",
}

CATEGORY_LABELS = {
    "A": "A large-cap liquid",
    "B": "B small-cap momentum",
    "C": "C sector-driven",
    "D": "D news-driven",
    "E": "E speculative",
}


def momentum_type(f: Features, cat: CatalystAssessment) -> str:
    retrace = f.retrace_from_high or 0.0
    late = f.late_share if f.late_share is not None else 0.0
    gap = f.gap_share if f.gap_share is not None else 0.0
    spike = f.max_bar_vol_share or 0.0
    if retrace >= 0.45 or (retrace >= 0.3 and spike >= 0.25):
        return "exhaustion"
    if late >= 0.6 and f.pct >= 2.5:
        return "late"
    if cat.fresh and cat.polarity > 0 and gap >= 0.5:
        return "news"
    if f.trend_r2 >= 0.55 and (f.close_location or 0) >= 0.7 and (f.vwap_dist_pct or 0) > 0:
        return "gradual"
    if cat.fresh and cat.polarity > 0:
        return "news"
    return "mixed"


def category(f: Features, profile: Profile | None, cat: CatalystAssessment, sector_pct: float | None) -> str:
    mcap = profile.market_cap_musd if profile else None
    speculative = (
        f.price < 5
        or (mcap is not None and mcap < 300)
        or "speculative" in cat.flags
        or ((f.rvol or 0) >= 5 and not cat.fresh)
    )
    if speculative:
        return "E"
    if cat.fresh and cat.polarity > 0 and cat.category not in ("other_news", "sector_move", "none"):
        return "D"
    if sector_pct is not None and sector_pct >= 1.0:
        return "C"
    if mcap is not None and mcap < 2000:
        return "B"
    return "A"
