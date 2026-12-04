"""Rule-based news classification.

Uses only real headlines/summaries with their publication time. Nothing is
generated: the report quotes the headline, the source and the timestamp, so a
catalyst can always be checked.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

from ..data.models import NewsItem

# (category, polarity, base strength 1-5, regex)
RULES: list[tuple[str, int, float, str]] = [
    ("acquisition_target", 0, 2.0, r"\b(to be acquired|agrees? to be acquired|definitive agreement to be acquired|takeover offer for|buyout of|go(ing)? private|acquired by)\b"),
    ("dilution", -1, 1.0, r"\b(public offering|registered direct|private placement|at-the-market|atm (program|offering)|shelf registration|convertible (senior )?notes?|pricing of .*offering|prices? .*offering|warrants?|dilut)"),
    ("earnings_beat", 1, 5.0, r"\b(beats?|tops?|exceeds?|surpass(es)?|better[- ]than[- ]expected|record (revenue|quarter))\b.*\b(estimates?|expectations?|consensus|views?|eps|revenue|quarter)\b|\braises? (full[- ]year |fy|annual )?(guidance|outlook|forecast)"),
    ("earnings", 1, 3.5, r"\b(q[1-4]|quarter(ly)?|fiscal|earnings|eps|results|revenue)\b"),
    ("guidance_cut", -1, 1.5, r"\b(cuts?|lowers?|slashes|withdraws?) (its |full[- ]year |fy |annual )?(guidance|outlook|forecast)|\bmiss(es|ed)?\b"),
    ("contract", 1, 4.0, r"\b(contract|awarded|award|partnership|partners with|collaboration|agreement with|selected by|order from|purchase order|supply deal|deal with|licen[cs]e agreement)\b"),
    ("regulatory_positive", 1, 4.5, r"\b(fda (approval|approves|clears|clearance|grants)|approv(al|es|ed)|clearance|breakthrough (therapy )?designation|positive (topline|phase|results|data))\b"),
    ("regulatory_negative", -1, 1.5, r"\b(complete response letter|crl|rejects?|clinical hold|fails? to meet|investigation|subpoena|lawsuit|sued|recall|delist)"),
    ("analyst_upgrade", 1, 4.0, r"\b(upgrade[sd]?|raises? (price )?target|price target (raised|increased|to \$)|initiates? .* (buy|outperform|overweight)|reiterates? (buy|outperform|overweight))\b"),
    ("analyst_downgrade", -1, 1.5, r"\b(downgrade[sd]?|cuts? (price )?target|lowers? (price )?target)\b"),
    ("acquirer_mna", 1, 3.5, r"\b(to acquire|acquires|acquisition of|merger|merge with)\b"),
    ("product", 1, 3.0, r"\b(launch(es|ed)?|unveils?|introduces?|announces? new|expands?)\b"),
    ("speculative", 0, 2.0, r"\b(short squeeze|meme|retail traders|wallstreetbets|reddit|unusual options|social media)\b"),
    ("sector_move", 0, 2.5, r"\b(shares (rise|jump|rally|gain|climb|surge|soar)|stocks? (rise|jump|rally|gain|climb|surge|soar)|sector|peers)\b"),
]

_COMPILED = [(c, p, s, re.compile(rx, re.IGNORECASE)) for c, p, s, rx in RULES]
NEGATIVE_FLAGS = {"dilution", "guidance_cut", "regulatory_negative", "analyst_downgrade"}


@dataclass
class CatalystAssessment:
    category: str = "none"           # strongest fresh category
    polarity: int = 0
    strength: float = 2.0            # 1-5 contribution before scoring adjustments
    fresh: bool = False              # published since the previous session's close
    headline: str = ""
    source: str = ""
    url: str = ""
    published: datetime | None = None
    flags: list[str] = field(default_factory=list)
    n_fresh: int = 0
    n_recent: int = 0


def classify_headline(text: str) -> list[tuple[str, int, float]]:
    hits = []
    for cat, pol, strength, rx in _COMPILED:
        if rx.search(text):
            hits.append((cat, pol, strength))
    return hits


def assess(symbol: str, items: list[NewsItem], fresh_since: datetime) -> CatalystAssessment:
    """Pick the most informative item. Fresh = published after the previous close."""
    own = [n for n in items if symbol in (n.symbols or [])]
    # Prefer items that mention few tickers (a 20-ticker roundup is weak evidence).
    own.sort(key=lambda n: (len(n.symbols or []) > 3, -n.created_at.timestamp()))
    out = CatalystAssessment(n_recent=len(own))
    best_rank = -1.0
    for n in own:
        is_fresh = n.created_at >= fresh_since
        if is_fresh:
            out.n_fresh += 1
        text = f"{n.headline}. {n.summary}"
        hits = classify_headline(text)
        for cat, pol, strength in hits:
            if is_fresh and cat in NEGATIVE_FLAGS | {"acquisition_target", "speculative"}:
                if cat not in out.flags:
                    out.flags.append(cat)
        if not hits:
            hits = [("other_news", 0, 2.5)]
        # Rank: fresh first, then strength of the strongest classification, roundup penalty.
        cat, pol, strength = max(hits, key=lambda h: h[2] if h[1] >= 0 else 0.1)
        if cat == "earnings" and any(h[0] == "earnings_beat" for h in hits):
            cat, pol, strength = "earnings_beat", 1, 5.0
        rank = (10 if is_fresh else 0) + strength - (1.5 if len(n.symbols or []) > 3 else 0)
        if rank > best_rank:
            best_rank = rank
            out.category, out.polarity, out.strength = cat, pol, strength
            out.fresh = is_fresh
            out.headline, out.source, out.url, out.published = n.headline, n.source, n.url, n.created_at
    return out
