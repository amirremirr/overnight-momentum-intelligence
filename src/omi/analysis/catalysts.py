"""Rule-based news classification.

Uses only real headlines/summaries with their publication time. Nothing is
generated: the report quotes the headline, the source and the timestamp, so a
catalyst can always be checked.

Priority rules (applied per headline, then across headlines):
  1. Dilution always wins: any offering/placement language makes the item a
     dilution item, whatever else it says.
  2. Earnings are resolved by direction, not by the word "earnings":
       beat or raised guidance only          -> earnings_beat   (+)
       miss or cut/weak guidance only        -> earnings_miss / guidance_cut (-)
       both (e.g. beat but cut the outlook)  -> earnings_mixed  (0)
       results with no direction words       -> earnings_unclear (0)
  3. Any other headline with both positive and negative signals is "mixed" (0).
  4. Across headlines, fresh negative or mixed items are always recorded as
     flags, so a positive headline cannot hide a negative one from the scorer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

from ..data.models import NewsItem

_I = re.IGNORECASE

# --- earnings direction ------------------------------------------------------
EARNINGS_TERMS = re.compile(r"\b(q[1-4]|quarter(ly)?|fiscal|earnings|eps|results|revenue|sales|profit)\b", _I)
EST = r"(estimates?|expectations?|consensus|views?|forecasts?|street|analysts?)"
BEAT = re.compile(
    rf"\b(beats?|beat|tops?|topped|exceeds?|exceeded|surpass(es|ed)?|better[- ]than[- ]expected)\b[^.]*\b{EST}\b"
    r"|\brecord (revenue|quarter|sales|profit)\b",
    _I,
)
RAISE = re.compile(r"\b(raises?|raised|boosts?|lifts?|ups|hikes?|increases?)\b[^.]*\b(guidance|outlook|forecast)\b", _I)
MISS = re.compile(
    rf"\b(miss(es|ed)?|falls? short|fell short|below|worse[- ]than[- ]expected|disappointing|lags?)\b[^.]*\b{EST}\b"
    r"|\bmiss(es|ed)\b",
    _I,
)
CUT = re.compile(
    r"\b(cuts?|lowers?|lowered|slash(es|ed)?|reduces?|reduced|withdraws?|withdrew|suspends?)\b[^.]*\b(guidance|outlook|forecast)\b"
    r"|\b(weak|weaker|soft|softer|disappointing)\b[^.]*\b(guidance|outlook|forecast)\b"
    r"|\b(profit|revenue|sales) warning\b|\bwarns?\b",
    _I,
)

# --- other categories: (category, polarity, strength 1-5, regex) ---------------
RULES: list[tuple[str, int, float, re.Pattern]] = [
    ("acquisition_target", 0, 2.0, re.compile(r"\b(to be acquired|agrees? to be acquired|definitive agreement to be acquired|takeover offer for|buyout of|go(ing)? private|acquired by)\b", _I)),
    ("dilution", -1, 1.0, re.compile(r"\b(public offering|registered direct|private placement|at-the-market|atm (program|offering)|shelf registration|convertible (senior )?notes?|pricing of [^.]*offering|prices? [^.]*offering|warrants?|dilut)", _I)),
    ("contract", 1, 4.0, re.compile(r"\b(contract|awarded|award|partnership|partners with|collaboration|agreement with|selected by|order from|purchase order|supply deal|deal with|licen[cs]e agreement)\b", _I)),
    ("regulatory_positive", 1, 4.5, re.compile(r"\b(fda (approval|approves|clears|clearance|grants)|approv(al|es|ed)|clearance|breakthrough (therapy )?designation|positive (topline|phase|results|data))\b", _I)),
    ("regulatory_negative", -1, 1.5, re.compile(r"\b(complete response letter|crl|rejects?|clinical hold|fails? to meet|investigation|subpoena|lawsuit|sued|recall|delist)", _I)),
    ("analyst_upgrade", 1, 4.0, re.compile(r"\b(upgrade[sd]?|raises? (price )?target|price target (raised|increased|to \$)|initiates? [^.]* (buy|outperform|overweight)|reiterates? (buy|outperform|overweight))\b", _I)),
    ("analyst_downgrade", -1, 1.5, re.compile(r"\b(downgrade[sd]?|cuts? (price )?target|lowers? (price )?target)\b", _I)),
    ("acquirer_mna", 1, 3.5, re.compile(r"\b(to acquire|acquires|acquisition of|merger|merge with)\b", _I)),
    ("product", 1, 3.0, re.compile(r"\b(launch(es|ed)?|unveils?|introduces?|announces? new|expands?)\b", _I)),
    ("speculative", 0, 2.0, re.compile(r"\b(short squeeze|meme|retail traders|wallstreetbets|reddit|unusual options|social media)\b", _I)),
    ("sector_move", 0, 2.5, re.compile(r"\b(shares (rise|jump|rally|gain|climb|surge|soar)|stocks? (rise|jump|rally|gain|climb|surge|soar)|sector|peers)\b", _I)),
]

NEGATIVE = {"dilution", "earnings_miss", "guidance_cut", "regulatory_negative", "analyst_downgrade"}
CAUTION = {"earnings_mixed", "mixed", "acquisition_target", "speculative"}


@dataclass
class CatalystAssessment:
    category: str = "none"           # chosen category for the stock
    polarity: int = 0
    strength: float = 2.0            # 1-5 contribution before scoring adjustments
    fresh: bool = False              # published since the previous session's close
    headline: str = ""
    source: str = ""
    url: str = ""
    published: datetime | None = None
    flags: list[str] = field(default_factory=list)   # fresh negative / caution categories from ANY item
    n_fresh: int = 0
    n_recent: int = 0


def earnings_direction(text: str) -> tuple[str, int, float] | None:
    beat, raise_, miss, cut = bool(BEAT.search(text)), bool(RAISE.search(text)), bool(MISS.search(text)), bool(CUT.search(text))
    if not (beat or raise_ or miss or cut or EARNINGS_TERMS.search(text)):
        return None
    pos, neg = beat or raise_, miss or cut
    if pos and neg:
        return ("earnings_mixed", 0, 2.0)
    if neg:
        return ("guidance_cut", -1, 1.5) if cut and not miss else ("earnings_miss", -1, 1.5)
    if pos:
        return ("earnings_beat", 1, 5.0)
    return None  # only generic words like "revenue": decided below


def classify_headline(text: str) -> list[tuple[str, int, float]]:
    """All matching categories for one headline (before resolution)."""
    hits = [(cat, pol, strength) for cat, pol, strength, rx in RULES if rx.search(text)]
    ed = earnings_direction(text)
    if ed:
        hits.append(ed)
    elif EARNINGS_TERMS.search(text) and re.search(r"\b(reports?|results|earnings|eps|q[1-4])\b", text, _I):
        hits.append(("earnings_unclear", 0, 2.5))
    return hits


def resolve(hits: list[tuple[str, int, float]]) -> tuple[str, int, float]:
    """One category per headline, following the priority rules in the module docstring."""
    if not hits:
        return ("other_news", 0, 2.5)
    cats = {h[0] for h in hits}
    if "dilution" in cats:
        return ("dilution", -1, 1.0)
    for special in ("acquisition_target", "earnings_mixed", "earnings_miss", "guidance_cut", "earnings_beat"):
        if special in cats:
            return next(h for h in hits if h[0] == special)
    pos = [h for h in hits if h[1] > 0]
    neg = [h for h in hits if h[1] < 0]
    if pos and neg:
        return ("mixed", 0, 2.0)
    if neg:
        return min(neg, key=lambda h: h[2])
    if pos:
        return max(pos, key=lambda h: h[2])
    return max(hits, key=lambda h: h[2])


def assess(symbol: str, items: list[NewsItem], fresh_since: datetime) -> CatalystAssessment:
    """Pick the most informative item. Fresh = published after the previous close."""
    own = [n for n in items if symbol in (n.symbols or [])]
    # Prefer items that mention few tickers (a 20-ticker roundup is weak evidence).
    own.sort(key=lambda n: (len(n.symbols or []) > 3, -n.created_at.timestamp()))
    out = CatalystAssessment(n_recent=len(own))
    best_rank = -1.0
    for n in own:
        is_fresh = n.created_at >= fresh_since
        roundup = len(n.symbols or []) > 3
        if is_fresh:
            out.n_fresh += 1
        cat, pol, strength = resolve(classify_headline(f"{n.headline}. {n.summary}"))
        if is_fresh and (cat in NEGATIVE or cat in CAUTION) and not roundup and cat not in out.flags:
            out.flags.append(cat)
        # Rank: fresh first; within that, the most decision-relevant item. Negative
        # and mixed items rank by "importance" (5 - strength) so they are not
        # buried under a weaker positive headline.
        relevance = strength if pol > 0 else (5 - strength if pol < 0 or cat in CAUTION else strength)
        rank = (10 if is_fresh else 0) + relevance - (1.5 if roundup else 0)
        if rank > best_rank:
            best_rank = rank
            out.category, out.polarity, out.strength = cat, pol, strength
            out.fresh = is_fresh
            out.headline, out.source, out.url, out.published = n.headline, n.source, n.url, n.created_at
    return out
