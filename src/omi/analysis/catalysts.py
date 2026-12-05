"""Rule-based news classification with an issuer-relevance check.

Uses only real headlines/summaries with their publication time. Nothing is
generated: the report quotes the headline, the source and the timestamp.

Step 1, relevance. A news provider's ticker tag is not trusted on its own
(e.g. a Netcall plc story tagged NET, which is Cloudflare in the US). An item is:
  verified    the company's name (or a configured alias) appears, or the
              ticker appears with a US exchange tag, "$TICK", or as a 3+ letter
              upper-case token
  foreign     the ticker appears with a non-US exchange tag (LON:NET): discarded
  unverified  neither: kept for display, never scored as a catalyst
Unverified items cannot create a positive catalyst or a negative veto.

Step 2, classification, with explicit priority:
  dilution > acquisition target > earnings direction (mixed / miss / cut / beat)
  > analyst rating change > price-target change > insider trade > recognition
  > everything else (positive and negative together = "mixed").
  * "award" alone is not a contract: personal or product awards are "recognition".
  * Price-target changes are not upgrades. "to $78 from $72" is a raise,
    "to $141" alone is "pt_adjusted" (direction unknown).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

from ..data.models import NewsItem

_I = re.IGNORECASE

# --------------------------------------------------------------------------- relevance
_SUFFIX = {
    "inc", "incorporated", "corp", "corporation", "company", "co", "holdings", "holding", "group",
    "plc", "ltd", "limited", "lp", "llc", "sa", "nv", "ag", "se", "the", "and", "&", "class", "a", "b", "c",
}
# First words that are too common to identify a company on their own.
_COMMON = {
    "general", "american", "first", "united", "international", "global", "national", "new", "west", "east",
    "north", "south", "central", "digital", "advanced", "applied", "energy", "health", "bank", "capital",
    "financial", "royal", "great", "pacific", "atlantic", "southern", "northern", "western", "eastern",
    "universal", "standard", "data", "power", "home", "life", "real", "dollar", "rocket", "vertex", "target",
    "apple", "oracle", "visa", "intel", "block", "gap", "ball", "dover", "crown", "eagle", "summit", "pioneer",
}
US_EXCH = r"(?:nyse|nasdaq|nyse american|nyse arca|amex|cboe|bats|otc)"
FOREIGN_EXCH = r"(?:lon|lse|aim|tsx|tsxv|cse|asx|nzx|xetra|fra|etr|epa|ams|ebr|bit|bme|six|sto|cph|hel|osl|tyo|tse|hkex|hk|sgx|krx|nse|bse|jse)"


def _norm(text: str) -> str:
    t = re.sub(r"[^a-z0-9$ ]+", " ", text.lower().replace("&", " and "))
    return f" {re.sub(r' +', ' ', t).strip()} "


def name_keys(name: str, aliases: list[str] | None = None) -> list[str]:
    """Phrases that identify the issuer in text, e.g. 'Bristol-Myers Squibb Company'
    -> ['bristol myers squibb', 'bristol myers', 'bristol']."""
    keys: list[str] = []
    toks = _norm(name).split()
    while toks and toks[0] == "the":
        toks.pop(0)
    while toks and toks[-1] in _SUFFIX:
        toks.pop()
    if toks:
        keys.append(" ".join(toks))
        if len(toks) >= 3:
            keys.append(" ".join(toks[:2]))
        if len(toks[0]) >= 4 and toks[0] not in _COMMON and not toks[0].isdigit():
            keys.append(toks[0])
    for a in aliases or []:
        k = _norm(a).strip()
        if k:
            keys.append(k)
    return list(dict.fromkeys(keys))


def issuer_relevance(symbol: str, text: str, keys: list[str], ticker_aliases: list[str] | None = None) -> str:
    sym = re.escape(symbol.upper())
    if re.search(rf"\b{FOREIGN_EXCH}\s*:\s*{sym}\b", text, _I):
        return "foreign"
    if re.search(rf"\b{US_EXCH}\s*:\s*{sym}\b", text, _I) or re.search(rf"\${sym}\b", text):
        return "verified"
    if len(symbol) >= 3 and re.search(rf"(?<![A-Za-z]){sym}(?![A-Za-z])", text):
        return "verified"
    for t in ticker_aliases or []:
        if re.search(rf"(?<![A-Za-z]){re.escape(t)}(?![A-Za-z])", text):
            return "verified"
    n = _norm(text)
    if any(f" {k} " in n for k in keys):
        return "verified"
    return "unverified"


# --------------------------------------------------------------------------- earnings
EARNINGS_TERMS = re.compile(r"\b(q[1-4]|quarter(ly)?|fiscal|earnings|eps|results|revenue|sales|profit|guidance)\b", _I)
EST = r"(estimates?|expectations?|consensus|views?|forecasts?|street|analysts?)"
BEAT = re.compile(
    rf"\b(beats?|tops?|topped|exceeds?|exceeded|surpass(es|ed)?|better[- ]than[- ]expected)\b.{{0,80}}?\b{EST}\b"
    r"|\brecord (revenue|quarter|sales|profit)\b",
    _I,
)
RAISE = re.compile(r"\b(raises?|raised|boosts?|lifts?|ups|hikes?|increases?)\b.{0,80}?\b(guidance|outlook|forecast)\b", _I)
MISS = re.compile(
    rf"\b(miss(es|ed)?|falls? short|fell short|below|worse[- ]than[- ]expected|disappointing|lags?)\b.{{0,80}}?\b{EST}\b"
    r"|\bmiss(es|ed)\b",
    _I,
)
CUT = re.compile(
    r"\b(cuts?|lowers?|lowered|slash(es|ed)?|reduces?|reduced|withdraws?|withdrew|suspends?)\b.{0,80}?\b(guidance|outlook|forecast)\b"
    r"|\b(weak|weaker|soft|softer|disappointing)\b.{0,80}?\b(guidance|outlook|forecast)\b"
    r"|\b(profit|revenue|sales) warning\b|\bwarns?\b",
    _I,
)
RESULTS = re.compile(r"\b(reports?|reported|announces?|posts?)\b.{0,80}?\b(results|earnings|eps|quarter)\b|\b(provides?|issues?|initiates?)\b.{0,80}?\bguidance\b", _I)


def earnings_direction(text: str) -> tuple[str, int, float] | None:
    beat, raise_, miss, cut = bool(BEAT.search(text)), bool(RAISE.search(text)), bool(MISS.search(text)), bool(CUT.search(text))
    pos, neg = beat or raise_, miss or cut
    if pos and neg:
        return ("earnings_mixed", 0, 2.0)
    if neg:
        return ("guidance_cut", -1, 1.5) if cut and not miss else ("earnings_miss", -1, 1.5)
    if pos:
        return ("earnings_beat", 1, 5.0)
    if RESULTS.search(text) and EARNINGS_TERMS.search(text):
        return ("earnings_unclear", 0, 2.5)
    return None


# --------------------------------------------------------------------------- analysts
UPGRADE = re.compile(r"\bupgrade[sd]?\b|\b(raises?|lifts?) (its |the )?(rating|recommendation)\b|\binitiates? .{0,80}?\b(buy|outperform|overweight|strong buy)\b", _I)
DOWNGRADE = re.compile(r"\bdowngrade[sd]?\b|\b(cuts?|lowers?) (its |the )?(rating|recommendation)\b|\binitiates? .{0,80}?\b(sell|underperform|underweight)\b", _I)
PT = re.compile(r"\b(price targets?|pt|target prices?)\b", _I)
PT_UP = re.compile(r"\b(raises?|raised|lifts?|boosts?|increases?|ups|hikes?)\b.{0,80}?\b(price targets?|target prices?)\b|\b(price targets?|target prices?)\b.{0,80}?\b(raised|increased|lifted)\b", _I)
PT_DOWN = re.compile(r"\b(cuts?|lowers?|lowered|reduces?|slash(es|ed)?|trims?)\b.{0,80}?\b(price targets?|target prices?)\b|\b(price targets?|target prices?)\b.{0,80}?\b(cut|lowered|reduced|trimmed)\b", _I)
PT_FROM_TO = re.compile(r"\bto \$?([\d,]+(?:\.\d+)?)\s*(?:from|vs\.?) \$?([\d,]+(?:\.\d+)?)", _I)
PT_FROM_TO_REV = re.compile(r"\bfrom \$?([\d,]+(?:\.\d+)?)\s*to \$?([\d,]+(?:\.\d+)?)", _I)
NEUTRAL_RATING = re.compile(r"\b(maintain\w*|reiterat\w*|keeps?|kept)\b.{0,40}?\b(hold|neutral|equal[- ]weight|market perform|sector perform|in[- ]line|peer perform)\b", _I)
MIN_PT_MOVE_PCT = 5.0   # smaller price-target changes are treated as noise


def analyst_action(text: str) -> tuple[str, int, float] | None:
    if UPGRADE.search(text) and not DOWNGRADE.search(text):
        return ("analyst_upgrade", 1, 4.0)
    if DOWNGRADE.search(text) and not UPGRADE.search(text):
        return ("analyst_downgrade", -1, 1.5)
    if not PT.search(text):
        return None
    neutral_view = bool(NEUTRAL_RATING.search(text))
    m = PT_FROM_TO.search(text)
    m_rev = None if m else PT_FROM_TO_REV.search(text)
    if m or m_rev:
        num = lambda x: float(x.replace(",", ""))  # noqa: E731
        new, old = (num(m.group(1)), num(m.group(2))) if m else (num(m_rev.group(2)), num(m_rev.group(1)))
        move = (new / old - 1) * 100 if old else 0.0
        if abs(move) < MIN_PT_MOVE_PCT:
            return ("pt_adjusted", 0, 2.5)
        if move > 0:
            # A higher target from an analyst who still rates it Hold is not a change of view.
            return ("pt_adjusted", 0, 2.5) if neutral_view else ("pt_raise", 1, 3.0)
        return ("pt_cut", -1, 2.0)
    if PT_UP.search(text):
        return ("pt_adjusted", 0, 2.5) if neutral_view else ("pt_raise", 1, 3.0)
    if PT_DOWN.search(text):
        return ("pt_cut", -1, 2.0)
    return ("pt_adjusted", 0, 2.5)


# --------------------------------------------------------------------------- other categories
OFFICER = r"(ceo|cfo|coo|cto|cmo|chief|director|officer|president|vice president|evp|svp|chair(man|woman)?|founder|insider|executive)"
INSIDER_SELL = re.compile(rf"\b{OFFICER}\b.{{0,80}}?\b(sells?|sold|disposes?|files notice of intent to sell)\b|\bintent to sell shares\b|\binsider sell", _I)
INSIDER_BUY = re.compile(rf"\b{OFFICER}\b.{{0,80}}?\b(buys?|bought|purchases?|purchased|acquires?) .{{0,80}}?\bshares\b|\binsider buy", _I)
RECOGNITION = re.compile(
    r"\b(honou?red|hall of fame|award[- ]winning|recogni[sz]ed (as|by|for|among)|named (to|one of|among|a|as)|"
    r"ranked|listed among)\b|\b(receives?|received|wins?|won|earns?|earned)\b.{0,80}?\b(award|prize|rating|recognition|certification|accolade|honou?r)\b"
    r"|\baward\b.{0,80}?\b(ceo|cfo|chief|executive|founder|president)\b",
    _I,
)
CONTRACT = re.compile(
    r"\b(contracts?|purchase orders?|supply (deal|agreement)|partnership|partners with|collaborat\w* (with|on)|"
    r"strategic (agreement|alliance)|agreement with|selected by|order from|licen[cs]e agreement|deal with)\b"
    r"|\b(wins?|won|awarded|secures?|secured|lands?|landed)\b.{0,80}?\b(contract|order|deal|tender)\b",
    _I,
)

RULES: list[tuple[str, int, float, re.Pattern]] = [
    ("acquisition_target", 0, 2.0, re.compile(r"\b(to be acquired|agrees? to be acquired|definitive agreement to be acquired|takeover offer for|buyout of|go(ing)? private|acquired by)\b", _I)),
    ("dilution", -1, 1.0, re.compile(r"\b(public offering|registered direct|private placement|at-the-market|atm (program|offering)|shelf registration|convertible (senior )?notes?|pricing of .{0,80}?offering|prices? .{0,80}?offering|warrants?|dilut)", _I)),
    ("regulatory_positive", 1, 4.5, re.compile(r"\b(fda (approval|approves|clears|clearance|grants)|receives? .{0,80}?approval|approv(al|es|ed) (of|for|by)|breakthrough (therapy )?designation|positive (topline|phase|pivotal|results|data))\b", _I)),
    ("regulatory_negative", -1, 1.5, re.compile(r"\b(complete response letter|clinical hold|fda (rejects|declines)|rejected by (the )?fda|fails? to meet .{0,80}?endpoint|"
                                                 r"(sec|doj|ftc|fda|federal|regulators?|government|antitrust|criminal|state) (investigation|probe|lawsuit|charges)|"
                                                 r"under investigation|investigation (into|of) |subpoena|class action|sued by|files? (a )?lawsuit against|recalls?\b|delist)", _I)),
    ("acquirer_mna", 1, 3.5, re.compile(r"\b(to acquire|acquires|acquisition of|merger|merge with)\b", _I)),
    ("product", 1, 3.0, re.compile(r"\b(launch(es|ed)?|unveils?|introduces?|announces? new|expands?|debuts?)\b", _I)),
    ("speculative", 0, 2.0, re.compile(r"\b(short squeeze|meme|retail traders|wallstreetbets|reddit|unusual options|social media)\b", _I)),
    ("sector_move", 0, 2.5, re.compile(r"\b(shares (rise|jump|rally|gain|climb|surge|soar)|stocks? (rise|jump|rally|gain|climb|surge|soar)|sector|peers)\b", _I)),
]

NEGATIVE = {"dilution", "earnings_miss", "guidance_cut", "regulatory_negative", "analyst_downgrade", "ai_negative"}
CAUTION = {"earnings_mixed", "mixed", "acquisition_target", "speculative", "disputed"}
NON_CATALYST = {"recognition", "insider_sale", "pt_adjusted", "other_news", "sector_move", "unverified", "none", "ai_neutral"}


@dataclass
class CatalystAssessment:
    category: str = "none"
    polarity: int = 0
    strength: float = 2.0
    fresh: bool = False
    headline: str = ""
    source: str = ""
    url: str = ""
    published: datetime | None = None
    summary: str = ""
    flags: list[str] = field(default_factory=list)   # fresh negative / caution categories from verified items
    n_fresh: int = 0
    n_recent: int = 0
    relevance: str = "none"          # verified | unverified | rejected (AI: other company) | ai_verified | none
    n_unverified: int = 0            # items dropped as not about this issuer
    n_foreign: int = 0
    flag_sources: dict = field(default_factory=dict)   # flag -> headline that raised it
    guess: tuple = ()                # rule reading of an unverified item: (category, polarity, strength, fresh)
    llm_about: str = ""
    llm_impact: str = ""
    llm_event: str = ""
    llm_reason: str = ""
    llm_materiality: str = ""
    fresh_items: list = field(default_factory=list)   # fresh, issuer-plausible items (newest first) for the AI check
    ai_notes: list = field(default_factory=list)      # what the AI check found in the other fresh headlines


def classify_headline(text: str) -> list[tuple[str, int, float]]:
    """All matching categories for one headline (before resolution)."""
    hits = [(cat, pol, strength) for cat, pol, strength, rx in RULES if rx.search(text)]
    ed = earnings_direction(text)
    if ed:
        hits.append(ed)
    aa = analyst_action(text)
    if aa:
        hits.append(aa)
    if INSIDER_SELL.search(text):
        hits.append(("insider_sale", 0, 2.0))
    elif INSIDER_BUY.search(text):
        hits.append(("insider_buy", 1, 3.0))
    if RECOGNITION.search(text):
        hits.append(("recognition", 0, 2.0))
    if CONTRACT.search(text):
        hits.append(("contract", 1, 4.0))
    return hits


PRIORITY = (
    "dilution", "acquisition_target", "earnings_mixed", "earnings_miss", "guidance_cut", "earnings_beat",
    "analyst_upgrade", "analyst_downgrade", "pt_raise", "pt_cut", "pt_adjusted", "insider_sale", "insider_buy",
)


def resolve(hits: list[tuple[str, int, float]]) -> tuple[str, int, float]:
    """One category per headline, following the priority rules in the module docstring."""
    if not hits:
        return ("other_news", 0, 2.5)
    cats = {h[0] for h in hits}
    for special in PRIORITY:
        if special in cats:
            return next(h for h in hits if h[0] == special)
    if "recognition" in cats:
        # an award, honour or ranking is not a business event
        return next(h for h in hits if h[0] == "recognition")
    if "earnings_unclear" in cats and not ({"regulatory_positive", "regulatory_negative", "contract"} & cats):
        return next(h for h in hits if h[0] == "earnings_unclear")
    hits = [h for h in hits if h[0] != "earnings_unclear"] or hits
    pos = [h for h in hits if h[1] > 0]
    neg = [h for h in hits if h[1] < 0]
    if pos and neg:
        return ("mixed", 0, 2.0)
    if neg:
        return min(neg, key=lambda h: h[2])
    if pos:
        return max(pos, key=lambda h: h[2])
    return max(hits, key=lambda h: h[2])


def assess(
    symbol: str,
    items: list[NewsItem],
    fresh_since: datetime,
    issuer_name: str = "",
    aliases: list[str] | None = None,
) -> CatalystAssessment:
    """Pick the most informative item about this issuer. Fresh = after the previous close.

    Without an issuer name (no profile) every item is treated as unverified.
    """
    keys = name_keys(issuer_name, aliases) if issuer_name else [_norm(a).strip() for a in (aliases or [])]
    ticker_aliases = [a for a in (aliases or []) if a.isupper()]
    own = [n for n in items if symbol in (n.symbols or [])]
    own.sort(key=lambda n: (len(n.symbols or []) > 3, -n.created_at.timestamp()))
    out = CatalystAssessment(n_recent=len(own))
    best_rank = -1.0
    best_unverified: NewsItem | None = None
    for n in own:
        text = f"{n.headline}. {n.summary}"
        rel = issuer_relevance(symbol, text, keys, ticker_aliases)
        is_fresh = n.created_at >= fresh_since
        if rel == "foreign":
            out.n_foreign += 1
            continue
        roundup = len(n.symbols or []) > 3
        if is_fresh and not roundup:
            out.fresh_items.append(n)
        if rel == "unverified":
            out.n_unverified += 1
            if is_fresh and best_unverified is None:
                best_unverified = n
            continue
        if is_fresh:
            out.n_fresh += 1
        cat, pol, strength = resolve(classify_headline(text))
        if is_fresh and (cat in NEGATIVE or cat in CAUTION) and not roundup and cat not in out.flags:
            out.flags.append(cat)
            out.flag_sources[cat] = n.headline
        relevance_rank = strength if pol > 0 else (5 - strength if pol < 0 or cat in CAUTION else strength)
        if cat in NON_CATALYST:
            relevance_rank = min(relevance_rank, 2.0)
        rank = (10 if is_fresh else 0) + relevance_rank - (1.5 if roundup else 0)
        if rank > best_rank:
            best_rank = rank
            out.category, out.polarity, out.strength = cat, pol, strength
            out.fresh = is_fresh
            out.relevance = "verified"
            out.headline, out.source, out.url, out.published, out.summary = n.headline, n.source, n.url, n.created_at, n.summary
    # Nothing fresh and verified, but fresh items exist that may be about another company.
    if best_unverified is not None and not (out.fresh and out.relevance == "verified"):
        n = best_unverified
        g = resolve(classify_headline(f"{n.headline}. {n.summary}"))
        out.guess = (g[0], g[1], g[2], True)
        out.category, out.polarity, out.strength, out.fresh = "unverified", 0, 2.0, False
        out.relevance = "unverified"
        out.headline, out.source, out.url, out.published, out.summary = n.headline, n.source, n.url, n.created_at, n.summary
    return out


def apply_llm_secondary(c: CatalystAssessment, headline: str, about: str, impact: str, reason: str, materiality: str = "") -> CatalystAssessment:
    """Another fresh headline about the same stock. It can only add caution: a
    material negative item flags the stock (capping a positive catalyst); a
    positive one is noted but never raises the score."""
    if about != "yes" or headline == c.headline:
        return c
    if impact == "negative" and materiality != "low":
        if "ai_negative" not in c.flags:
            c.flags.append("ai_negative")
            c.flag_sources["ai_negative"] = headline
        c.ai_notes.append(f"other fresh news is negative: {reason or headline[:80]}")
    elif impact == "mixed" and materiality == "high":
        c.ai_notes.append(f"other fresh news is mixed: {reason or headline[:80]}")
    return c


def apply_llm(c: CatalystAssessment, about: str, impact: str, event: str, reason: str, materiality: str = "") -> CatalystAssessment:
    """Reconcile the model's reading of the chosen headline with the rules.

    The model can veto relevance, downgrade or dispute a rule reading, and turn
    an unexplained item into a modest positive (strength 3, below a rule-confirmed
    catalyst). It can never create a catalyst out of no headline.
    """
    c.llm_about, c.llm_impact, c.llm_event, c.llm_reason = about, impact, event, reason
    c.llm_materiality = materiality
    if not c.headline:
        return c
    if about == "no":
        for flag, src in list(c.flag_sources.items()):
            if src == c.headline and flag in c.flags:
                c.flags.remove(flag)
        c.category, c.polarity, c.strength, c.fresh, c.relevance = "unverified", 0, 2.0, False, "rejected"
        return c
    if c.relevance == "unverified":
        if about != "yes" or not c.guess:
            return c
        c.category, c.polarity, c.strength, c.fresh = c.guess
        c.relevance = "ai_verified"
        if c.category in NEGATIVE | CAUTION and c.category not in c.flags:
            c.flags.append(c.category)
            c.flag_sources[c.category] = c.headline
    if impact == "negative" and c.polarity >= 0:
        c.category, c.polarity, c.strength = "ai_negative", -1, 1.5
        if c.fresh and "ai_negative" not in c.flags:
            c.flags.append("ai_negative")
            c.flag_sources["ai_negative"] = c.headline
    elif impact == "positive" and c.polarity < 0:
        c.category, c.polarity, c.strength = "disputed", 0, 2.0
    elif impact == "mixed" and c.polarity > 0:
        c.category, c.polarity, c.strength = "mixed", 0, 2.0
    elif impact == "neutral" and c.polarity > 0:
        c.category, c.polarity, c.strength = "ai_neutral", 0, 2.5
    elif impact == "positive" and c.polarity == 0 and (c.category in NON_CATALYST or c.category == "earnings_unclear"):
        c.category, c.polarity, c.strength = "ai_positive", 1, 3.0
    if materiality == "low" and c.polarity > 0 and c.strength > 3.0:
        c.strength = 3.0   # positive but small news: never a top catalyst
        c.ai_notes.append("AI: positive but low materiality")
    return c
