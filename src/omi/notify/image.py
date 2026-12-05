"""Report cards: the scan and the morning check drawn as one JPG for Telegram.

The image is written to a temporary folder by the caller, sent, and deleted; it is
never committed or uploaded as an artifact.
"""
from __future__ import annotations

import json
import textwrap
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

from ..analysis.classify import CATEGORY_LABELS, MOMENTUM_LABELS  # noqa: E402
from ..timeutil import ANKARA, to_et  # noqa: E402

W = 1080                 # px; Telegram shows photos up to 1280 px wide
PAD = 36
BG = "#ffffff"
INK = "#1d2330"
MUTED = "#6b7280"
LINE = "#e5e7eb"
HEAD_BG = "#111827"
GREEN, AMBER, RED, BLUE = "#15803d", "#b45309", "#b91c1c", "#1d4ed8"
VERDICT_COLOR = {"Candidate": GREEN, "Watch": AMBER, "Avoid": RED, "Pass": MUTED}
TONE_COLOR = {"Supportive": GREEN, "Neutral": AMBER, "Hostile": RED}
LAYER_NAMES = [("price", "Price"), ("volume", "Volume"), ("catalyst", "News"), ("market", "Market"),
               ("risk", "Risk"), ("execution", "Exec")]


def _sgn(x, nd=1, suffix="%"):
    return "n/a" if x is None else f"{x:+.{nd}f}{suffix}"


def _col(x):
    return MUTED if x is None else (GREEN if x > 0 else RED if x < 0 else MUTED)


def _list(v):
    if isinstance(v, list):
        return v
    try:
        return json.loads(v) if v else []
    except (TypeError, ValueError):
        return [str(v)]


def _clip(text: str, n: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "..."


@dataclass
class Card:
    """Two-pass layout: queue drawing ops with heights, then render at the final size."""
    ops: list = field(default_factory=list)
    y: float = 0.0

    def space(self, h):
        self.y += h

    def add(self, h, fn):
        self.ops.append((self.y, fn))
        self.y += h

    def render(self, path: Path, quality: int = 88) -> Path:
        height = int(self.y + PAD)
        fig = plt.figure(figsize=(W / 100, height / 100), dpi=100)
        fig.patch.set_facecolor(BG)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(height, 0)
        ax.axis("off")
        for y, fn in self.ops:
            fn(ax, y)
        fig.savefig(path, format="jpg", dpi=100, facecolor=BG, pil_kwargs={"quality": quality, "optimize": True})
        plt.close(fig)
        return path


def _text(x, s, size=15, color=INK, weight="normal", ha="left", family=None):
    def fn(ax, y):
        ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va="top", family=family)
    return fn


def _pill(x, w, h, s, color, size=13, fg="white"):
    def fn(ax, y):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8", fc=color, ec="none"))
        ax.text(x + w / 2, y + h / 2, s, fontsize=size, color=fg, fontweight="bold", ha="center", va="center")
    return fn


def _rule(color=LINE):
    def fn(ax, y):
        ax.plot([PAD, W - PAD], [y, y], color=color, lw=1)
    return fn


def _multi(*fns):
    def fn(ax, y):
        for f in fns:
            f(ax, y)
    return fn


def _width(ax, t) -> float:
    """Rendered width of a text artist in data units (= pixels here)."""
    r = ax.figure.canvas.get_renderer()
    bb = t.get_window_extent(renderer=r)
    return bb.width * (W / ax.figure.bbox.width)


def _segments(x0, parts, size=14, gap=0):
    """Inline coloured fragments on one line, each placed after the measured previous one."""
    def fn(ax, y):
        x = x0
        for text, color, weight in parts:
            t = ax.text(x, y, text, fontsize=size, color=color, fontweight=weight, ha="left", va="top")
            x += _width(ax, t) + gap
    return fn


def _title_row(rank: str, color: str, symbol: str, score: str, pct_text: str, pct_color: str, right: str):
    """[rank] SYMBOL [score] +x.x%            right-aligned label."""
    def fn(ax, y):
        ax.add_patch(FancyBboxPatch((PAD, y), 36, 34, boxstyle="round,pad=0,rounding_size=8", fc=color, ec="none"))
        ax.text(PAD + 18, y + 17, rank, fontsize=15, color="white", fontweight="bold", ha="center", va="center")
        t = ax.text(PAD + 52, y, symbol, fontsize=22, fontweight="bold", color=INK, va="top")
        x = PAD + 52 + _width(ax, t) + 14
        ax.add_patch(FancyBboxPatch((x, y + 2), 64, 30, boxstyle="round,pad=0,rounding_size=8", fc=color, ec="none"))
        ax.text(x + 32, y + 17, score, fontsize=15, color="white", fontweight="bold", ha="center", va="center")
        ax.text(x + 80, y, pct_text, fontsize=20, color=pct_color, fontweight="bold", va="top")
        ax.text(W - PAD, y + 4, right, fontsize=12, color=MUTED, ha="right", va="top")
    return fn


def _layer_bars(x, layers: dict):
    """Six mini bars, 1-5 scale."""
    def fn(ax, y):
        bw, gap = 136, 16
        for i, (key, label) in enumerate(LAYER_NAMES):
            v = float(layers.get(key) or 0)
            bx = x + i * (bw + gap)
            ax.text(bx, y, label, fontsize=11, color=MUTED, va="top")
            ax.text(bx + bw, y, f"{v:.1f}/5", fontsize=11, color=INK, ha="right", va="top", fontweight="bold")
            ax.add_patch(Rectangle((bx, y + 20), bw, 9, fc=LINE, ec="none"))
            c = GREEN if v >= 4 else AMBER if v >= 3 else RED
            ax.add_patch(Rectangle((bx, y + 20), bw * max(0.0, min(v, 5)) / 5, 9, fc=c, ec="none"))
    return fn


def _header(card: Card, title: str, subtitle: str):
    h = 96

    def band(ax, y):
        ax.add_patch(Rectangle((0, y), W, h, fc=HEAD_BG, ec="none"))
        ax.text(PAD, y + 22, title, fontsize=24, color="white", fontweight="bold", va="top")
        ax.text(PAD, y + 60, subtitle, fontsize=13, color="#cbd5e1", va="top")
    card.add(h, band)
    card.space(22)


def _section(card: Card, title: str, color=INK):
    card.space(12)
    card.add(30, _text(PAD, title.upper(), size=14, color=color, weight="bold"))
    card.add(12, _rule())


LABEL_X = PAD + 52        # label column
TEXT_X = PAD + 52 + 86    # text column, after the longest label ("Levels")


def _wrapped(card: Card, label: str, text: str, width_chars: int = 104, max_lines: int = 2, size=13, color=INK,
             x_label: float = LABEL_X, x_text: float = TEXT_X):
    all_lines = textwrap.wrap(text, width_chars)
    lines = all_lines[:max_lines]
    if not lines:
        return
    if len(all_lines) > max_lines:
        lines[-1] = _clip(lines[-1] + " ...", width_chars)
    for i, line in enumerate(lines):
        card.add(22, _multi(_text(x_label, label if i == 0 else "", size=size, color=MUTED, weight="bold"),
                            _text(x_text, line, size=size, color=color)))


# --------------------------------------------------------------------------- scan card
def scan_card(res, cfg: dict, path: Path) -> Path:
    targets = cfg["trade_plan"]["targets_pct"]
    stop = cfg["trade_plan"]["stop_pct"]
    card = Card()
    when = to_et(res.now)
    title = ("Closing scan" if res.mode == "final" else "Early alert") + f"  {res.session.day:%a %d %b %Y}"
    thru = f", data through {to_et(res.data_through):%H:%M} ET" if res.data_through else ""
    _header(card, title, f"Run {when:%H:%M} ET / {when.astimezone(ANKARA):%H:%M} Ankara{thru}  |  "
                         f"{res.n_universe:,} scanned, {res.n_prefiltered} analysed, {res.n_scored} in range")

    # market strip
    m = res.market
    tone = m.tone
    card.add(40, _multi(
        _pill(PAD, 150, 32, tone, TONE_COLOR.get(tone, MUTED), size=14),
        _segments(PAD + 170, [
            ("SPY ", MUTED, "normal"), (_sgn(m.spy_pct, 2), _col(m.spy_pct), "bold"),
            ("     QQQ ", MUTED, "normal"), (_sgn(m.qqq_pct, 2), _col(m.qqq_pct), "bold"),
            ("     IWM ", MUTED, "normal"), (_sgn(m.iwm_pct, 2), _col(m.iwm_pct), "bold"),
            ("     VIXY ", MUTED, "normal"), (_sgn(m.vixy_pct), _col(-(m.vixy_pct or 0)) if m.vixy_pct is not None else MUTED, "bold"),
        ], size=15),
    ))
    if m.sector_pcts:
        ranked = sorted(m.sector_pcts.items(), key=lambda kv: kv[1], reverse=True)
        lead = ", ".join(f"{k} {v:+.1f}%" for k, v in ranked[:3])
        lag = ", ".join(f"{k} {v:+.1f}%" for k, v in ranked[-2:])
        regime = f"   Regime: {res.regime}" if getattr(res, "regime", None) else ""
        card.add(30, _text(PAD, f"Leading {lead}   |   Lagging {lag}{regime}", size=13, color=MUTED))
    card.space(10)

    rows = res.rows
    cands = [r for r in rows if r["verdict"] == "Candidate"]
    watch = [r for r in rows if r["verdict"] == "Watch"] if res.mode == "final" else []
    avoid = sorted([r for r in rows if r["verdict"] == "Avoid"], key=lambda r: -(r.get("dollar_volume") or 0))[:5] if res.mode == "final" else []

    _section(card, "Top opportunities" if cands else "No candidate today", GREEN if cands else MUTED)
    if not cands:
        card.add(30, _text(PAD, "Nothing met the candidate bar. Not every day needs a trade.", size=14, color=MUTED))
    for i, r in enumerate(cands, 1):
        mt = MOMENTUM_LABELS.get(r["momentum_type"], r["momentum_type"]).split(" ", 2)[-1]
        cat = CATEGORY_LABELS.get(r["category"], r["category"])
        card.add(46, _title_row(str(i), GREEN, r["symbol"], f"{r['score']:.0f}", _sgn(r["pct"]), _col(r["pct"]),
                                f"{cat}  |  {mt}"))
        stats = []
        for key, fmt in (("rvol", "RVOL {:.1f}x"), ("vwap_dist_pct", "VWAP {:+.1f}%"), ("close_location", "range {:.2f}"),
                         ("rsi_daily", "RSI {:.0f}"), ("atr_pct", "ATR {:.1f}%"), ("spread_bps", "spread {:.0f}bp"),
                         ("gap_p90_pct", "gap p90 {:.1f}%")):
            if r.get(key) is not None:
                stats.append(fmt.format(r[key]))
        card.add(26, _text(PAD + 52, "   ".join(stats), size=13, color=INK))
        card.add(42, _layer_bars(PAD + 52, {k: r.get("s_" + k) for k, _ in LAYER_NAMES}))
        pros = _list(r.get("pros"))
        if pros:
            _wrapped(card, "Why", "; ".join(pros[:3]), max_lines=2, color=GREEN)
        if r.get("headline"):
            t = ""
            if r.get("headline_time"):
                t = f" ({to_et(datetime.fromisoformat(r['headline_time'])):%b %d %H:%M} ET)"
            _wrapped(card, "News", _clip(r["headline"], 150) + t, max_lines=2)
        if r.get("llm_impact"):
            _wrapped(card, "AI", f"{r['llm_impact']}" + (f", {r['llm_materiality']}" if r.get("llm_materiality") else "")
                     + f": {r.get('llm_reason') or ''}", max_lines=1, color=BLUE)
        cons = _list(r.get("cons"))
        if cons:
            _wrapped(card, "Risk", "; ".join(cons[:3]), max_lines=2, color=RED)
        p = r["price"]
        levels = "   ".join(f"+{t}% {p * (1 + t / 100):.2f}" for t in targets) + f"   stop -{stop}% {p * (1 - stop / 100):.2f}"
        card.add(26, _multi(_text(LABEL_X, "Levels", size=13, color=MUTED, weight="bold"),
                            _segments(TEXT_X, [(f"from {p:.2f}:   ", INK, "bold"), (levels, INK, "normal")], size=13)))
        card.space(8)
        card.add(12, _rule())

    if watch:
        card.space(6)
        _section(card, "Watch only", AMBER)
        for r in watch:
            why = (_list(r.get("vetoes")) or _list(r.get("cons")) or [""])[0]
            card.add(28, _multi(
                _text(PAD, r["symbol"], size=15, weight="bold"),
                _text(PAD + 90, f"{r['score']:.0f}", size=15, color=AMBER, weight="bold"),
                _text(PAD + 140, _sgn(r["pct"]), size=15, color=_col(r["pct"]), weight="bold"),
                _text(PAD + 230, _clip(why, 86), size=13, color=MUTED),
            ))
    if avoid:
        card.space(10)
        _section(card, "Avoid", RED)
        for r in avoid:
            v = _list(r.get("vetoes"))
            card.add(28, _multi(
                _text(PAD, r["symbol"], size=15, weight="bold"),
                _text(PAD + 140, _sgn(r["pct"]), size=15, color=_col(r["pct"]), weight="bold"),
                _text(PAD + 230, _clip("; ".join(v[:2]), 86), size=13, color=MUTED),
            ))

    card.space(10)
    _section(card, "Next session", INK)
    nxt = res.next_session
    if nxt:
        line = f"{nxt.day:%a %d %b}" + (f", early close {nxt.close:%H:%M} ET" if nxt.early_close else "")
        card.add(26, _text(PAD, line, size=14, weight="bold"))
    left = dict(x_label=PAD, x_text=PAD + 100, width_chars=96)
    if res.macro_events:
        _wrapped(card, "Macro", "; ".join(res.macro_events), max_lines=2, **left)
    else:
        _wrapped(card, "Macro", "no high-impact event on file (add CPI/jobs dates to events.yaml)", max_lines=1, color=MUTED, **left)
    if res.earnings_watch:
        _wrapped(card, "Earnings", ", ".join(res.earnings_watch[:10]), max_lines=2, **left)
    if res.correlated:
        _wrapped(card, "Same bet", ", ".join(f"{a}/{b} ({rho:.2f})" for a, b, rho in res.correlated[:5]), max_lines=2, color=AMBER, **left)
    for n in res.notes[:3]:
        _wrapped(card, "Note", n, max_lines=2, color=MUTED, **left)
    card.space(14)
    card.add(22, _text(PAD, "Decision aid only, not trade advice. Scores are unvalidated until outcome tracking builds a record.",
                       size=11, color=MUTED))
    return card.render(path)


RESULT_WORDS = {"target": "hit target", "target_gap": "gapped past target", "stop": "stopped out",
                "stop_gap": "gapped below stop", "close": "held to close", "missing_data": "no data"}


def _result_words(result: str | None, phase: str | None) -> str:
    words = RESULT_WORDS.get(result or "", result or "n/a")
    if phase in ("premarket", "after_hours"):
        words += f" ({phase.replace('_', '-')})"
    return words


# --------------------------------------------------------------------------- morning card
def followup_card(fr, cfg: dict, path: Path) -> Path:
    card = Card()
    _header(card, f"Morning check  {fr.today}", f"Picks from the {fr.run_date} closing scan, premarket vs that close (IEX trades)")
    card.add(36, _segments(PAD, [("SPY premarket ", MUTED, "normal"), (_sgn(fr.spy_gap, 2), _col(fr.spy_gap), "bold"),
                                 ("     QQQ premarket ", MUTED, "normal"), (_sgn(fr.qqq_gap, 2), _col(fr.qqq_gap), "bold")], size=15))
    _section(card, "Last night's picks")
    if not fr.items:
        card.add(28, _text(PAD, "No candidates or watch names in the last closing scan.", size=14, color=MUTED))
    sub = dict(x_label=PAD + 50, x_text=PAD + 150, width_chars=100)
    for it in fr.items:
        color = VERDICT_COLOR.get(it.verdict, MUTED)
        px = f"{it.premarket:.2f}" if it.premarket else "n/a"
        main, *alerts = [p.strip() for p in it.status.split(";")]
        bad_main = "below" in main.lower() or "weak" in main.lower()
        card.add(36, _multi(
            _pill(PAD, 36, 28, it.verdict[0], color, size=13),
            _text(PAD + 50, it.symbol, size=17, weight="bold"),
            _text(PAD + 150, f"{(it.entry_close or 0):.2f}  ->  {px}", size=14),
            _text(PAD + 380, _sgn(it.gap_pct, 2), size=16, color=_col(it.gap_pct), weight="bold"),
            _text(PAD + 480, _clip(main, 52), size=13, color=RED if bad_main else INK),
        ))
        for a in alerts:
            _wrapped(card, "Alert", a, max_lines=2, color=RED, **sub)
        if it.earnings_today:
            _wrapped(card, "Alert", "earnings today", max_lines=1, color=RED, **sub)
        if it.news:
            _wrapped(card, "New", it.news, max_lines=2, **sub)
        if it.ai_note:
            _wrapped(card, "AI", it.ai_note, max_lines=1, color=BLUE, **sub)
        card.space(4)
    if fr.previous_outcomes:
        card.space(8)
        _section(card, f"How the {fr.previous_run_date} picks did")
        card.add(26, _multi(*[_text(x, h, size=12, color=MUTED, weight="bold") for x, h in
                              ((PAD, "Stock"), (PAD + 110, "Gap"), (PAD + 210, "High"), (PAD + 310, "Low"),
                               (PAD + 410, "Close"), (PAD + 520, "+0.5% plan"), (PAD + 720, "Net"))]))
        for o in fr.previous_outcomes:
            card.add(26, _multi(
                _text(PAD, f"{o['symbol']} ({o['verdict'][0]})", size=13, weight="bold"),
                _text(PAD + 110, _sgn(o.get("gap_pct"), 2), size=13, color=_col(o.get("gap_pct"))),
                _text(PAD + 210, _sgn(o.get("max_up_pct"), 2), size=13, color=_col(o.get("max_up_pct"))),
                _text(PAD + 310, _sgn(o.get("max_down_pct"), 2), size=13, color=_col(o.get("max_down_pct"))),
                _text(PAD + 410, _sgn(o.get("close_to_close_pct"), 2), size=13, color=_col(o.get("close_to_close_pct"))),
                _text(PAD + 520, _clip(_result_words(o.get("result_05"), o.get("phase_05")), 30), size=13),
                _text(PAD + 720, _sgn(o.get("net_05"), 2), size=13, color=_col(o.get("net_05")), weight="bold"),
            ))
    card.space(14)
    card.add(22, _text(PAD, "Yesterday's signal is not today's signal. Recheck opening liquidity before acting.", size=11, color=MUTED))
    return card.render(path)
