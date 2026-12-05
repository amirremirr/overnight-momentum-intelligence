"""Command-line entry point.

  python -m omi scan --mode final --scheduled     closing scan (GitHub Actions)
  python -m omi scan --mode early --scheduled     mid-afternoon alert pass
  python -m omi followup --scheduled              next-morning premarket check
  python -m omi outcomes --scheduled              evaluate past picks (+ weekly scorecard)
  python -m omi weekly                            send the scorecard now
  python -m omi evaluate                          Stage 2 evaluation report now (changes nothing)
  python -m omi freeze-strategy --note "..."      write config/strategy_versions/v<version>.yaml
  python -m omi export                            write exports/omi_history.xlsx
  python -m omi test-telegram                     send a test message
  python -m omi demo                              full run on synthetic data, no keys needed
"""
from __future__ import annotations

import argparse
import logging
import sys
import tempfile
import traceback
from datetime import datetime, time, timedelta
from pathlib import Path

from .config import Config, load_config
from .export import export_excel
from .notify import image as image_cards
from .notify import report
from .notify.email import send_email
from .notify.telegram import Telegram
from .scan import persist, run_scan
from .storage import Store
from .timeutil import ET, now_et, within_window
from .tracking import run_followup, run_outcomes, weekly_stats

log = logging.getLogger("omi")


# --------------------------------------------------------------------------- plumbing
def build_providers(cfg: Config):
    from .data.alpaca import AlpacaClient
    from .data.finnhub import FinnhubClient

    s = cfg.secrets
    if not (s.alpaca_key and s.alpaca_secret):
        sys.exit("ALPACA_API_KEY and ALPACA_API_SECRET are required (or run `python -m omi demo`).")
    md = AlpacaClient(s.alpaca_key, s.alpaca_secret, cfg.free_plan, cfg["data"]["sip_delay_minutes"])
    fund = FinnhubClient(s.finnhub_key) if s.finnhub_key else None
    if fund is None:
        log.warning("FINNHUB_API_KEY not set: no market cap, industry or earnings dates")
    return md, fund


class Notifier:
    def __init__(self, cfg: Config, dry_run: bool = False):
        self.cfg = cfg
        self.dry_run = dry_run
        s = cfg.secrets
        n = cfg["notify"]
        self.tg = Telegram(s.telegram_token, s.telegram_chat_id) if (n.get("telegram") and s.telegram_token and s.telegram_chat_id) else None
        self.email = bool(n.get("email") and s.smtp_host)

    def send(self, text: str, subject: str, attachment: Path | None = None, force_attach: bool = False,
             image=None, caption: str = "") -> None:
        """Deliver a report. `image` is an optional callable(path) -> path that draws
        the report card; it is rendered into a temporary folder, sent, and deleted
        with the folder (never written to the repo, the data branch or artifacts)."""
        n = self.cfg["notify"]
        want_image = image is not None and n.get("image", True)
        want_text = n.get("text", True) or not want_image
        if self.dry_run or (self.tg is None and not self.email):
            print(report_to_plain(text))
            if want_image:
                with tempfile.TemporaryDirectory(prefix="omi_card_") as tmp:
                    p = image(Path(tmp) / "omi_report.jpg")
                    print(f"[report card rendered: {p.stat().st_size // 1024} KB, deleted]")
            if not self.dry_run:
                log.warning("No notification channel configured; printed report instead")
            return
        errors = []
        if self.tg:
            if want_image:
                try:
                    with tempfile.TemporaryDirectory(prefix="omi_card_") as tmp:
                        self.tg.send_photo(image(Path(tmp) / "omi_report.jpg"), caption or subject)
                except Exception as exc:  # noqa: BLE001
                    log.warning("report card failed, sending text only: %s", exc)
                    want_text = True
            try:
                if want_text:
                    self.tg.send(text)
                if attachment and (force_attach or n.get("attach_excel")):
                    self.tg.send_document(attachment, caption=subject)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"telegram: {exc}")
        if self.email:
            try:
                send_email(self.cfg.secrets, subject, text, attachment)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"email: {exc}")
        if errors:
            raise RuntimeError("; ".join(errors))


def report_to_plain(text: str) -> str:
    import html
    import re

    return html.unescape(re.sub(r"<[^>]+>", "", text))


def guard(cfg: Config, store: Store, mode: str, now: datetime, scheduled: bool, force: bool) -> bool:
    """For scheduled runs: only inside the ET window, and only once per day."""
    if force or not scheduled:
        return True
    win = cfg["schedule"][mode]
    if not within_window(now, win["start"], win["end"]):
        log.info("outside the %s window (%s-%s ET, now %s); skipping", mode, win["start"], win["end"], now.strftime("%H:%M"))
        return False
    if store.run_completed(now.date().isoformat(), mode):
        log.info("%s already completed for %s; skipping duplicate trigger", mode, now.date())
        return False
    return True


# --------------------------------------------------------------------------- commands
def cmd_scan(cfg, md, fund, store, notifier, now, mode) -> None:
    run_id = store.start_run(now.date().isoformat(), mode)
    try:
        res = run_scan(cfg, md, fund, store, now, mode)
        if res is None:
            store.finish_run(run_id, "skipped", notes="not a trading day")
            return
        persist(store, res, run_id)
        ident = res.identity
        store.finish_run(
            run_id, "ok", run_date=res.run_date, n_scanned=res.n_universe, n_scored=res.n_scored,
            strategy_version=ident.version if ident else None, config_hash=ident.config_hash if ident else None,
            git_sha=ident.git_sha if ident else None, regime=res.regime, n_observations=len(res.observations),
            data_through=res.data_through.isoformat() if res.data_through else None,
        )
        if mode == "early":
            strong = [r for r in res.rows if r["verdict"] == "Candidate" and r["score"] >= cfg["alerts"]["early_alert_min_score"]]
            if not strong:
                log.info("early scan: nothing above the alert threshold")
                return
            res.rows = strong
        xlsx = export_excel(store, cfg.export_dir, res.run_date) if mode == "final" else None
        subject = f"OMI {'closing scan' if mode == 'final' else 'early alert'} {res.run_date}"
        picks = [f"{r['symbol']} {r['score']:.0f}" for r in res.rows if r["verdict"] == "Candidate"]
        caption = f"{'Closing scan' if mode == 'final' else 'Early alert'} {res.session.day:%a %d %b}: " + (", ".join(picks) or "no candidate")
        notifier.send(report.scan_report(res, cfg.raw), subject, xlsx,
                      image=lambda p: image_cards.scan_card(res, cfg.raw, p), caption=caption)
    except Exception:
        store.finish_run(run_id, "error", notes=traceback.format_exc()[-1500:])
        raise


def cmd_followup(cfg, md, fund, store, notifier, now) -> None:
    run_id = store.start_run(now.date().isoformat(), "followup")
    fr = run_followup(cfg, md, fund, store, now, run_id=run_id)
    if fr is None:
        store.finish_run(run_id, "skipped", notes="no trading day or no prior scan")
        return
    store.finish_run(run_id, "ok")
    alerts = [i.symbol for i in fr.items if ";" in i.status or "Below" in i.status]
    caption = f"Morning check {fr.today}" + (f": check {', '.join(alerts)}" if alerts else "")
    notifier.send(report.followup_report(fr, cfg.raw), f"OMI morning check {fr.today}",
                  image=lambda p: image_cards.followup_card(fr, cfg.raw, p), caption=caption)


def cmd_outcomes(cfg, md, store, notifier, now) -> None:
    from .adaptive.evaluator import sessions_since_last_evaluation
    from .adaptive.observer import run_observation_outcomes

    run_id = store.start_run(now.date().isoformat(), "outcomes")
    done = run_outcomes(cfg, md, store, now)
    obs_done = run_observation_outcomes(cfg, md, store, now)
    store.finish_run(run_id, "ok", notes=f"scored: {', '.join(done) or 'nothing'}; observations: {', '.join(obs_done) or 'nothing'}")
    every = int((cfg.get("review") or {}).get("evaluate_every_trading_days", 5))
    if sessions_since_last_evaluation(store) >= every:
        cmd_evaluate(cfg, store, notifier)


def cmd_evaluate(cfg, store, notifier) -> None:
    """Stage 2 review: report only, never changes settings."""
    from .adaptive import reporting
    from .adaptive.evaluator import evaluate

    ev = evaluate(store, cfg.get("review") or {}, since=store.last_evaluation_end())
    path = reporting.write_workbook(ev, cfg.export_dir)
    notifier.send(reporting.telegram_text(ev), f"OMI evaluation {ev.period_end}", path, force_attach=True)
    if ev.health["history_observations"]:
        reporting.record(store, ev)   # an empty report must not move the start of the next review window


def cmd_weekly(cfg, store, notifier, now) -> None:
    since = (now.date() - timedelta(days=7)).isoformat()
    week = weekly_stats(store, since)
    total = weekly_stats(store)
    text = report.weekly_report(week, since, cfg.raw)
    if not total.empty:
        text += "\n\n" + report.weekly_report(total, "start", cfg.raw).replace("Weekly scorecard", "All-time scorecard")
    xlsx = export_excel(store, cfg.export_dir)
    notifier.send(text, f"OMI weekly scorecard {now.date()}", xlsx)


def cmd_demo(cfg: Config, send: bool) -> None:
    from .data.demo import DemoMarket

    tmp = Path(tempfile.mkdtemp(prefix="omi_demo_"))
    store = Store(tmp / "demo.sqlite")
    cfg.export_dir = tmp
    day = now_et().date()
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    scan_now = datetime.combine(day, time(15, 40), tzinfo=ET)
    md = DemoMarket(day, scan_now)
    notifier = Notifier(cfg, dry_run=not send)
    print("=" * 70 + "\nDEMO: synthetic data, invented tickers\n" + "=" * 70)
    cmd_scan(cfg, md, md, store, notifier, scan_now, "final")
    nxt = next(s.day for s in md.sessions if s.day > day)
    fu_now = datetime.combine(nxt, time(9, 10), tzinfo=ET)
    md2 = DemoMarket(day, scan_now)
    md2.now = fu_now
    print("\n" + "=" * 70)
    cmd_followup(cfg, md2, md2, store, notifier, fu_now)
    path = export_excel(store, tmp, day.isoformat())
    print(f"\nDemo database: {store.path}\nDemo Excel: {path}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="omi", description="Overnight Momentum Intelligence")
    sub = p.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("scan")
    sc.add_argument("--mode", choices=["final", "early"], default="final")
    for name in ("followup", "outcomes"):
        sub.add_parser(name)
    for sp in [sc, sub.choices["followup"], sub.choices["outcomes"]]:
        sp.add_argument("--scheduled", action="store_true", help="enforce the ET time window and run once per day")
        sp.add_argument("--force", action="store_true", help="ignore the window and duplicate check")
        sp.add_argument("--dry-run", action="store_true", help="print instead of sending")
    sub.add_parser("weekly").add_argument("--dry-run", action="store_true")
    sub.add_parser("evaluate").add_argument("--dry-run", action="store_true")
    sub.add_parser("freeze-strategy").add_argument("--note", default="")
    sub.add_parser("export")
    sub.add_parser("test-telegram")
    sub.add_parser("demo").add_argument("--send", action="store_true", help="also send the demo report to Telegram")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    if args.cmd == "demo":
        cmd_demo(cfg, args.send)
        return
    store = Store(cfg.db_path)
    now = now_et()
    if args.cmd == "freeze-strategy":
        from .adaptive.versioning import freeze

        print(freeze(cfg.raw, note=args.note))
        return
    if args.cmd == "export":
        print(export_excel(store, cfg.export_dir))
        return
    if args.cmd == "test-telegram":
        Notifier(cfg).send("<b>OMI test</b>\nTelegram delivery works.", "OMI test")
        return
    notifier = Notifier(cfg, dry_run=getattr(args, "dry_run", False))
    if args.cmd == "weekly":
        cmd_weekly(cfg, store, notifier, now)
        return
    if args.cmd == "evaluate":
        cmd_evaluate(cfg, store, notifier)
        return

    mode = args.mode if args.cmd == "scan" else args.cmd
    if mode == "early" and not cfg["alerts"].get("early_scan_enabled", True):
        log.info("early scan disabled in config")
        return
    if not guard(cfg, store, mode, now, args.scheduled, args.force):
        return
    md, fund = build_providers(cfg)
    try:
        if args.cmd == "scan":
            cmd_scan(cfg, md, fund, store, notifier, now, args.mode)
        elif args.cmd == "followup":
            cmd_followup(cfg, md, fund, store, notifier, now)
        elif args.cmd == "outcomes":
            cmd_outcomes(cfg, md, store, notifier, now)
    except Exception as exc:
        try:
            if notifier.tg:
                notifier.tg.send(f"<b>OMI {mode} failed</b>\n{report.e(str(exc))[:800]}\nSee the GitHub Actions log.")
        finally:
            raise


if __name__ == "__main__":
    main()
