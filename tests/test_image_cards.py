"""Report cards: valid JPGs within Telegram's photo limits, sent then deleted."""
from datetime import datetime
from pathlib import Path

import pytest
from PIL import Image

from omi.config import load_config
from omi.data.demo import DemoMarket
from omi.notify.image import followup_card, scan_card
from omi.scan import persist, run_scan
from omi.storage import Store
from omi.timeutil import ET

DAY = datetime(2026, 12, 4, 15, 40, tzinfo=ET)


@pytest.fixture
def scan_result(tmp_path):
    cfg = load_config()
    md = DemoMarket(DAY.date(), DAY)
    store = Store(tmp_path / "i.sqlite")
    res = run_scan(cfg, md, md, store, DAY, "final", checker=None)
    persist(store, res)
    return cfg, md, store, res


def _check_jpg(path: Path):
    with Image.open(path) as im:
        assert im.format == "JPEG"
        w, h = im.size
    assert w == 1080 and 400 < h and w + h <= 10000 and h / w <= 20      # Telegram photo limits
    assert path.stat().st_size < 10 * 1024 * 1024


def test_scan_card(scan_result, tmp_path):
    cfg, _, _, res = scan_result
    _check_jpg(scan_card(res, cfg.raw, tmp_path / "s.jpg"))


def test_followup_card(scan_result, tmp_path):
    from omi.tracking import run_followup

    cfg, md, store, _ = scan_result
    md.now = datetime(2026, 12, 7, 9, 10, tzinfo=ET)
    fr = run_followup(cfg, md, md, store, md.now, checker=None)
    _check_jpg(followup_card(fr, cfg.raw, tmp_path / "f.jpg"))


class FakeTelegram:
    def __init__(self, fail_photo=False):
        self.sent, self.photo_paths, self.fail_photo = [], [], fail_photo

    def send_photo(self, path, caption=""):
        if self.fail_photo:
            raise RuntimeError("boom")
        assert path.exists()
        self.photo_paths.append(path)
        self.sent.append(("photo", caption))

    def send(self, text):
        self.sent.append(("text", text[:20]))

    def send_document(self, path, caption=""):
        self.sent.append(("doc", caption))


def _notifier(cfg, tg):
    from omi.cli import Notifier

    n = Notifier(cfg)
    n.tg, n.email = tg, False
    return n


def test_card_is_sent_first_then_deleted(scan_result):
    cfg, _, _, res = scan_result
    tg = FakeTelegram()
    _notifier(cfg, tg).send("<b>report</b>", "subj", image=lambda p: scan_card(res, cfg.raw, p), caption="cap")
    assert [k for k, _ in tg.sent] == ["photo", "text"] and tg.sent[0][1] == "cap"
    assert not tg.photo_paths[0].exists() and not tg.photo_paths[0].parent.exists()   # temp folder removed


def test_image_only_mode_and_failure_fallback(scan_result):
    cfg, _, _, res = scan_result
    cfg.raw["notify"]["text"] = False
    tg = FakeTelegram()
    _notifier(cfg, tg).send("<b>report</b>", "subj", image=lambda p: scan_card(res, cfg.raw, p))
    assert [k for k, _ in tg.sent] == ["photo"]
    tg = FakeTelegram(fail_photo=True)
    _notifier(cfg, tg).send("<b>report</b>", "subj", image=lambda p: scan_card(res, cfg.raw, p))
    assert [k for k, _ in tg.sent] == ["text"]                                       # never lose the report


def test_card_never_written_to_repo_folders(scan_result):
    from omi.config import ROOT

    cfg, _, _, res = scan_result
    before = {p for p in ROOT.rglob("*.jpg") if ".git" not in p.parts}
    _notifier(cfg, FakeTelegram()).send("x", "s", image=lambda p: scan_card(res, cfg.raw, p))
    assert {p for p in ROOT.rglob("*.jpg") if ".git" not in p.parts} == before
