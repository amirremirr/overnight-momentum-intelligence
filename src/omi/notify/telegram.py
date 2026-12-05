"""Telegram Bot API delivery (HTML parse mode, 4096-char chunks, document upload)."""
from __future__ import annotations

import logging
from pathlib import Path

import requests

log = logging.getLogger(__name__)
LIMIT = 4000


def split_message(text: str, limit: int = LIMIT) -> list[str]:
    """Split on blank lines, then lines, keeping <pre> blocks intact where possible."""
    if len(text) <= limit:
        return [text]
    parts, cur = [], ""
    for block in text.split("\n\n"):
        candidate = f"{cur}\n\n{block}" if cur else block
        if len(candidate) <= limit:
            cur = candidate
            continue
        if cur:
            parts.append(cur)
        if len(block) <= limit:
            cur = block
            continue
        cur = ""
        for line in block.split("\n"):
            cand = f"{cur}\n{line}" if cur else line
            if len(cand) > limit:
                parts.append(cur)
                cur = line[:limit]
            else:
                cur = cand
    if cur:
        parts.append(cur)
    return parts


class Telegram:
    def __init__(self, token: str, chat_id: str):
        self.base = f"https://api.telegram.org/bot{token}"
        self.chat_id = chat_id

    def send(self, text: str) -> None:
        for chunk in split_message(text):
            r = requests.post(
                f"{self.base}/sendMessage",
                json={
                    "chat_id": self.chat_id,
                    "text": chunk,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=30,
            )
            if r.status_code != 200:
                # Fall back to plain text if the HTML was rejected.
                log.warning("Telegram HTML send failed (%s): %s", r.status_code, r.text[:200])
                r = requests.post(
                    f"{self.base}/sendMessage",
                    json={"chat_id": self.chat_id, "text": _strip_tags(chunk)},
                    timeout=30,
                )
                r.raise_for_status()

    def send_photo(self, path: Path, caption: str = "") -> None:
        """Send a JPG as a photo (shown inline). Falls back to a document if Telegram
        rejects the photo (e.g. size limits)."""
        with open(path, "rb") as fh:
            r = requests.post(
                f"{self.base}/sendPhoto",
                data={"chat_id": self.chat_id, "caption": caption[:1000]},
                files={"photo": (path.name, fh, "image/jpeg")},
                timeout=60,
            )
        if r.status_code != 200:
            log.warning("sendPhoto failed (%s): %s; sending as a file", r.status_code, r.text[:200])
            self.send_document(path, caption)

    def send_document(self, path: Path, caption: str = "") -> None:
        with open(path, "rb") as fh:
            r = requests.post(
                f"{self.base}/sendDocument",
                data={"chat_id": self.chat_id, "caption": caption[:1000]},
                files={"document": (path.name, fh)},
                timeout=60,
            )
        r.raise_for_status()


def _strip_tags(text: str) -> str:
    import html
    import re

    return html.unescape(re.sub(r"<[^>]+>", "", text))
