"""Configuration loading: YAML file plus secrets from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Secrets:
    alpaca_key: str | None = None
    alpaca_secret: str | None = None
    finnhub_key: str | None = None
    openai_key: str | None = None
    telegram_token: str | None = None
    telegram_chat_id: str | None = None
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_user: str | None = None
    smtp_password: str | None = None
    email_to: str | None = None
    email_from: str | None = None

    @classmethod
    def from_env(cls) -> "Secrets":
        g = os.environ.get
        return cls(
            alpaca_key=g("ALPACA_API_KEY"),
            alpaca_secret=g("ALPACA_API_SECRET"),
            finnhub_key=g("FINNHUB_API_KEY"),
            openai_key=g("OPENAI_API_KEY"),
            telegram_token=g("TELEGRAM_BOT_TOKEN"),
            telegram_chat_id=g("TELEGRAM_CHAT_ID"),
            smtp_host=g("SMTP_HOST"),
            smtp_port=int(g("SMTP_PORT") or 587),
            smtp_user=g("SMTP_USER"),
            smtp_password=g("SMTP_PASSWORD"),
            email_to=g("EMAIL_TO"),
            email_from=g("EMAIL_FROM") or g("SMTP_USER"),
        )


@dataclass
class Config:
    raw: dict[str, Any]
    events: list[dict[str, Any]] = field(default_factory=list)
    secrets: Secrets = field(default_factory=Secrets)
    db_path: Path = ROOT / "data" / "omi.sqlite"
    export_dir: Path = ROOT / "exports"

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    @property
    def free_plan(self) -> bool:
        return str(self.raw["data"].get("alpaca_plan", "free")).lower() != "paid"


def _load_dotenv(path: Path) -> None:
    """Minimal .env support for local runs; real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if v.strip() and k.strip() not in os.environ:
            os.environ[k.strip()] = v.strip().strip('"').strip("'")


def load_config(path: str | Path | None = None, events_path: str | Path | None = None) -> Config:
    _load_dotenv(ROOT / ".env")
    path = Path(path or os.environ.get("OMI_CONFIG") or ROOT / "config" / "config.yaml")
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    events_path = Path(events_path or ROOT / "config" / "events.yaml")
    events: list[dict[str, Any]] = []
    if events_path.exists():
        with open(events_path, encoding="utf-8") as fh:
            events = (yaml.safe_load(fh) or {}).get("events", []) or []
    weights = raw["scoring"]["weights"]
    total = sum(weights.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"scoring.weights must sum to 1.0, got {total}")
    cfg = Config(raw=raw, events=events, secrets=Secrets.from_env())
    if os.environ.get("OMI_DB"):
        cfg.db_path = Path(os.environ["OMI_DB"])
    if os.environ.get("OMI_EXPORT_DIR"):
        cfg.export_dir = Path(os.environ["OMI_EXPORT_DIR"])
    return cfg
