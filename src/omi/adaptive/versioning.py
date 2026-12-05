"""Strategy identity: version label, settings hash, code commit.

The strategy is every config section except the operational ones. A frozen
copy of each version lives in config/strategy_versions/v<version>.yaml. If the
active settings differ from the frozen copy, runs are labelled
"<version>+modified" so results produced by different rules never get mixed.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import yaml

from ..config import ROOT

OPERATIONAL = {"schedule", "notify", "alerts", "review", "observation"}
VERSIONS_DIR = ROOT / "config" / "strategy_versions"


def strategy_settings(raw: dict) -> dict:
    return {k: v for k, v in raw.items() if k not in OPERATIONAL}


def settings_hash(raw: dict) -> str:
    blob = json.dumps(strategy_settings(raw), sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def git_sha() -> str:
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha[:10]
    try:
        return subprocess.run(["git", "rev-parse", "--short=10", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, timeout=5).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


@dataclass
class StrategyIdentity:
    version: str          # e.g. "1.0" or "1.0+modified"
    config_hash: str
    git_sha: str
    frozen_hash: str | None

    @property
    def modified(self) -> bool:
        return self.version.endswith("+modified")


def identify(raw: dict, versions_dir: Path = VERSIONS_DIR) -> StrategyIdentity:
    version = str((raw.get("strategy") or {}).get("version", "0"))
    h = settings_hash(raw)
    frozen_path = versions_dir / f"v{version}.yaml"
    frozen_hash = None
    if frozen_path.exists():
        frozen_hash = settings_hash(yaml.safe_load(frozen_path.read_text(encoding="utf-8")))
    label = version if frozen_hash == h else f"{version}+modified"
    return StrategyIdentity(version=label, config_hash=h, git_sha=git_sha(), frozen_hash=frozen_hash)


def freeze(raw: dict, versions_dir: Path = VERSIONS_DIR, note: str = "") -> Path:
    """Write the frozen copy for the current version. Refuses to overwrite a different one."""
    version = str((raw.get("strategy") or {}).get("version", "0"))
    path = versions_dir / f"v{version}.yaml"
    versions_dir.mkdir(parents=True, exist_ok=True)
    if path.exists() and settings_hash(yaml.safe_load(path.read_text(encoding="utf-8"))) != settings_hash(raw):
        raise FileExistsError(f"{path.name} already exists with different settings; bump strategy.version instead")
    header = f"# Frozen strategy v{version}. Do not edit: create a new version instead.\n"
    if note:
        header += f"# {note}\n"
    path.write_text(header + yaml.safe_dump(strategy_settings(raw), sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path
