"""Excel export of the full history (candidates, outcomes, follow-ups, runs)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .storage import Store

SHEETS = ("candidates", "outcomes", "followups", "runs", "evaluations")


def export_excel(store: Store, out_dir: Path, run_date: str | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "omi_history.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        if run_date:
            latest = store.table("candidates")
            latest = latest[(latest["run_date"] == run_date) & (latest["mode"] == "final")]
            latest.sort_values("rank").to_excel(xw, sheet_name="latest_scan", index=False)
        for name in SHEETS:
            df = store.table(name)
            if name == "candidates" and not df.empty:
                df = df.sort_values(["run_date", "mode", "rank"], ascending=[False, True, True])
            df.to_excel(xw, sheet_name=name, index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "B2"
            for col in ws.columns:
                width = max((len(str(c.value)) for c in col[:50] if c.value is not None), default=8)
                ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 8), 60)
    return path
