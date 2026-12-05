"""Optional, cheap language-model check of the news behind the shortlist.

One batched request per scan, only for the headlines that decide verdicts
(the top `max_items` stocks), cached by headline so a headline is never paid
for twice, and capped by a monthly budget. The model reads only the headline
and summary that were already fetched; it cannot add a catalyst that is not in
the text, and the rules engine stays in charge (see apply_llm_check in scan.py).
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass

import requests

log = logging.getLogger(__name__)

EVENTS = [
    "earnings", "guidance", "analyst_rating", "price_target", "contract", "product", "regulatory",
    "m_and_a", "share_offering", "legal", "insider_trade", "award", "management", "sector_or_macro", "other",
]

SYSTEM = (
    "You check news items for a US stock scanner. Use only the text given; no outside knowledge.\n"
    "about_company: is the item about the named US-listed company? 'no' if it is about another company "
    "that shares a name or ticker, or the company is only mentioned in passing.\n"
    "impact: likely effect of THIS item on that company's share price: positive, negative, mixed, or "
    "neutral (awards, honours, routine filings, insider sales, price-target tweaks with an unchanged "
    "rating, anything without a clear effect).\n"
    "reason: at most 12 words."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "about_company": {"type": "string", "enum": ["yes", "no", "unclear"]},
                    "impact": {"type": "string", "enum": ["positive", "negative", "mixed", "neutral"]},
                    "event": {"type": "string", "enum": EVENTS},
                    "reason": {"type": "string"},
                },
                "required": ["id", "about_company", "impact", "event", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["results"],
    "additionalProperties": False,
}


@dataclass
class LlmVerdict:
    about_company: str
    impact: str
    event: str
    reason: str


def cache_key(model: str, symbol: str, headline: str, summary: str) -> str:
    return hashlib.sha1(f"{model}|{symbol}|{headline}|{summary}".encode()).hexdigest()


class NewsChecker:
    def __init__(self, api_key: str, cfg: dict, store):
        self.key = api_key
        self.model = cfg.get("model", "gpt-4.1-nano")
        self.max_items = int(cfg.get("max_items", 12))
        self.budget = float(cfg.get("monthly_budget_usd", 1.0))
        self.price_in = float(cfg.get("price_input_per_million", 0.10))
        self.price_out = float(cfg.get("price_output_per_million", 0.40))
        self.store = store
        self.base_url = cfg.get("base_url", "https://api.openai.com/v1")

    @property
    def reasoning_model(self) -> bool:
        m = self.model.lower()
        return m.startswith(("o1", "o3", "o4")) or (m.startswith("gpt-5") and "chat" not in m) or m.startswith("gpt-6")

    def check(self, items: list[dict]) -> dict[str, LlmVerdict]:
        """items: [{symbol, company, headline, summary}] -> {symbol: verdict}. Never raises."""
        out: dict[str, LlmVerdict] = {}
        todo = []
        for it in items[: self.max_items]:
            k = cache_key(self.model, it["symbol"], it["headline"], it.get("summary", ""))
            hit = self.store.get_llm_cache(k)
            if hit:
                out[it["symbol"]] = LlmVerdict(**hit)
            else:
                todo.append((k, it))
        if not todo:
            return out
        spent = self.store.llm_spend_this_month()
        if spent >= self.budget:
            log.warning("LLM monthly budget reached ($%.4f of $%.2f); skipping check", spent, self.budget)
            return out
        payload = [
            {"id": it["symbol"], "ticker": it["symbol"], "company": it.get("company") or it["symbol"],
             "headline": it["headline"][:200], "summary": (it.get("summary") or "")[:350]}
            for _, it in todo
        ]
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            "response_format": {"type": "json_schema", "json_schema": {"name": "news_check", "strict": True, "schema": SCHEMA}},
        }
        if self.reasoning_model:
            body["reasoning_effort"] = "minimal"
            body["max_completion_tokens"] = 400 + 80 * len(todo)
        else:
            body["temperature"] = 0
            body["max_completion_tokens"] = 60 + 50 * len(todo)
        try:
            r = requests.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.key}"},
                json=body,
                timeout=60,
            )
            r.raise_for_status()
            data = r.json()
            usage = data.get("usage", {}) or {}
            cost = (usage.get("prompt_tokens", 0) * self.price_in + usage.get("completion_tokens", 0) * self.price_out) / 1e6
            self.store.log_llm_usage(self.model, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), cost)
            content = data["choices"][0]["message"].get("content") or ""
            results = json.loads(content).get("results", [])
        except Exception as exc:  # noqa: BLE001
            log.warning("LLM news check failed, continuing with rules only: %s", exc)
            return out
        by_id = {r.get("id"): r for r in results}
        for k, it in todo:
            r = by_id.get(it["symbol"])
            if not r:
                continue
            v = LlmVerdict(r["about_company"], r["impact"], r["event"], r["reason"][:120])
            self.store.put_llm_cache(k, v.__dict__)
            out[it["symbol"]] = v
        log.info("LLM news check: %d sent, %d answered in total, cost $%.5f", len(todo), len(out), cost)
        return out
