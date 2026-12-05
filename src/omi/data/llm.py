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
    "materiality: how large the news is for this company: high (results, guidance, rating change, "
    "major contract, approval, M&A, offering, major legal or customer loss), medium, or low.\n"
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
                    "materiality": {"type": "string", "enum": ["low", "medium", "high"]},
                    "reason": {"type": "string"},
                },
                "required": ["id", "about_company", "impact", "event", "materiality", "reason"],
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
    materiality: str = ""


def cache_key(model: str, symbol: str, headline: str, summary: str) -> str:
    return hashlib.sha1(f"{model}|{symbol}|{headline}|{summary}".encode()).hexdigest()


class NewsChecker:
    def __init__(self, api_key: str, cfg: dict, store):
        self.key = api_key
        self.model = cfg.get("model", "gpt-5.6-luna")
        self.fallback_models = list(cfg.get("fallback_models") or [])
        self.reasoning_effort = cfg.get("reasoning_effort", "none")
        self.max_items = int(cfg.get("max_headlines_per_run", cfg.get("max_items", 90)))
        self.per_stock = int(cfg.get("headlines_per_stock", 3))
        self.batch_size = int(cfg.get("batch_size", 30))
        self.degrade_at = float(cfg.get("degrade_at_budget_share", 0.8))
        self.budget = float(cfg.get("monthly_budget_usd", 1.0))
        self.price_in = float(cfg.get("price_input_per_million", 0.20))
        self.price_out = float(cfg.get("price_output_per_million", 1.20))
        self.store = store
        self.base_url = cfg.get("base_url", "https://api.openai.com/v1")
        self.last_error = ""

    @staticmethod
    def is_reasoning(model: str) -> bool:
        m = model.lower()
        return m.startswith(("o1", "o3", "o4", "gpt-6")) or (m.startswith("gpt-5") and "chat" not in m)

    def _body(self, model: str, messages: list, n: int, effort: str | None) -> dict:
        body = {
            "model": model,
            "messages": messages,
            "response_format": {"type": "json_schema", "json_schema": {"name": "news_check", "strict": True, "schema": SCHEMA}},
        }
        if self.is_reasoning(model):
            if effort:
                body["reasoning_effort"] = effort
            body["max_completion_tokens"] = 600 + 80 * n   # headroom so reasoning cannot starve the answer
        else:
            body["temperature"] = 0
            body["max_completion_tokens"] = 60 + 50 * n
        return body

    def _post(self, messages: list, n: int) -> tuple[dict, str]:
        """Try the configured model, then the fallbacks. A retired/unavailable model
        (404, or 400 naming the model) moves on; an unsupported reasoning_effort is
        retried once without it."""
        for model in [self.model] + self.fallback_models:
            effort = self.reasoning_effort
            for _ in range(2):
                r = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.key}"},
                    json=self._body(model, messages, n, effort),
                    timeout=60,
                )
                if r.status_code == 200:
                    return r.json(), model
                text = (getattr(r, "text", "") or "")[:300]
                self.last_error = f"{model}: HTTP {r.status_code} {text}"
                log.warning("LLM request failed: %s", self.last_error)
                if r.status_code == 400 and "reasoning" in text.lower() and effort:
                    effort = None
                    continue
                break
            if r.status_code in (401, 429) or r.status_code >= 500:
                break   # key, quota or outage problem: another model will not help
        raise RuntimeError(self.last_error or "LLM request failed")

    @property
    def degraded(self) -> bool:
        """Near the monthly budget: check only the chosen headline of the top stocks."""
        return self.store.llm_spend_this_month() >= self.degrade_at * self.budget

    def limits(self) -> tuple[int, int]:
        """(headlines per stock, headlines per run) given the budget state."""
        return (1, 12) if self.degraded else (self.per_stock, self.max_items)

    def check(self, items: list[dict]) -> dict[str, LlmVerdict]:
        """items: [{id, symbol, company, headline, summary}] -> {id: verdict}. Never raises."""
        out: dict[str, LlmVerdict] = {}
        todo = []
        for it in items[: self.max_items]:
            it.setdefault("id", it["symbol"])
            k = cache_key(self.model, it["symbol"], it["headline"], it.get("summary", ""))
            hit = self.store.get_llm_cache(k)
            if hit:
                out[it["id"]] = LlmVerdict(**hit)
            else:
                todo.append((k, it))
        cached = len(out)
        if not todo:
            return out
        spent = self.store.llm_spend_this_month()
        if spent >= self.budget:
            log.warning("LLM monthly budget reached ($%.4f of $%.2f); skipping check", spent, self.budget)
            return out
        total_cost, total_in, total_out, used = 0.0, 0, 0, self.model
        for i in range(0, len(todo), self.batch_size):
            chunk = todo[i : i + self.batch_size]
            payload = [
                {"id": it["id"], "ticker": it["symbol"], "company": it.get("company") or it["symbol"],
                 "headline": it["headline"][:200], "summary": (it.get("summary") or "")[:350]}
                for _, it in chunk
            ]
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ]
            try:
                data, used = self._post(messages, len(chunk))
                usage = data.get("usage", {}) or {}
                p_in, p_out = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
                cost = (p_in * self.price_in + p_out * self.price_out) / 1e6
                self.store.log_llm_usage(used, p_in, p_out, cost)
                total_cost, total_in, total_out = total_cost + cost, total_in + p_in, total_out + p_out
                results = json.loads(data["choices"][0]["message"].get("content") or "{}").get("results", [])
            except Exception as exc:  # noqa: BLE001
                log.warning("LLM news check failed, continuing with rules only: %s", exc)
                break
            by_id = {r.get("id"): r for r in results}
            for k, it in chunk:
                r = by_id.get(it["id"])
                if not r:
                    continue
                v = LlmVerdict(r["about_company"], r["impact"], r["event"], r["reason"][:120], r.get("materiality", ""))
                self.store.put_llm_cache(k, v.__dict__)
                out[it["id"]] = v
        log.info("LLM news check (%s): %d sent, %d cached, %d answered, cost $%.5f, tokens %d/%d",
                 used, len(todo), cached, len(out), total_cost, total_in, total_out)
        return out
