"""Language-model check: cost controls and reconciliation with the rules."""
import json
from datetime import datetime, timedelta

import pytest

from omi.analysis.catalysts import apply_llm, assess
from omi.analysis.scoring import score_catalyst
from omi.data import llm as llm_mod
from omi.data.llm import NewsChecker
from omi.data.models import NewsItem
from omi.storage import Store
from omi.timeutil import ET

T0 = datetime(2026, 12, 3, 16, 0, tzinfo=ET)
FRESH = T0 + timedelta(hours=15)
CFG = {"model": "gpt-4.1-mini", "max_items": 3, "monthly_budget_usd": 1.0,
       "price_input_per_million": 0.10, "price_output_per_million": 0.40}


class FakeResp:
    def __init__(self, results, status=200, text=""):
        self.status_code = status
        self.text = text
        self._data = {
            "choices": [{"message": {"content": json.dumps({"results": results})}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
        }

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._data


@pytest.fixture
def calls(monkeypatch):
    log = []

    def fake_post(url, headers=None, json=None, timeout=None):
        log.append(json)
        items = __import__("json").loads(json["messages"][1]["content"])
        return FakeResp([{"id": it["id"], "about_company": "yes", "impact": "positive",
                          "event": "earnings", "reason": "beat and raise"} for it in items])

    monkeypatch.setattr(llm_mod.requests, "post", fake_post)
    return log


def items(n):
    return [{"symbol": f"S{i}", "company": f"Co {i}", "headline": f"Co {i} beats estimates", "summary": ""} for i in range(n)]


def test_one_batched_request_capped_and_cached(tmp_path, calls):
    store = Store(tmp_path / "x.sqlite")
    ch = NewsChecker("k", CFG, store)
    out = ch.check(items(5))
    assert len(calls) == 1 and len(out) == 3                        # max_items honoured, one request
    body = calls[0]
    assert body["temperature"] == 0 and "reasoning_effort" not in body
    assert body["response_format"]["json_schema"]["strict"] is True
    assert store.llm_spend_this_month() == pytest.approx((1000 * 0.10 + 200 * 0.40) / 1e6)
    again = ch.check(items(5))
    assert len(calls) == 1 and len(again) == 3                      # served from cache, no new spend


def test_budget_stops_calls(tmp_path, calls):
    store = Store(tmp_path / "x.sqlite")
    store.log_llm_usage("gpt-4.1-nano", 0, 0, 1.5)
    assert NewsChecker("k", CFG, store).check(items(2)) == {} and not calls


def test_failure_falls_back_to_rules(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_mod.requests, "post", lambda *a, **k: FakeResp([], status=500))
    assert NewsChecker("k", CFG, Store(tmp_path / "x.sqlite")).check(items(2)) == {}


def test_reasoning_model_sends_configured_effort(tmp_path, calls):
    NewsChecker("k", {**CFG, "model": "gpt-5.6-luna", "reasoning_effort": "none"}, Store(tmp_path / "x.sqlite")).check(items(1))
    assert calls[0]["reasoning_effort"] == "none" and "temperature" not in calls[0]


def test_retired_model_falls_back_and_bad_effort_is_dropped(tmp_path, monkeypatch):
    sent = []

    def fake_post(url, headers=None, json=None, timeout=None):
        sent.append((json["model"], json.get("reasoning_effort")))
        if json["model"] == "old-model":
            return FakeResp([], status=404, text='{"error": {"code": "model_not_found"}}')
        if json.get("reasoning_effort") == "minimal":
            return FakeResp([], status=400, text="Unsupported value: 'reasoning_effort' does not support 'minimal'")
        items_ = __import__("json").loads(json["messages"][1]["content"])
        return FakeResp([{"id": it["id"], "about_company": "yes", "impact": "neutral", "event": "other", "reason": "r"} for it in items_])

    monkeypatch.setattr(llm_mod.requests, "post", fake_post)
    cfg = {**CFG, "model": "old-model", "fallback_models": ["gpt-5.6-luna"], "reasoning_effort": "minimal"}
    out = NewsChecker("k", cfg, Store(tmp_path / "x.sqlite")).check(items(1))
    assert len(out) == 1
    assert sent == [("old-model", None), ("gpt-5.6-luna", "minimal"), ("gpt-5.6-luna", None)]


# ------------------------------------------------------------------ reconciliation
def _a(sym, name, headline, summary=""):
    return assess(sym, [NewsItem(headline, FRESH, [sym], summary)], T0, name)


def test_customer_loss_rules_miss_but_ai_catches():
    c = _a("NET", "Cloudflare, Inc.", "Gemini Announces Plan to Migrate Infrastructure Away from Cloudflare")
    assert c.polarity == 0
    c = apply_llm(c, "yes", "negative", "other", "customer moving to a competitor")
    assert c.category == "ai_negative" and "ai_negative" in c.flags
    assert score_catalyst(c)[0] <= 1.5


def test_ai_rejects_wrong_company_and_clears_its_veto():
    c = _a("XYZ", "", "XYZ announces $40M registered direct offering")
    assert "dilution" in c.flags
    c = apply_llm(c, "no", "negative", "share_offering", "different company with same ticker")
    assert c.relevance == "rejected" and "dilution" not in c.flags and c.polarity == 0


def test_ai_cannot_turn_noise_into_a_strong_catalyst():
    c = _a("GM", "General Motors Co", "General Motors CEO Mary Barra Honored with Ad Council's Annual Public Service Award")
    c = apply_llm(c, "yes", "positive", "award", "CEO honoured")
    score, pros, cons = score_catalyst(c)
    assert score == 3.0 and any("AI check only" in x for x in cons)   # capped below a rule-confirmed 4-5


def test_ai_downgrades_and_disputes():
    c = apply_llm(_a("AKAM", "Akamai Technologies Inc", "HSBC Upgrades Akamai Technologies to Buy"), "yes", "neutral", "analyst_rating", "x")
    assert c.category == "ai_neutral" and score_catalyst(c)[0] == 2.5
    c = apply_llm(_a("XYZ", "", "XYZ Q3 earnings miss estimates"), "yes", "positive", "earnings", "x")
    assert c.category == "disputed" and score_catalyst(c)[0] == 2.0
    c = apply_llm(_a("VEEV", "Veeva Systems Inc.", "Veeva Systems Reports Fiscal Q3 Results and Raises Full-Year Guidance"), "yes", "positive", "earnings", "x")
    assert c.category == "earnings_beat" and score_catalyst(c)[0] == 5.0      # agreement changes nothing


def test_ai_can_confirm_an_unverified_item():
    c = _a("BMY", "Bristol-Myers Squibb Company", "Opdivo combination wins FDA approval in lung cancer")
    assert c.relevance == "unverified"
    c = apply_llm(c, "yes", "positive", "regulatory", "approval for the company's drug")
    assert c.relevance == "ai_verified" and c.category == "regulatory_positive" and c.fresh


def test_scan_uses_checker(tmp_path):
    from omi.config import load_config
    from omi.data.demo import DemoMarket
    from omi.data.llm import LlmVerdict
    from omi.scan import run_scan

    class Stub:
        max_items = 12

        def check(self, items):
            return {"NVDQ": LlmVerdict("no", "positive", "contract", "story is about a different firm")}

    day = datetime(2026, 12, 4, 15, 40, tzinfo=ET)
    md = DemoMarket(day.date(), day)
    res = run_scan(load_config(), md, md, Store(tmp_path / "s.sqlite"), day, "final", checker=Stub())
    nvdq = {r["symbol"]: r for r in res.rows}["NVDQ"]
    assert nvdq["llm_about"] == "no" and nvdq["s_catalyst"] == 2.0 and nvdq["news_relevance"] == "rejected"
