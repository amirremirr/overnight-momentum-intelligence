"""Regression set: the actual headlines the first live run stored (Fri 4 Dec 2026),
with the company name from the provider profile and the correct reading."""
from datetime import datetime, timedelta

import pytest

from omi.analysis.catalysts import assess, issuer_relevance, name_keys, resolve, classify_headline
from omi.analysis.scoring import score_catalyst
from omi.data.models import NewsItem
from omi.timeutil import ET

CASES = [
    # symbol, issuer name, headline, expected category, expected relevance
    ("VEEV", "Veeva Systems Inc.", "Veeva Systems Reports Fiscal Q3 2027 Financial Results and Raises Full-Year Guidance", "earnings_beat", "verified"),
    ("IOT", "Samsara Inc.", "Samsara Reports Q3 Fiscal Year 2027 Financial Results and Raises Outlook", "earnings_beat", "verified"),
    ("AKAM", "Akamai Technologies Inc", "HSBC Upgrades Akamai Technologies to Buy", "analyst_upgrade", "verified"),
    ("DG", "Dollar General Corp", "Truist Securities Adjusts Dollar General Price Target to $141", "pt_adjusted", "verified"),
    ("ULTA", "Ulta Beauty Inc", "Ulta Beauty Reports Third Quarter Fiscal 2026 Results and Raises Full-Year Guidance", "earnings_beat", "verified"),
    ("EW", "Edwards Lifesciences Corporation", "Edwards Lifesciences Provides 2027 Financial Guidance at Annual Investor Conference", "earnings_unclear", "verified"),
    ("GM", "General Motors Co", "General Motors CEO Mary Barra Honored with Ad Council's Annual Public Service Award", "recognition", "verified"),
    ("MO", "Altria Group Inc", "Citigroup Adjusts Price Target on Altria Group to $78 From $72", "pt_raise", "verified"),
    ("BMY", "Bristol-Myers Squibb Company", "Bloomsbury Publishing Reportedly Considering AI Bulk Licensing Model", None, "unverified"),
    ("NET", "Cloudflare, Inc.", "Peel Hunt Upgrades Netcall plc to Buy", None, "unverified"),
    ("LLY", "Eli Lilly and Company", "Guggenheim Adjusts Price Target on Eli Lilly", "pt_adjusted", "verified"),
    ("F", "Ford Motor Co", "Ford Puma Gen-E Receives Top Green NCAP Environmental Rating", "recognition", "verified"),
    ("CVNA", "Carvana Co", "Carvana CFO Mark W. Jenkins Sells Shares", "insider_sale", "verified"),
    ("NEM", "Newmont Corporation", "Newmont Corporation Executive Vice President Peter Toth Sells Shares", "insider_sale", "verified"),
    ("VRTX", "Vertex Pharmaceuticals Incorporated", "BofA Securities Adjusts Price Target on Vertex Pharmaceuticals to $679 From $667", "pt_adjusted", "verified"),  # +1.8%: noise
    ("RKT", "Rocket Companies Inc", "Rocket Companies CMO Jonathan Mildenhall Named to Advertising Hall of Fame", "recognition", "verified"),
    ("RBRK", "Rubrik, Inc.", "Rubrik Launches Blast Radius Investigation for AWS", "product", "verified"),
    ("KR", "Kroger Co", "Analysts Adjust Price Targets for The Kroger Co.", "pt_adjusted", "verified"),
    ("ACN", "Accenture PLC", "Jefferies Adjusts Price Target on Accenture to $240 From $220", "pt_raise", "verified"),
    ("VZ", "Verizon Communications Inc", "HSBC Adjusts Price Target on Verizon Communications to $49 From $46.30", "pt_raise", "verified"),
    ("SNOW", "Snowflake Inc.", "Snowflake and Invest Seoul Conclude AI Startup Launchpad Program", "other_news", "verified"),
    ("MRNA", "Moderna, Inc.", "Moderna Officer Files Notice of Intent to Sell Shares", "insider_sale", "verified"),
]

T0 = datetime(2026, 12, 3, 16, 0, tzinfo=ET)


@pytest.mark.parametrize("sym,name,headline,category,relevance", CASES, ids=[c[0] for c in CASES])
def test_live_headline(sym, name, headline, category, relevance):
    a = assess(sym, [NewsItem(headline, T0 + timedelta(hours=15), [sym])], T0, name)
    assert a.relevance == relevance
    if relevance == "verified":
        assert a.category == category
    else:
        assert a.category == "unverified" and a.polarity == 0


@pytest.mark.parametrize("sym", ["GM", "DG", "NET", "BMY", "F", "RKT", "LLY", "KR", "CVNA"])
def test_false_positives_no_longer_earn_a_positive_catalyst(sym):
    sym_, name, headline, *_ = next(c for c in CASES if c[0] == sym)
    a = assess(sym, [NewsItem(headline, T0 + timedelta(hours=15), [sym])], T0, name)
    score, pros, _ = score_catalyst(a)
    assert score <= 2.5 and not pros


def test_genuine_catalysts_still_score():
    for sym in ("VEEV", "IOT", "AKAM", "ULTA"):
        _, name, headline, *_ = next(c for c in CASES if c[0] == sym)
        a = assess(sym, [NewsItem(headline, T0 + timedelta(hours=15), [sym])], T0, name)
        assert score_catalyst(a)[0] >= 4


def test_wrong_company_dilution_does_not_veto():
    a = assess("NET", [NewsItem("Netcall plc announces placing of new shares via private placement", T0 + timedelta(hours=15), ["NET"])], T0, "Cloudflare, Inc.")
    assert "dilution" not in a.flags and a.relevance == "unverified"


def test_foreign_exchange_tag_is_discarded():
    assert issuer_relevance("NET", "Netcall (LON:NET) wins NHS deal", name_keys("Cloudflare, Inc.")) == "foreign"
    assert issuer_relevance("NET", "Cloudflare (NYSE: NET) expands AI edge", name_keys("Cloudflare, Inc.")) == "verified"
    assert issuer_relevance("NET", "$NET breaks out", name_keys("Cloudflare, Inc.")) == "verified"


def test_name_keys():
    assert name_keys("Bristol-Myers Squibb Company") == ["bristol myers squibb", "bristol myers", "bristol"]
    assert "general" not in name_keys("General Motors Co")
    assert name_keys("Eli Lilly and Company")[0] == "eli lilly"
    assert name_keys("The Kroger Co.") == ["kroger"]


def test_aliases_verify_short_names():
    a = assess("BMY", [NewsItem("BMS wins FDA approval for new cancer drug", T0 + timedelta(hours=15), ["BMY"])], T0,
               "Bristol-Myers Squibb Company", ["BMS"])
    assert a.relevance == "verified" and a.category == "regulatory_positive"
    a = assess("GM", [NewsItem("GM to build new EV plant", T0 + timedelta(hours=15), ["GM"])], T0, "General Motors Co", ["GM"])
    assert a.relevance == "verified"


def test_award_alone_is_not_a_contract():
    assert resolve(classify_headline("Acme CEO wins Executive of the Year award"))[0] == "recognition"
    assert resolve(classify_headline("Acme awarded $300 million Army contract"))[0] == "contract"
    assert resolve(classify_headline("Acme wins $50M order from Airbus"))[0] == "contract"


def test_price_target_direction():
    assert resolve(classify_headline("Firm cuts Acme price target to $40 from $55"))[0] == "pt_cut"
    assert resolve(classify_headline("Firm raises Acme price target"))[0] == "pt_raise"
    assert resolve(classify_headline("Firm upgrades Acme to Buy, raises price target to $90 from $70"))[0] == "analyst_upgrade"
    assert resolve(classify_headline("Firm downgrades Acme to Hold"))[0] == "analyst_downgrade"


@pytest.mark.parametrize("headline,summary,expected", [
    # the real summaries stored by the live run
    ("Truist Securities Adjusts Dollar General Price Target to $141",
     'Truist Securities has raised its price target for Dollar General Corporation from $138 to $141 while maintaining a "Hold" rating.',
     "pt_adjusted"),
    ("Citigroup Adjusts Price Target on Altria Group to $78 From $72",
     "Citigroup has updated its price target for Altria Group, increasing it from $72 to $78.", "pt_raise"),
    ("Guggenheim Adjusts Price Target on Eli Lilly",
     "Guggenheim has updated its price target for Eli Lilly and Company, raising it to $1,553 from $1,284.", "pt_raise"),
    ("Firm raises Acme price target, keeps Neutral rating", "", "pt_adjusted"),
])
def test_price_target_size_and_rating_context(headline, summary, expected):
    assert resolve(classify_headline(f"{headline}. {summary}"))[0] == expected
