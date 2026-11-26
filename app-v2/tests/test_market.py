"""Unit tests for the two market-search rules: what may leave Databricks, and where it may go."""
import json

import pytest

from agent_server import market as m


def test_query_is_model_and_specs_only():
    q = m.build_query("Philips IntelliVue MX450", ["12 inch", "5-parameter"])
    assert q == "Philips IntelliVue MX450 12 inch 5-parameter"


@pytest.mark.parametrize("spec", ["₹4,15,000", "Rs. 415000", "INR 4.15", "4.15 lakh", "1.2 crore", "415000/-"])
def test_money_never_leaves_databricks(spec):
    q = m.build_query("VP-2000", ["single channel", spec])
    for token in ("₹", "415", "lakh", "crore", "inr", "rs"):
        assert token not in q.lower()
    assert q.startswith("VP-2000 single channel")


def test_query_length_is_capped():
    q = m.build_query("X" * 500, ["spec"] * 50)
    assert len(q) <= m.MAX_MODEL_CHARS + m.MAX_SPECS * (m.MAX_SPEC_CHARS + 1)


def test_model_name_required():
    with pytest.raises(ValueError):
        m.build_query("₹ 5000", [])


ALLOW = ["gem.gov.in", "philips.co.in"]


@pytest.mark.parametrize("url,ok", [
    ("https://gem.gov.in/product/123", True),
    ("https://mkp.gem.gov.in/x", True),                      # subdomain of an authorized site
    ("https://www.philips.co.in/healthcare", True),
    ("https://philips.co.in.evil.com/x", False),             # lookalike suffix
    ("https://evilphilips.co.in/x", False),                  # lookalike prefix
    ("ftp://gem.gov.in/x", False),
    ("not a url", False),
])
def test_host_allowed(url, ok):
    assert m.host_allowed(url, ALLOW) is ok


def test_filter_drops_unauthorized_results_even_if_provider_returns_them():
    results = [{"url": "https://gem.gov.in/a"}, {"url": "https://randomshop.com/b"}]
    assert m.filter_results(results, ALLOW) == [{"url": "https://gem.gov.in/a"}]


def test_normalise_domain():
    assert m.normalise_domain("https://WWW.Philips.co.in/path") == "philips.co.in"


def test_not_configured_without_allowlist(monkeypatch):
    monkeypatch.setattr(m, "load_allowlist", lambda: [])
    res = m.search("VP-2000", ["single channel"])
    assert res["status"] == "not_configured"
    assert res["results"] == []


def _enrich(listings, sources=(), err=None):
    wrap = lambda d: {k: {"value": v} for k, v in d.items()}   # ai_enrich leaf shape with rationale off
    return json.dumps({"response": {"listings": {"value": [wrap(x) for x in listings]}},
                       "error_message": err, "metadata": {"sources": list(sources)}})


def test_parse_enrich_keeps_only_allowlisted_listings():
    raw = _enrich([{"source_url": "https://gem.gov.in/p/1", "product_name": "MX450", "listed_price_inr": 415000},
                   {"source_url": "https://randomshop.com/mx450", "product_name": "MX450", "listed_price_inr": 1}],
                  sources=["https://gem.gov.in/p/1", "https://randomshop.com/mx450"])
    kept, returned, err = m.parse_enrich(raw, ALLOW)
    assert err is None
    assert [k["url"] for k in kept] == ["https://gem.gov.in/p/1"]
    assert kept[0]["listed_price_inr"] == 415000 and kept[0]["domain"] == "gem.gov.in"
    assert "https://randomshop.com/mx450" in returned       # logged as returned, but never kept


def test_parse_enrich_drops_listings_without_a_source():
    kept, _, _ = m.parse_enrich(_enrich([{"product_name": "MX450", "listed_price_inr": 1}]), ALLOW)
    assert kept == []


def test_parse_enrich_reports_errors():
    kept, _, err = m.parse_enrich(_enrich([], err="web search unavailable"), ALLOW)
    assert kept == [] and err == "web search unavailable"


def test_unavailable_web_search_does_not_fail_the_review(monkeypatch):
    monkeypatch.setattr(m, "load_allowlist", lambda: ["gem.gov.in"])
    monkeypatch.setattr(m, "_cached", lambda q: None)
    monkeypatch.setattr(m, "_log", lambda *a: None)
    def boom(q, d):
        raise RuntimeError("AI_FUNCTION_NOT_AVAILABLE")
    monkeypatch.setattr(m, "_ai_enrich", boom)
    assert m.search("VP-2000", [])["status"] == "unavailable"


def test_schema_is_a_safe_sql_literal():
    assert "'" not in m.ENRICH_SCHEMA and json.loads(m.ENRICH_SCHEMA)["listings"]["type"] == "array"
