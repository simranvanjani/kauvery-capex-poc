"""Unit tests for the two market-search rules: what may leave Databricks, and where it may go."""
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


def test_not_configured_without_api_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    res = m.search("VP-2000", ["single channel"])
    assert res["status"] == "not_configured"
    assert res["results"] == []
