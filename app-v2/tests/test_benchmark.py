"""Unit tests for agent_server.benchmark — the code that produces every figure in a review."""
from datetime import date

from agent_server import benchmark as b


def _obs(item, d, p):
    return {"item_key": item, "date": d, "price": p}


def _spike_and_recover():
    # three items, each bought in 2019-Q1, 2020-Q2 (pandemic peak) and 2024-Q1 (below 2019)
    rows = []
    for item, scale in (("monitor A", 1.0), ("monitor B", 2.0), ("pump C", 0.5)):
        rows += [_obs(item, "2019-02-01", 100 * scale), _obs(item, "2020-05-01", 145 * scale),
                 _obs(item, "2024-02-01", 92 * scale)]
    rows.append(_obs("one-off item", "2021-01-01", 999))   # bought once: carries no movement info
    return rows


def test_parse_date_formats():
    assert b.parse_date("2025-12-10") == date(2025, 12, 10)
    assert b.parse_date("10/12/25") == date(2025, 12, 10)
    assert b.parse_date("10/12/2025") == date(2025, 12, 10)
    assert b.parse_date("2025-12-10 08:30:00") == date(2025, 12, 10)
    assert b.parse_date("not a date") is None


def test_index_follows_observed_prices_up_and_down():
    idx = b.build_index(_spike_and_recover(), min_obs=3)
    assert idx.latest == (2024, 1)
    assert abs(idx.values[(2024, 1)] - 1.0) < 1e-9
    assert idx.values[(2020, 2)] > idx.values[(2019, 1)] > idx.values[(2024, 1)]   # spike, then below start
    assert (2021, 1) not in idx.values                                              # one-off item ignored


def test_index_needs_enough_data():
    assert b.build_index([_obs("x", "2020-01-01", 10), _obs("x", "2021-01-01", 11)], min_obs=3) is None


def test_purchase_at_peak_is_adjusted_down():
    idx = b.build_index(_spike_and_recover(), min_obs=3)
    adj = b.adjust_price(145_000, date(2020, 5, 1), idx, today=date(2024, 3, 1))
    assert adj["adjusted_price"] < 145_000
    assert abs(adj["adjusted_price"] - 92_000) < 1
    assert adj["notes"] == []


def test_stale_index_is_flagged():
    idx = b.build_index(_spike_and_recover(), min_obs=3)
    adj = b.adjust_price(100_000, date(2019, 2, 1), idx, today=date(2026, 10, 1))
    assert any("unknown" in n for n in adj["notes"])
    assert adj["confidence"] == "low"


def _match(label, price, d, **kw):
    return {"label": label, "unit_rate": price, "po_date": d, "line_id": f"L-{price}", "vendor_name": "V", **kw}


def test_reference_order_other_quotes_first():
    refs = b.price_references({"unit_rate": 100}, [{"vendor_name": "B", "unit_rate": 90}],
                              [{"label": "exact", "listed_price_inr": 95, "url": "https://gem.gov.in/x"}],
                              [_match("exact", 80, "2026-09-01")], [], today=date(2026, 10, 1))
    assert [r["tier"] for r in refs] == [1, 2, 3]
    assert refs[0]["price"] == 90


def test_variants_never_become_price_references():
    refs = b.price_references({"unit_rate": 100}, [], [{"label": "variant", "listed_price_inr": 50}],
                              [_match("variant", 40, "2026-09-01")], [], today=date(2026, 10, 1))
    assert refs == []


def test_old_purchase_without_index_is_marked_unadjusted_when_rate_disabled():
    refs = b.price_references({"unit_rate": 100}, [], [], [_match("equivalent", 80, "2022-01-01")], [],
                              today=date(2026, 10, 1), inflation_pct=0)
    assert refs[0]["tier"] == 4 and refs[0]["confidence"] == "none"
    assert refs[0]["price"] == 80 and "NOT adjusted" in refs[0]["source"]


def test_old_purchase_without_index_uses_assumed_rate():
    refs = b.price_references({"unit_rate": 100}, [], [], [_match("equivalent", 80, "2022-10-01")], [],
                              today=date(2026, 10, 1), inflation_pct=5)
    r = refs[0]
    assert r["tier"] == 4 and r["raw_price"] == 80 and "inflation-adjusted" in r["source"]
    assert abs(r["price"] - 80 * 1.05 ** 4) < 0.01
    assert r["adjustment"]["steps"][0]["method"] == "assumed inflation rate"
    assert r["confidence"] == "low" and any("assumed 5%" in n for n in r["notes"])


def test_recent_purchase_is_also_inflated():
    refs = b.price_references({"unit_rate": 100}, [], [], [_match("exact", 100_000, "2026-04-01")], [],
                              today=date(2026, 10, 1), inflation_pct=6)
    assert refs[0]["tier"] == 3 and abs(refs[0]["price"] - 100_000 * 1.06 ** 0.5) < 0.01


def test_index_then_assumed_rate_for_the_uncovered_gap():
    idx = b.build_index(_spike_and_recover(), min_obs=3)          # latest quarter 2024-Q1
    adj = b.inflate_to_today(145_000, date(2020, 5, 1), idx, today=date(2026, 3, 28), inflation_pct=5)
    assert [s["method"] for s in adj["steps"]] == ["observed price index", "assumed inflation rate"]
    assert adj["steps"][1]["months"] == 24
    assert abs(adj["adjusted_price"] - 92_000 * 1.05 ** 2) < 1
    assert not any("unknown" in n for n in adj["notes"])


def test_cheapest_quote_still_flagged_against_inflation_adjusted_history():
    hist = [_match("exact", 100_000, "2024-10-01")]
    offers = [{"vendor_name": "A", "unit_rate": 150_000, "warranty_months": 12},
              {"vendor_name": "B", "unit_rate": 155_000, "warranty_months": 12}]
    res = b.assess_item(offers, hist, [], [], life_years=7, today=date(2026, 10, 1), inflation_pct=5)
    a = next(o for o in res["offers"] if o["vendor_name"] == "A")
    assert a["variance"] < 0                                          # cheapest of the quotes...
    assert abs(a["variance_vs_inflation_adjusted_history"] - (150_000 / (100_000 * 1.05 ** 2) - 1)) < 1e-3
    assert a["scored_variance"] == a["variance_vs_inflation_adjusted_history"]
    assert a["verdict"] == "Negotiate" and "inflation-adjusted" in a["scored_basis"]


def test_oem_official_listing_is_a_cited_price_reference():
    refs = b.price_references({"unit_rate": 100}, [], [{"label": "equivalent", "listed_price_inr": 95,
                              "url": "https://www.mindray.com/x", "source_kind": "oem_official",
                              "manufacturer": "Mindray"}], [], [], today=date(2026, 10, 1))
    assert refs[0]["tier"] == 2 and refs[0]["source"] == "Mindray official website (list price)"
    assert refs[0]["url"] == "https://www.mindray.com/x"


def test_total_cost_counts_maintenance_after_warranty_and_free_items():
    tco = b.total_cost({"unit_rate": 300_000, "warranty_months": 12, "amc_per_year": 10_000,
                        "foc_present": True, "foc_value": 5_000}, life_years=7, hist_amc_pct=None)
    assert tco["maintenance_years"] == 6
    assert tco["maintenance_cost"] == 60_000
    assert tco["total"] == 300_000 + 60_000 - 5_000
    assert any("escalation" in n for n in tco["notes"])


def test_total_cost_uses_kauvery_amc_rate_when_quote_has_none():
    tco = b.total_cost({"unit_rate": 100_000, "warranty_months": 36}, life_years=7, hist_amc_pct=0.08)
    assert tco["annual_maintenance"] == 8_000
    assert "Kauvery history" in tco["annual_maintenance_source"]


def test_total_cost_never_guesses_missing_maintenance():
    tco = b.total_cost({"unit_rate": 100_000, "warranty_months": 12}, life_years=7, hist_amc_pct=None)
    assert tco["maintenance_cost"] == 0
    assert any("not costed" in n for n in tco["notes"])


def test_gap_check():
    hist = [_match("exact", 100, "2025-01-01", warranty_months=24, amc_value=8000),
            _match("exact", 110, "2025-06-01", warranty_months=36, amc_value=9000)]
    gaps = b.gap_check({"warranty_months": 12, "amc_present": False, "payment_terms": "100% advance"}, hist)
    comps = {g["component"]: g["severity"] for g in gaps}
    assert comps["Warranty"] == "High" and comps["AMC/CMC"] == "High" and comps["Payment terms"] == "Medium"


def test_verdict_rules():
    assert b.verdict(0.02, [])["verdict"] == "Accept"
    assert b.verdict(0.02, [{"severity": "High"}])["verdict"] == "Negotiate"
    assert b.verdict(0.40, [{"severity": "High"}])["verdict"] == "Reject"
    assert b.verdict(None, [])["verdict"] == "Insufficient data"


def test_higher_price_with_maintenance_can_win_on_total_cost():
    hist = [_match("exact", 280_000, "2025-01-01", vendor_name="C", warranty_months=24, amc_value=20_000)]
    offers = [
        {"vendor_name": "A", "unit_rate": 300_000, "warranty_months": 12, "amc_present": False},
        {"vendor_name": "B", "unit_rate": 330_000, "warranty_months": 36, "amc_present": True,
         "amc_per_year": 20_000, "amc_included_years": 2},
    ]
    res = b.assess_item(offers, hist, [], [], life_years=7, today=date(2026, 10, 1))
    assert res["recommended_vendor"] == "B"
    assert [p["vendor_name"] for p in res["past_suppliers_to_invite"]] == ["C"]
