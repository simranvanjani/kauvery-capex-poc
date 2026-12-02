"""Item matching: hybrid search over Kauvery's history + an LLM judge.

1. Hybrid search (semantic + BM25 keyword) over capex_ai.item_catalog_index returns the top
   candidates for a quoted line item — matching on meaning, not exact wording.
2. The LLM judge labels each candidate exact / equivalent / variant / unrelated, with a reason.
   Only exact and equivalent matches are used for prices; variants are shown as alternatives.

The same judge reads market-search listings: it checks each listing is the same item and pulls out
the listed price and terms. It never invents values — anything not on the page comes back null.
"""
from __future__ import annotations

import json
import os

from agent_server.db import ask_json, fq, run_sql

INDEX_NAME = os.getenv("VS_INDEX", "item_catalog_index")
NUM_CANDIDATES = int(os.getenv("MATCH_CANDIDATES", "20"))
LABELS = ("exact", "equivalent", "variant", "unrelated")

_CANDIDATE_COLS = ("line_id", "item_type", "canonical_name", "key_specs", "item_description",
                   "make_brand", "model_no", "vendor_name", "unit_name", "po_date", "unit_rate",
                   "warranty_months", "amc_value", "camc_value", "foc_details", "foc_value",
                   "special_instructions")

JUDGE_SYSTEM = (
    "You match hospital equipment. Given a QUOTED item and CANDIDATE historical purchases, label every "
    "candidate:\n"
    "- exact: same product and same model (naming, punctuation or word order may differ)\n"
    "- equivalent: same product class with matching key specs, different brand or model naming\n"
    "- variant: same product class but different specs (size, capacity, channels, configuration)\n"
    "- unrelated: a different kind of item (e.g. a syringe vs a syringe pump)\n"
    "Judge by what the item IS, not by shared words. Give a short reason for each, and for variants "
    "list the spec differences. Return ONLY JSON: {\"labels\": [{\"line_id\": str, \"label\": str, "
    "\"confidence\": number 0-1, \"reason\": str, \"spec_differences\": [str]}]}"
)

LISTING_SYSTEM = (
    "You read product listings from authorized websites for hospital equipment. For each listing, "
    "decide whether it is the QUOTED item (exact / equivalent / variant / unrelated, same meaning as "
    "for purchase matching) and keep ONLY what the listing states. If a value is not stated, use "
    "null. Never estimate a price. Return ONLY JSON: {\"listings\": [{\"url\": str, \"label\": str, "
    "\"reason\": str, \"listed_price_inr\": number|null, \"price_text\": str|null, \"includes_gst\": "
    "bool|null, \"seller\": str|null, \"warranty_months\": number|null, \"inclusions\": str|null, "
    "\"specs\": str|null}]}"
)


def _quoted_text(item: dict) -> str:
    return " ".join(str(item.get(k) or "") for k in ("item_description", "make_brand", "model_no", "specs")).strip()


def hybrid_search(item: dict, k: int = NUM_CANDIDATES) -> list[dict]:
    cols = ", ".join(_CANDIDATE_COLS)
    return run_sql(
        f"""SELECT {cols} FROM vector_search(index => '{fq(INDEX_NAME)}', query_text => :q,
                                             query_type => 'HYBRID', num_results => {int(k)})""",
        {"q": _quoted_text(item)})


def judge(item: dict, candidates: list[dict]) -> dict:
    if not candidates:
        return {"outcome": "new_item_no_history", "matches": []}
    brief = [{k: c.get(k) for k in ("line_id", "item_type", "canonical_name", "key_specs",
                                     "item_description", "make_brand", "model_no")} for c in candidates]
    out = ask_json(JUDGE_SYSTEM, "QUOTED item:\n" + json.dumps(item, default=str) +
                   "\n\nCANDIDATES:\n" + json.dumps(brief, default=str))
    by_id = {c["line_id"]: c for c in candidates}
    matches = []
    for lab in out.get("labels") or []:
        row = by_id.get(lab.get("line_id"))
        label = str(lab.get("label", "")).lower()
        if row is None or label not in LABELS or label == "unrelated":
            continue   # ids the model invented, or unrelated lookalikes, are dropped
        matches.append({**row, "label": label, "confidence": lab.get("confidence"),
                        "reason": lab.get("reason"), "spec_differences": lab.get("spec_differences") or []})
    order = {lab: i for i, lab in enumerate(LABELS)}
    matches.sort(key=lambda m: (order[m["label"]], -(float(m.get("confidence") or 0))))
    if any(m["label"] in ("exact", "equivalent") for m in matches):
        outcome = "matched"
    elif matches:
        outcome = "new_item_with_alternatives"
    else:
        outcome = "new_item_no_history"
    return {"outcome": outcome, "matches": matches}


def judge_listings(item: dict, results: list[dict]) -> list[dict]:
    if not results:
        return []
    brief = [{k: v for k, v in r.items() if k not in ("domain", "fetched_at")} for r in results]
    out = ask_json(LISTING_SYSTEM, "QUOTED item:\n" + json.dumps(item, default=str) +
                   "\n\nLISTINGS:\n" + json.dumps(brief, default=str))
    by_url = {r["url"]: r for r in results}
    listings = []
    for lst in out.get("listings") or []:
        src = by_url.get(lst.get("url"))
        if src is None:
            continue   # only listings that actually came back from the allowlisted search
        row = {**lst, "label": str(lst.get("label", "")).lower(), "domain": src.get("domain"),
               "title": src.get("title"), "fetched_at": src.get("fetched_at")}
        if src.get("source_kind") == "oem_official":
            # manufacturer, cited points and price come from the code-checked search result, not the judge
            row.update({k: src.get(k) for k in ("manufacturer", "source_kind", "points", "model",
                                                "product_name", "key_specs", "listed_price_inr", "price_text")})
        listings.append(row)
    return listings


def index_observations(item_type: str | None) -> tuple[list[dict], list[dict]]:
    """Purchases used to build the observed price index: (this item type, all items)."""
    base = f"SELECT canonical_name AS item_key, po_date AS date, unit_rate AS price FROM {fq('item_catalog')} WHERE unit_rate > 0"
    typed = run_sql(base + " AND item_type = :t", {"t": item_type}) if item_type else []
    return typed, run_sql(base)


def external_index(item_type: str | None) -> list[dict]:
    """Kauvery-loaded external index (e.g. India WPI) for this item type, falling back to '*'."""
    rows = run_sql(f"""SELECT period, index_value, item_type FROM {fq('price_index_external')}
                       WHERE item_type IN (:t, '*')""", {"t": item_type or "*"})
    typed = [r for r in rows if r.get("item_type") == item_type]
    return typed or [r for r in rows if r.get("item_type") == "*"]


def working_life(item_type: str | None) -> float | None:
    if not item_type:
        return None
    rows = run_sql(f"SELECT working_life_years FROM {fq('item_working_life')} WHERE item_type = :t",
                   {"t": item_type})
    try:
        return float(rows[0]["working_life_years"]) if rows else None
    except (TypeError, ValueError):
        return None
