"""Restricted market search: current prices and official specs from AUTHORIZED websites only.

Runs on Databricks: the SQL AI Function ai_enrich() with a web_search knowledge source, executed on
the app's SQL warehouse. No third-party API key and no outbound call from the app itself.

Two rules are enforced in code, never left to the LLM:
  1. Only the model name and specs leave Databricks. The query is built here from those two inputs;
     currency amounts are stripped, so a quoted price, vendor name or hospital detail can't be sent.
  2. Only allowlisted domains are searched. ai_enrich is called with allowed_domains = the allowlist
     AND every returned listing URL is re-checked here; anything off-list is dropped before the LLM
     sees it.

Every query is written to an audit log (what was sent, where, what came back). Results are cached
so a review is repeatable and the same search isn't repeated.
"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

PROVIDER = "databricks_ai_enrich_web_search"
MAX_LISTINGS = int(os.getenv("MARKET_MAX_RESULTS", "8"))
CACHE_DAYS = int(os.getenv("MARKET_CACHE_DAYS", "7"))
ALLOWLIST_TTL_S = 300

MAX_MODEL_CHARS, MAX_SPEC_CHARS, MAX_SPECS = 120, 60, 8
# Anything that looks like money is removed from the query: currency symbols/words and amounts.
_MONEY = re.compile(
    r"(₹|\$|€|£)\s*[\d,.]+|\b(rs\.?|inr|usd|lakhs?|lacs?|crores?|cr)\b\.?\s*[\d,.]*|[\d,.]+\s*(lakhs?|lacs?|crores?|/-)",
    re.IGNORECASE)
_SAFE = re.compile(r"[^\w\s.\-+/\"'×x°%()]", re.UNICODE)
_DOMAIN = re.compile(r"^[a-z0-9-]+(\.[a-z0-9-]+)+$")

# Output schema for ai_enrich (a SQL string literal: must not contain single quotes).
ENRICH_SCHEMA = json.dumps({"listings": {
    "type": "array",
    "description": "Listings of this exact product model found on the searched websites",
    "items": {"type": "object", "properties": {
        "source_url": {"type": "string", "description": "Full URL of the page the listing is on"},
        "product_name": {"type": "string"},
        "model": {"type": "string"},
        "seller": {"type": "string"},
        "listed_price_inr": {"type": "number", "description": "Price as stated on the page, in INR; null if not stated"},
        "price_text": {"type": "string", "description": "The price text exactly as shown on the page"},
        "includes_gst": {"type": "boolean"},
        "warranty": {"type": "string"},
        "inclusions": {"type": "string"},
        "key_specs": {"type": "string"},
    }}}})
ENRICH_INSTRUCTIONS = (
    "The input is a hospital equipment model name and its technical specs. Find current listings of "
    "this product on the searched websites (manufacturer, distributor or government procurement "
    "pages). Report only what the pages state; use null for anything not stated. Never estimate or "
    "convert a price. Every listing must include the source_url of the page it came from.")
assert "'" not in ENRICH_SCHEMA


# ---------------------------------------------------------------------------- rule 1: the query
def _clean(text: str, limit: int) -> str:
    text = _MONEY.sub(" ", str(text or ""))
    text = _SAFE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()[:limit]


def build_query(model_name: str, specs: list[str] | None) -> str:
    """The ONLY text that leaves Databricks: model name + specs, with money amounts removed."""
    model = _clean(model_name, MAX_MODEL_CHARS)
    if not model:
        raise ValueError("model_name is required")
    parts = [_clean(s, MAX_SPEC_CHARS) for s in (specs or [])[:MAX_SPECS]]
    return " ".join([model] + [p for p in parts if p])


# ---------------------------------------------------------------------------- rule 2: the allowlist
def normalise_domain(d: str) -> str:
    d = str(d or "").strip().lower()
    if "://" in d:
        d = urlparse(d).hostname or ""
    d = d.split("/")[0].split(":")[0]
    return d[4:] if d.startswith("www.") else d


def host_allowed(url: str, allowlist: list[str]) -> bool:
    """True only for http(s) URLs whose host is an allowlisted domain or a subdomain of one."""
    try:
        p = urlparse(str(url))
    except ValueError:
        return False
    if p.scheme not in ("http", "https") or not p.hostname:
        return False
    host = normalise_domain(p.hostname)
    return any(host == d or host.endswith("." + d) for d in allowlist if d)


def filter_results(results: list[dict], allowlist: list[str]) -> list[dict]:
    return [r for r in results if host_allowed(r.get("url", ""), allowlist)]


# ---------------------------------------------------------------------------- Databricks I/O
_allow_cache: dict = {"at": 0.0, "domains": []}


def load_allowlist() -> list[str]:
    from agent_server.db import fq, run_sql
    if time.time() - _allow_cache["at"] < ALLOWLIST_TTL_S:
        return _allow_cache["domains"]
    rows = run_sql(f"SELECT domain FROM {fq('market_allowlist')} WHERE coalesce(enabled, true)")
    domains = sorted({normalise_domain(r["domain"]) for r in rows if r.get("domain")})
    _allow_cache.update(at=time.time(), domains=domains)
    return domains


def _log(query: str, domains: list[str], returned: list[str], kept: list[str], status: str) -> None:
    from agent_server.db import fq, run_sql
    run_sql(f"""INSERT INTO {fq('market_search_log')}
                (searched_at, provider, query, domains_json, returned_urls_json, kept_urls_json, status)
                VALUES (current_timestamp(), :provider, :query, :domains, :returned, :kept, :status)""",
            {"provider": PROVIDER, "query": query, "domains": json.dumps(domains),
             "returned": json.dumps(returned), "kept": json.dumps(kept), "status": status})


def _cached(query: str) -> list[dict] | None:
    from agent_server.db import fq, run_sql
    rows = run_sql(f"""SELECT url, domain, title, snippet, fetched_at FROM {fq('market_results')}
                       WHERE query = :q AND fetched_at >= current_timestamp() - INTERVAL {int(CACHE_DAYS)} DAYS""",
                   {"q": query})
    return rows or None


def _store(query: str, results: list[dict]) -> None:
    from agent_server.db import fq, run_sql
    for r in results:
        run_sql(f"""INSERT INTO {fq('market_results')} (query, url, domain, title, snippet, fetched_at)
                    VALUES (:q, :url, :domain, :title, :snippet, current_timestamp())""",
                {"q": query, "url": r["url"], "domain": r["domain"], "title": (r.get("title") or "")[:500],
                 "snippet": json.dumps({k: v for k, v in r.items() if k not in ("url", "domain", "title")},
                                       default=str)[:4000]})


def _unwrap(v):
    """ai_enrich returns every leaf as {value} or {rationale, value}; reduce to plain values."""
    if isinstance(v, dict):
        if "value" in v and set(v) <= {"value", "rationale"}:
            return _unwrap(v["value"])
        return {k: _unwrap(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_unwrap(x) for x in v]
    return v


def parse_enrich(raw, allowlist: list[str]) -> tuple[list[dict], list[str], str | None]:
    """ai_enrich VARIANT (JSON) -> (allowlisted listings, every URL returned, error message)."""
    data = json.loads(raw) if isinstance(raw, str) else (raw or {})
    if data.get("error_message"):
        return [], [], str(data["error_message"])
    resp = _unwrap(data.get("response") or {})
    listings = [x for x in (resp.get("listings") or []) if isinstance(x, dict)]
    sources = [str(s) for s in ((data.get("metadata") or {}).get("sources") or [])]
    returned = sources + [str(x.get("source_url") or "") for x in listings]
    kept = []
    for x in listings:
        url = str(x.get("source_url") or "")
        if not host_allowed(url, allowlist):   # second check: never trust the search filter alone
            continue
        kept.append({"url": url, "domain": normalise_domain(urlparse(url).hostname),
                     "title": x.get("product_name"), **{k: v for k, v in x.items() if k != "source_url"}})
    return kept[:MAX_LISTINGS], returned, None


def _ai_enrich(query: str, domains: list[str]):
    from agent_server.db import run_sql
    sources = json.dumps([{"type": "web_search", "config": {"allowed_domains": domains}}])
    rows = run_sql(f"""SELECT CAST(ai_enrich(:q, '{ENRICH_SCHEMA}', :sources,
                              map('instructions', :ins, 'enableRationale', 'false')) AS STRING) AS r""",
                   {"q": query, "sources": sources, "ins": ENRICH_INSTRUCTIONS})
    return rows[0]["r"] if rows else None


def search(model_name: str, specs: list[str] | None) -> dict:
    """Run one restricted search. Returns allowlisted listings only (url, product, price as stated)."""
    query = build_query(model_name, specs)
    domains = [d for d in load_allowlist() if _DOMAIN.match(d)]
    if not domains:
        return {"status": "not_configured", "query": query, "results": [],
                "message": "No authorized websites are configured (capex_ai.market_allowlist is empty)."}
    hit = _cached(query)
    if hit:
        _log(query, domains, [r["url"] for r in hit], [r["url"] for r in hit], "cache_hit")
        results = []
        for r in hit:
            extra = json.loads(r.get("snippet") or "{}")
            results.append({"url": r["url"], "domain": r["domain"], "title": r["title"], **extra,
                            "fetched_at": str(r.get("fetched_at"))})
        return {"status": "ok", "query": query, "cached": True, "results": results}
    try:
        raw = _ai_enrich(query, domains)
    except Exception as e:  # noqa: BLE001 — e.g. web search not enabled in this region/workspace
        _log(query, domains, [], [], "unavailable")
        return {"status": "unavailable", "query": query, "results": [],
                "message": f"Databricks web search is not available here: {str(e)[:300]}"}
    kept, returned, err = parse_enrich(raw, domains)
    _log(query, domains, returned, [r["url"] for r in kept], "error" if err else "ok")
    if err:
        return {"status": "error", "query": query, "results": [], "message": err[:300]}
    _store(query, kept)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return {"status": "ok", "query": query, "cached": False,
            "results": [{**r, "fetched_at": now} for r in kept]}


# ---------------------------------------------------------------------------- new items: OEM comparison
# For an item Kauvery has never bought, compare it with what these manufacturers offer — searched on
# each manufacturer's OFFICIAL website only, and every comparison point carries the URL it came from.
# Admins can override this list in capex_ai.oem_reference_sites (manufacturer, domain, enabled).
DEFAULT_OEM_SITES: dict[str, list[str]] = {
    "Siemens Healthineers": ["siemens-healthineers.com"],
    "GE HealthCare": ["gehealthcare.com", "gehealthcare.in"],
    "Medtronic": ["medtronic.com"],
    "Philips Healthcare": ["philips.com", "philips.co.in"],
    "Stryker": ["stryker.com"],
    "Olympus Medical": ["olympus-global.com", "olympusamerica.com", "olympus-ap.com"],
    "Canon Medical Systems": ["medical.canon"],
    "Dräger": ["draeger.com"],
    "Mindray": ["mindray.com"],
    "Sony (Medical Division)": ["pro.sony"],
}
OEM_WORKERS = int(os.getenv("OEM_SEARCH_WORKERS", "5"))
MAX_OEM_PRODUCTS = int(os.getenv("OEM_MAX_PRODUCTS", "3"))

OEM_SCHEMA = json.dumps({"products": {
    "type": "array",
    "description": "Products from this manufacturer comparable to the described item, from its official website",
    "items": {"type": "object", "properties": {
        "source_url": {"type": "string", "description": "Full URL of the official product page"},
        "product_name": {"type": "string"},
        "model": {"type": "string"},
        "product_type": {"type": "string"},
        "key_specs": {"type": "string", "description": "Technical specs exactly as stated on the page"},
        "listed_price_inr": {"type": "number", "description": "Price in INR if the page states one; else null"},
        "price_text": {"type": "string"},
        "points": {"type": "array", "description": "Comparison points, each stated on a specific page",
                   "items": {"type": "object", "properties": {
                       "point": {"type": "string", "description": "One fact (spec, feature, warranty, service)"},
                       "source_url": {"type": "string", "description": "URL of the page stating this point"}}}},
    }}}})
OEM_INSTRUCTIONS = (
    "The input is a generic hospital equipment type and its technical specs. Find this manufacturer's "
    "products of the same type on its OFFICIAL website only. Report only what the pages state; use null "
    "for anything not stated. Never estimate or convert a price. Every product and every comparison "
    "point must include the source_url of the official page it came from.")
assert "'" not in OEM_SCHEMA

_oem_cache: dict = {"at": 0.0, "sites": None}


def load_oem_sites() -> dict[str, list[str]]:
    """manufacturer -> official domains. Table rows (if any) replace the defaults."""
    from agent_server.db import fq, run_sql
    if _oem_cache["sites"] is not None and time.time() - _oem_cache["at"] < ALLOWLIST_TTL_S:
        return _oem_cache["sites"]
    sites: dict[str, list[str]] = {}
    try:
        for r in run_sql(f"SELECT manufacturer, domain FROM {fq('oem_reference_sites')} WHERE coalesce(enabled, true)"):
            d = normalise_domain(r.get("domain"))
            if r.get("manufacturer") and _DOMAIN.match(d):
                sites.setdefault(r["manufacturer"], []).append(d)
    except Exception:  # noqa: BLE001 — optional table; fall back to the defaults
        sites = {}
    sites = sites or DEFAULT_OEM_SITES
    _oem_cache.update(at=time.time(), sites=sites)
    return sites


def parse_oem(raw, manufacturer: str, domains: list[str]) -> tuple[list[dict], list[str], str | None]:
    """ai_enrich VARIANT -> (products on this manufacturer's official domains, URLs returned, error).

    A product is kept only if its page is on the manufacturer's own domains; a comparison point is
    kept only if it cites such a page. Uncited points are dropped, never shown."""
    data = json.loads(raw) if isinstance(raw, str) else (raw or {})
    if data.get("error_message"):
        return [], [], str(data["error_message"])
    resp = _unwrap(data.get("response") or {})
    products = [x for x in (resp.get("products") or []) if isinstance(x, dict)]
    returned = [str(s) for s in ((data.get("metadata") or {}).get("sources") or [])]
    returned += [str(x.get("source_url") or "") for x in products]
    kept = []
    for x in products:
        url = str(x.get("source_url") or "")
        if not host_allowed(url, domains):
            continue
        points = [{"point": str(p.get("point")).strip(), "source_url": str(p.get("source_url"))}
                  for p in (x.get("points") or []) if isinstance(p, dict) and p.get("point")
                  and host_allowed(str(p.get("source_url") or ""), domains)]
        kept.append({"url": url, "domain": normalise_domain(urlparse(url).hostname), "title": x.get("product_name"),
                     "manufacturer": manufacturer, "source_kind": "oem_official",
                     **{k: v for k, v in x.items() if k not in ("source_url", "points")}, "points": points})
    return kept[:MAX_OEM_PRODUCTS], returned, None


def _ai_enrich_oem(query: str, domains: list[str]):
    from agent_server.db import run_sql
    sources = json.dumps([{"type": "web_search", "config": {"allowed_domains": domains}}])
    rows = run_sql(f"""SELECT CAST(ai_enrich(:q, '{OEM_SCHEMA}', :sources,
                              map('instructions', :ins, 'enableRationale', 'false')) AS STRING) AS r""",
                   {"q": query, "sources": sources, "ins": OEM_INSTRUCTIONS})
    return rows[0]["r"] if rows else None


def _oem_one(manufacturer: str, domains: list[str], query: str) -> dict:
    key = f"[oem:{manufacturer}] {query}"          # cache key; the audit log records the real query
    hit = _cached(key)
    if hit:
        _log(query, domains, [r["url"] for r in hit], [r["url"] for r in hit], "cache_hit")
        products = [{"url": r["url"], "domain": r["domain"], "title": r["title"],
                     **json.loads(r.get("snippet") or "{}"), "fetched_at": str(r.get("fetched_at"))} for r in hit]
        return {"manufacturer": manufacturer, "status": "ok", "cached": True, "products": products}
    try:
        raw = _ai_enrich_oem(query, domains)
    except Exception as e:  # noqa: BLE001
        _log(query, domains, [], [], "unavailable")
        return {"manufacturer": manufacturer, "status": "unavailable", "products": [],
                "message": f"Databricks web search is not available here: {str(e)[:200]}"}
    kept, returned, err = parse_oem(raw, manufacturer, domains)
    _log(query, domains, returned, [r["url"] for r in kept], "error" if err else "ok")
    if err:
        return {"manufacturer": manufacturer, "status": "error", "products": [], "message": err[:200]}
    _store(key, kept)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return {"manufacturer": manufacturer, "status": "ok", "cached": False,
            "products": [{**r, "fetched_at": now} for r in kept]}


def oem_search(product_type: str, specs: list[str] | None) -> dict:
    """Search every reference manufacturer's official website (in parallel) for comparable products."""
    from concurrent.futures import ThreadPoolExecutor
    query = build_query(product_type, specs)
    sites = load_oem_sites()
    with ThreadPoolExecutor(max_workers=max(1, OEM_WORKERS)) as ex:
        per = list(ex.map(lambda kv: _oem_one(kv[0], kv[1], query), sites.items()))
    return {"status": "ok" if any(p["status"] == "ok" for p in per) else "unavailable",
            "query": query, "manufacturers": per}
