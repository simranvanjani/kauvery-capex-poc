"""Restricted market search: current prices and official specs from AUTHORIZED websites only.

Two rules are enforced in code, never left to the LLM:
  1. Only the model name and specs leave Databricks. The query is built here from those two inputs;
     currency amounts are stripped, so a quoted price, vendor name or hospital detail can't be sent.
  2. Only allowlisted domains are searched. The search request is restricted to the allowlist AND
     every result is re-checked here; anything off-list is dropped before the LLM sees it.

Every query is written to an audit log (what was sent, where, what came back). Results are cached
so a review is repeatable and the same search isn't paid for twice.

Provider: Tavily (domain-filtered search API), key from the app secret resource TAVILY_API_KEY.
"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

PROVIDER = os.getenv("SEARCH_PROVIDER", "tavily")
TAVILY_URL = "https://api.tavily.com/search"
MAX_RESULTS = int(os.getenv("MARKET_MAX_RESULTS", "8"))
CACHE_DAYS = int(os.getenv("MARKET_CACHE_DAYS", "7"))
ALLOWLIST_TTL_S = 300

MAX_MODEL_CHARS, MAX_SPEC_CHARS, MAX_SPECS = 120, 60, 8
# Anything that looks like money is removed from the query: currency symbols/words and amounts.
_MONEY = re.compile(
    r"(₹|\$|€|£)\s*[\d,.]+|\b(rs\.?|inr|usd|lakhs?|lacs?|crores?|cr)\b\.?\s*[\d,.]*|[\d,.]+\s*(lakhs?|lacs?|crores?|/-)",
    re.IGNORECASE)
_SAFE = re.compile(r"[^\w\s.\-+/\"'×x°%()]", re.UNICODE)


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
                {"q": query, "url": r["url"], "domain": normalise_domain(urlparse(r["url"]).hostname),
                 "title": (r.get("title") or "")[:500], "snippet": (r.get("content") or "")[:4000]})


def _tavily(query: str, domains: list[str]) -> list[dict]:
    import requests
    key = os.getenv("TAVILY_API_KEY", "")
    resp = requests.post(TAVILY_URL, timeout=30,
                         headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                         json={"query": query, "include_domains": domains, "max_results": MAX_RESULTS,
                               "search_depth": "advanced", "include_raw_content": False})
    resp.raise_for_status()
    return resp.json().get("results") or []


def search(model_name: str, specs: list[str] | None) -> dict:
    """Run one restricted search. Returns allowlisted results only (title, url, snippet, fetched_at)."""
    query = build_query(model_name, specs)
    if PROVIDER == "tavily" and not os.getenv("TAVILY_API_KEY"):
        return {"status": "not_configured", "query": query, "results": [],
                "message": "Market search is not set up: no search API key is attached to the app."}
    domains = load_allowlist()
    if not domains:
        return {"status": "not_configured", "query": query, "results": [],
                "message": "No authorized websites are configured (capex_ai.market_allowlist is empty)."}
    hit = _cached(query)
    if hit:
        _log(query, domains, [r["url"] for r in hit], [r["url"] for r in hit], "cache_hit")
        return {"status": "ok", "query": query, "cached": True,
                "results": [{**r, "fetched_at": str(r.get("fetched_at"))} for r in hit]}
    if PROVIDER != "tavily":
        raise RuntimeError(f"unsupported SEARCH_PROVIDER {PROVIDER!r}")
    raw = _tavily(query, domains)
    kept = filter_results(raw, domains)          # second check: never trust the provider's filter alone
    _log(query, domains, [r.get("url", "") for r in raw], [r["url"] for r in kept], "ok")
    _store(query, kept)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return {"status": "ok", "query": query, "cached": False,
            "results": [{"url": r["url"], "domain": normalise_domain(urlparse(r["url"]).hostname),
                         "title": r.get("title"), "snippet": r.get("content"), "fetched_at": now}
                        for r in kept]}
