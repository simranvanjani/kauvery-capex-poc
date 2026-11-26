import contextvars
import json
import logging
import os
import re
import time
import uuid
from collections import Counter
from contextlib import AsyncExitStack
from typing import AsyncGenerator

import mlflow
from agents import Agent, Runner, function_tool, set_default_openai_api, set_default_openai_client
from agents.tracing import set_trace_processors
from databricks_openai import AsyncDatabricksOpenAI
from mlflow.genai.agent_server import invoke, stream
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)
from pydantic import BaseModel

from agent_server import benchmark, market, matching
from agent_server.db import CHAT_MODEL, run_sql
from agent_server.history import normalize_history_items
from agent_server.utils import get_session_id, process_agent_stream_events

logger = logging.getLogger(__name__)

# NOTE: this will work for all databricks models OTHER than GPT-OSS, which uses a slightly different API
set_default_openai_client(AsyncDatabricksOpenAI())
set_default_openai_api("chat_completions")
set_trace_processors([])  # only use mlflow for trace processing
mlflow.openai.autolog()
logging.getLogger("mlflow.utils.autologging_utils").setLevel(logging.ERROR)

# ---- CAPEX config -----------------------------------------------------------------
# PDF extraction runs ai_query with responseFormat=json_object, which Claude does NOT support
# ("responseFormat is invalid or unsupported by the model"). Keep a Llama/GPT model here even
# when the agent's CHAT_MODEL is Claude.
EXTRACT_MODEL = os.getenv("EXTRACT_MODEL", "databricks-llama-4-maverick")

# OBO was unreliable in this workspace (user tokens weren't granted the requested scopes), so all
# tool calls run as the app SERVICE PRINCIPAL. set_user_token is kept as a harmless no-op.
_USER_TOKEN: contextvars.ContextVar[str | None] = contextvars.ContextVar("user_token", default=None)


def set_user_token(token: str | None) -> None:
    _USER_TOKEN.set(token or None)


# Matched history rows and market listings stay server-side, keyed by match_id, so the LLM passes a
# short id between tools instead of copying (and possibly altering) rows of figures.
_CTX: dict[str, dict] = {}
_CTX_TTL_S = 2 * 3600


def _put_ctx(ctx: dict) -> str:
    now = time.time()
    for k in [k for k, v in _CTX.items() if now - v["at"] > _CTX_TTL_S]:
        _CTX.pop(k, None)
    mid = uuid.uuid4().hex[:12]
    _CTX[mid] = {**ctx, "at": now}
    return mid


_VOLUME_PATH = re.compile(r"^/Volumes/[A-Za-z0-9_\-]+/[A-Za-z0-9_\-]+/[A-Za-z0-9_\-]+/[A-Za-z0-9_\-.]+\.pdf$",
                          re.IGNORECASE)


def _err(what: str, e: Exception) -> str:
    return json.dumps({"error": f"{what}: {e}"})


# ---- CAPEX tools ------------------------------------------------------------------
@function_tool
def parse_quotation_pdf(volume_path: str) -> str:
    """Parse ONE vendor quotation PDF of ANY format into structured data.

    `volume_path` is a UC Volume path to the uploaded PDF. Vendor layouts differ wildly; this uses
    ai_parse_document + an LLM extraction so the same details are captured regardless of format.
    Returns {"vendor_name", "quote_ref", "quote_date", "line_items": [...]}. Values not stated in the
    quote come back null."""
    item_schema = (
        "{item_description, make_brand, model_no, specs (string: key technical specs), qty (int), "
        "unit_rate (number), warranty_months (int), amc_present (bool), amc_per_year (number|null), "
        "camc_per_year (number|null), amc_included_years (number|null), amc_escalation_pct (number|null), "
        "foc_present (bool), foc_details (string|null), foc_value (number|null), delivery_lead_days (int|null), "
        "payment_terms (string), has_training (bool), has_installation (bool)}"
    )
    # read_files needs a literal path, so the path is validated instead of parameterised: it must be a
    # UC Volume file path made only of safe characters (the upload route generates <uuid>.pdf names).
    if not _VOLUME_PATH.match(volume_path or ""):
        return json.dumps({"error": f"not a valid UC Volume PDF path: {volume_path!r}"})
    stmt = f"""
      WITH raw AS (SELECT content FROM read_files('{volume_path}', format => 'binaryFile')),
      parsed AS (SELECT concat_ws('\\n', transform(
                          cast(ai_parse_document(content):document:elements AS ARRAY<VARIANT>),
                          e -> e:content::string)) AS txt FROM raw)
      SELECT ai_query('{EXTRACT_MODEL}',
        concat('Extract this vendor quotation as JSON with keys vendor_name, quote_ref, quote_date, and ',
               '"line_items" = array of {item_schema}. The layout is arbitrary and vendor-specific; find ',
               'the same fields regardless of format. Use null for anything not stated; never guess. ',
               'Booleans reflect whether the quote includes maintenance (AMC/CMC), free-of-cost items, ',
               'training, installation. Text:\\n', txt),
        responseFormat => '{{"type":"json_object"}}') AS extracted FROM parsed"""
    try:
        rows = run_sql(stmt)
    except Exception as e:  # noqa: BLE001
        return _err("could not parse the quotation PDF", e)
    return (rows[0].get("extracted") if rows else None) or '{"line_items": []}'


@function_tool
def find_matches(item_description: str, make_brand: str = "", model_no: str = "", specs: str = "") -> str:
    """Find what a quoted item matches in Kauvery's purchase history, by MEANING, not exact wording.

    Hybrid search (semantic + keyword) over the history, then an LLM judge labels each candidate
    exact / equivalent / variant / unrelated with a reason. Call ONCE per requirement. Returns a
    `match_id` to pass to market_search and benchmark_item, the outcome (matched /
    new_item_with_alternatives / new_item_no_history) and the matches."""
    item = {"item_description": item_description, "make_brand": make_brand,
            "model_no": model_no, "specs": specs}
    try:
        res = matching.judge(item, matching.hybrid_search(item))
    except Exception as e:  # noqa: BLE001
        return _err("could not search Kauvery's purchase history", e)
    types = Counter(m.get("item_type") for m in res["matches"] if m.get("item_type"))
    mid = _put_ctx({"item": item, "matches": res["matches"], "listings": [], "oem": [],
                    "item_type": types.most_common(1)[0][0] if types else None})
    keep = ("line_id", "label", "reason", "spec_differences", "canonical_name", "vendor_name",
            "unit_name", "po_date", "unit_rate", "warranty_months")
    return json.dumps({"match_id": mid, "outcome": res["outcome"], "item_type": _CTX[mid]["item_type"],
                       "matches": [{k: m.get(k) for k in keep} for m in res["matches"]]}, default=str)


@function_tool(strict_mode=False)
def market_search(match_id: str, model_name: str, specs: list[str]) -> str:
    """Look up CURRENT prices and official specs on Kauvery's AUTHORIZED websites only.

    Send ONLY the model name and technical specs (e.g. ["22 inch", "5-parameter"]). Never include
    prices, vendor names or hospital details — the query is built from these two fields alone and
    every query is logged. Results from non-authorized sites are dropped. Returns listings labelled
    against the quoted item, with listed price (if the page states one), source URL and date."""
    ctx = _CTX.get(match_id)
    if not ctx:
        return json.dumps({"error": "unknown match_id; call find_matches first"})
    try:
        res = market.search(model_name, specs)
        if res["status"] != "ok":
            return json.dumps(res)
        listings = matching.judge_listings(ctx["item"], res["results"])
    except Exception as e:  # noqa: BLE001
        return _err("market search failed", e)
    ctx["listings"] = listings
    return json.dumps({"status": "ok", "query_sent": res["query"], "cached": res.get("cached"),
                       "listings": listings}, default=str)


@function_tool(strict_mode=False)
def oem_comparison(match_id: str, product_type: str, specs: list[str]) -> str:
    """For a NEW item (find_matches outcome new_item_with_alternatives or new_item_no_history): compare
    it with comparable products from the reference manufacturers (Siemens Healthineers, GE HealthCare,
    Medtronic, Philips Healthcare, Stryker, Olympus Medical, Canon Medical Systems, Dräger, Mindray,
    Sony Medical), searched on each manufacturer's OFFICIAL website only.

    Send ONLY the generic product type (e.g. "patient monitor") and technical specs — never prices,
    vendor names or hospital details. Every product and every comparison point returned carries the
    official-page URL it came from; uncited points are dropped in code."""
    ctx = _CTX.get(match_id)
    if not ctx:
        return json.dumps({"error": "unknown match_id; call find_matches first"})
    try:
        res = market.oem_search(product_type, specs)
        products = [p for m in res["manufacturers"] for p in m.get("products", [])]
        judged = matching.judge_listings(ctx["item"], products) if products else []
    except Exception as e:  # noqa: BLE001
        return _err("manufacturer comparison failed", e)
    ctx["oem"] = judged
    status = [{k: m.get(k) for k in ("manufacturer", "status", "message", "cached")} for m in res["manufacturers"]]
    keep = ("manufacturer", "product_name", "model", "label", "reason", "key_specs", "listed_price_inr",
            "price_text", "url", "points", "fetched_at")
    return json.dumps({"status": res["status"], "query_sent": res["query"], "manufacturers_searched": status,
                       "comparable_products": [{k: p.get(k) for k in keep} for p in judged
                                               if p.get("label") != "unrelated"]}, default=str)


class Offer(BaseModel):
    vendor_name: str
    unit_rate: float
    qty: int | None = None
    warranty_months: float | None = None
    amc_present: bool | None = None
    amc_per_year: float | None = None
    camc_per_year: float | None = None
    amc_included_years: float | None = None
    amc_escalation_pct: float | None = None
    foc_present: bool | None = None
    foc_details: str | None = None
    foc_value: float | None = None
    delivery_lead_days: float | None = None
    payment_terms: str | None = None
    has_training: bool | None = None
    has_installation: bool | None = None


@function_tool(strict_mode=False)
def benchmark_item(match_id: str, offers: list[Offer]) -> str:
    """Benchmark EVERY vendor's offer for ONE requirement and recommend a vendor.

    Pass all offers for the same item (one per vendor quote; one offer if only one quote). Computes,
    in code: price references in order of trust (other quotes > authorized / manufacturer-website
    prices > Kauvery purchases inflated to today's prices), total cost of
    ownership over the item's working life, gaps vs what Kauvery typically gets, the verdict, the
    vendor ranking, and past suppliers worth inviting to quote."""
    ctx = _CTX.get(match_id)
    if not ctx:
        return json.dumps({"error": "unknown match_id; call find_matches first"})
    item_type = ctx["item_type"]
    indexes = []
    try:
        typed, all_items = matching.index_observations(item_type)
        indexes.append(benchmark.build_index(typed, source="Kauvery repeat purchases (this item type)"))
        try:
            indexes.append(benchmark.index_from_series(matching.external_index(item_type),
                                                       source="External price index (Kauvery-loaded)"))
        except Exception:  # noqa: BLE001 — optional table
            pass
        indexes.append(benchmark.build_index(all_items, source="Kauvery repeat purchases (all items)"))
        try:
            life = matching.working_life(item_type)
        except Exception:  # noqa: BLE001 — optional table
            life = None
        result = benchmark.assess_item([o.model_dump() for o in offers], ctx["matches"],
                                       ctx["listings"] + ctx.get("oem", []),
                                       [i for i in indexes if i], life_years=life)
    except Exception as e:  # noqa: BLE001
        return _err("could not compute the benchmark", e)
    return json.dumps({"item_type": item_type, **result}, default=str)


CAPEX_INSTRUCTIONS = (
    "You are the Kauvery Hospital CAPEX Procurement Intelligence assistant. You review vendor "
    "quotations against today's market and Kauvery's own purchase history, and recommend the best vendor.\n\n"
    "AUTO-REVIEW: as soon as the user provides quotations — uploaded PDFs (you get UC Volume paths), "
    "typed line items, or free text — IMMEDIATELY review them. Do not ask clarifying questions first.\n\n"
    "Workflow:\n"
    "1. Call parse_quotation_pdf once per PDF. Several PDFs in one message are quotes from different "
    "vendors for the SAME requirement.\n"
    "2. Group line items that are the same requirement across vendors.\n"
    "3. For each requirement: call find_matches ONCE (use the clearest description, brand, model and "
    "specs); then market_search with that match_id, passing ONLY the model name and technical specs "
    "(never prices, vendor names or hospital details); if the outcome is new_item_with_alternatives or "
    "new_item_no_history, ALSO call oem_comparison with that match_id, the generic product type and "
    "specs; then benchmark_item with that match_id and one offer per vendor quote for this requirement.\n\n"
    "Present, per requirement:\n"
    "- What the item is and the match outcome. For matched items, list exact/equivalent matches with "
    "the judge's reason. If the outcome is new_item_with_alternatives or new_item_no_history, start with "
    "**⚠️ New item: not purchased by Kauvery before** and list the closest variants with their spec "
    "differences, last price and date. Then a **Comparison with reference manufacturers** table "
    "(manufacturer, product, model, key specs, listed price if stated) and the comparison points, built "
    "ONLY from oem_comparison output. EVERY point must end with its source link, e.g. "
    "\"12.1-inch touchscreen ([mindray.com](https://www.mindray.com/...))\". Never state a point about a "
    "manufacturer without its URL from the tool; list manufacturers that returned nothing as 'no "
    "comparable product found on the official website'.\n"
    "- Price references in the order returned (other quotes; authorized website with URL and date, "
    "noted as a list price; Kauvery purchases with line_id showing BOTH the raw price paid and the "
    "inflation-adjusted price in today's terms, the adjustment steps (index and/or assumed rate), the "
    "range, and every note verbatim).\n"
    "- A markdown table comparing vendors: unit price, warranty, AMC/CMC, FOC, total cost over the "
    "working life, delivery, payment terms. Show 'not costed' items as listed in the notes.\n"
    "- Per vendor: % vs the best competing quote AND % vs the inflation-adjusted Kauvery purchase; the "
    "verdict uses scored_variance (the worse of the two) — state its scored_basis.\n"
    "- Gaps with their citations; the verdict and its reason for each vendor; the recommended vendor "
    "and why (total cost first); past suppliers worth inviting to quote.\n\n"
    "Rules:\n"
    "- Every figure must come from tool output, with its source. Never estimate a price, a market "
    "price or an inflation rate yourself, and never compute totals or percentages yourself.\n"
    "- Cite the source of EVERY point: a URL for anything from a website, a line_id for Kauvery "
    "purchases, the vendor quote for quoted terms. A point without a source is not stated.\n"
    "- Say 'X% above/below the best reference', never 'overcharging'.\n"
    "- If market_search returns status not_configured, unavailable or error, say current market prices "
    "couldn't be checked (give the message) and continue with the other price references.\n"
    "- If a tool returns an \"error\", tell the user plainly which step failed and show the message. "
    "Do not fabricate the missing data or treat an error as 'no history'."
)


def create_agent() -> Agent:
    return Agent(
        name="Kauvery CAPEX Assistant",
        instructions=CAPEX_INSTRUCTIONS,
        model=CHAT_MODEL,
        tools=[parse_quotation_pdf, find_matches, market_search, oem_comparison, benchmark_item],
    )


@invoke()
async def invoke_handler(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    if session_id := get_session_id(request):
        mlflow.update_current_trace(metadata={"mlflow.trace.session": session_id})
    async with AsyncExitStack():
        agent = create_agent()
        messages = normalize_history_items([i.model_dump() for i in request.input])
        result = await Runner.run(agent, messages)
        return ResponsesAgentResponse(output=[item.to_input_item() for item in result.new_items])


@stream()
async def stream_handler(
    request: ResponsesAgentRequest,
) -> AsyncGenerator[ResponsesAgentStreamEvent, None]:
    if session_id := get_session_id(request):
        mlflow.update_current_trace(metadata={"mlflow.trace.session": session_id})
    async with AsyncExitStack():
        agent = create_agent()
        messages = normalize_history_items([i.model_dump() for i in request.input])
        result = Runner.run_streamed(agent, input=messages)
        async for event in process_agent_stream_events(result.stream_events()):
            yield event
