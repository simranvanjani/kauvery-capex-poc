"""Shared Databricks helpers for the CAPEX tools: SQL on the warehouse and foundation-model calls.

Everything runs as the app SERVICE PRINCIPAL (OBO was unreliable in this workspace). The SP is
granted SELECT on the capex_ai tables + search index, MODIFY on the market log/cache tables, and
CAN_QUERY on the model endpoints (see install/install_capex.py §7).
"""
import json
import os
import re

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import ChatMessage, ChatMessageRole
from databricks.sdk.service.sql import StatementParameterListItem

WAREHOUSE_ID = os.getenv("DATABRICKS_WAREHOUSE_ID", "")
CHAT_MODEL = os.getenv("CHAT_MODEL", "databricks-claude-sonnet-4-5")
CATALOG = os.getenv("CATALOG", "kauvey_poc")
SCHEMA = os.getenv("SCHEMA", "gold")              # gold: the customer's history (read-only)
AI_SCHEMA = os.getenv("AI_SCHEMA", "capex_ai")    # derived assets: item_catalog, index, market tables

_IDENT = re.compile(r"^[A-Za-z0-9_]+$")
_WC: WorkspaceClient | None = None


def wc() -> WorkspaceClient:
    global _WC
    if _WC is None:
        _WC = WorkspaceClient()
    return _WC


def fq(name: str) -> str:
    """Fully-qualified name of a derived asset in capex_ai. Names come from config, never from the
    LLM, but are still validated so a bad env value can't inject SQL."""
    for part in (CATALOG, AI_SCHEMA, name):
        if not _IDENT.match(part):
            raise ValueError(f"invalid identifier: {part!r}")
    return f"{CATALOG}.{AI_SCHEMA}.{name}"


def run_sql(statement: str, params: dict | None = None) -> list[dict]:
    """Run SQL with named parameters (`:name` markers) and return rows as dicts. Values the LLM
    supplies always go through parameters, never string formatting."""
    plist = [StatementParameterListItem(name=k, value=None if v is None else str(v))
             for k, v in (params or {}).items()]
    r = wc().statement_execution.execute_statement(
        warehouse_id=WAREHOUSE_ID, statement=statement, parameters=plist or None, wait_timeout="50s")
    state = r.status.state.value if r.status and r.status.state else "UNKNOWN"
    if state != "SUCCEEDED":
        raise RuntimeError(getattr(getattr(r.status, "error", None), "message", None) or state)
    if not r.result or not r.result.data_array:
        return []
    cols = [c.name for c in r.manifest.schema.columns]
    return [dict(zip(cols, row)) for row in r.result.data_array]


def ask_json(system: str, user: str, max_tokens: int = 4000) -> dict:
    """One foundation-model call that must answer with a single JSON object."""
    resp = wc().serving_endpoints.query(
        name=CHAT_MODEL,
        messages=[ChatMessage(role=ChatMessageRole.SYSTEM, content=system),
                  ChatMessage(role=ChatMessageRole.USER, content=user)],
        max_tokens=max_tokens, temperature=0.0)
    text = (resp.choices[0].message.content or "") if resp.choices else ""
    return parse_json_object(text)


def parse_json_object(text: str) -> dict:
    text = re.sub(r"^```[a-zA-Z]*|```$", "", (text or "").strip()).strip()
    s, e = text.find("{"), text.rfind("}")
    if s < 0 or e <= s:
        raise ValueError("model did not return a JSON object")
    return json.loads(text[s:e + 1])


def to_float(v) -> float | None:
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None
