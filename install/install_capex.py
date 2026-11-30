# Databricks notebook source
# MAGIC %md
# MAGIC # CAPEX Copilot — Installer (LLM matching + market search)
# MAGIC
# MAGIC **Import this notebook and click *Run all*.** It stands up (or *updates*, if it already exists)
# MAGIC everything the CAPEX app needs, in **your** workspace, against **your** already-loaded history.
# MAGIC No local setup, no CLI, no profile — the notebook runs as you.
# MAGIC
# MAGIC **Set your values once in §1 (Configuration) — that single cell is the only thing you edit.**
# MAGIC Every step below, *and the app*, reads exactly those values.
# MAGIC
# MAGIC | Step | What it installs | Behaviour |
# MAGIC |---|---|---|
# MAGIC | 1 | **Configuration** | the one place you set names, models, warehouse, app, authorized websites |
# MAGIC | 2 | Schemas · landing volume | create if missing; **gold is never written to** |
# MAGIC | 3 | `item_catalog`: one normalized item card per historical purchase line | adds cards for new rows only (rebuild optional) |
# MAGIC | 4 | Hybrid search index over `item_catalog` (Vector Search, managed embeddings) | create, or sync if it exists |
# MAGIC | 5 | Market search tables: authorized-site allowlist, audit log, results cache; optional price index + working life | create if missing |
# MAGIC | 6 | Lakebase project (conversation history + feedback) | reuse; prints the create command if missing |
# MAGIC | 7 | The CAPEX app + service-principal grants | create or reuse, grant, deploy |
# MAGIC
# MAGIC There is **no ML model or model serving endpoint** in this version: item matching is done by hybrid
# MAGIC search plus an LLM judge, and every price figure is calculated from quotes, authorized websites, or
# MAGIC your purchase records. You load historical POs directly into `<catalog>.<schema>.extracted_pdf_datas`
# MAGIC (e.g. from Oracle); this installer never parses PDFs for historical data and never modifies that table.

# COMMAND ----------

# MAGIC %pip install --quiet --upgrade "databricks-sdk>=0.81.0"
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md ## 1 · Configuration

# COMMAND ----------

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION — the ONLY cell you edit. Set these for your environment, Run All.
# ══════════════════════════════════════════════════════════════════════════════

# --- Where everything lives (Unity Catalog) ------------------------------------
CATALOG          = "kauvey_poc"       # your Unity Catalog
SCHEMA           = "gold"             # schema holding your history table extracted_pdf_datas (read-only)
AI_SCHEMA        = "capex_ai"         # derived assets: item_catalog, search index, market tables
VOLUME           = "landing"          # UC Volume (in SCHEMA) where uploaded quotation PDFs land

# --- Item catalog + hybrid search ----------------------------------------------
LINE_KEY_COLUMN  = ""                 # a unique per-line column in extracted_pdf_datas, if you have one
                                      # (e.g. "po_line_id"). Blank -> a stable key is derived from the row.
REBUILD_ITEM_CARDS = False            # True -> regenerate every item card (e.g. after changing the prompt)
VS_ENDPOINT      = "capex-vs"         # Vector Search endpoint (created if missing)
EMBED_MODEL      = "databricks-gte-large-en"   # embedding endpoint for managed embeddings

# --- Foundation models -----------------------------------------------------------
CHAT_MODEL       = "databricks-claude-sonnet-4-5"   # agent + LLM judge — MUST support tool-calling
EXTRACT_MODEL    = "databricks-llama-4-maverick"    # item cards + PDF extraction — MUST support ai_query json_object

# --- Market search (authorized websites only) -----------------------------------
# Domains the app may search for current prices / official specs. Only these are ever searched.
# Example: ["gem.gov.in", "philips.co.in"]. Add more later by inserting into capex_ai.market_allowlist.
# Search runs on Databricks (ai_enrich web search, Beta) — no API key. A workspace admin may need to
# enable web search in Previews, and the workspace needs cross-Geo processing outside US/EU.
ALLOWED_DOMAINS  = []

# --- New items: reference manufacturers (official websites only) ---------------------
# When a quoted item was never bought before, it is compared with comparable products from these
# manufacturers, searched ONLY on their official domains; every point carries its source URL.
# Stored in capex_ai.oem_reference_sites (edit that table later to add/remove manufacturers).
OEM_REFERENCE_SITES = {
    "Siemens Healthineers":    ["siemens-healthineers.com"],
    "GE HealthCare":           ["gehealthcare.com", "gehealthcare.in"],
    "Medtronic":               ["medtronic.com"],
    "Philips Healthcare":      ["philips.com", "philips.co.in"],
    "Stryker":                 ["stryker.com"],
    "Olympus Medical":         ["olympus-global.com", "olympusamerica.com", "olympus-ap.com"],
    "Canon Medical Systems":   ["medical.canon"],
    "Dräger":                  ["draeger.com"],
    "Mindray":                 ["mindray.com"],
    "Sony (Medical Division)": ["pro.sony"],
}

# --- Inflation ------------------------------------------------------------------
# Historical prices are always brought to today's terms before scoring: an observed index (your repeat
# purchases or price_index_external) where it covers, and this assumed annual rate for any months it
# doesn't. 0 disables the assumed-rate fallback.
INFLATION_PCT    = 5.0

# --- Conversation history + feedback ------------------------------------------
LAKEBASE_PROJECT = "capex-v2"         # Lakebase project_id (lowercase + hyphens — NOT the display name)

# --- App + compute -------------------------------------------------------------
APP_NAME         = "capex-quote-review"   # Databricks App name (lowercase + hyphens, <= 26 chars)
WAREHOUSE_ID     = ""                     # SQL warehouse id — serverless or pro (vector_search() needs it)

# ── nothing below this line needs editing ─────────────────────────────────────
HIST_TABLE      = f"{CATALOG}.{SCHEMA}.extracted_pdf_datas"
ITEM_CATALOG    = f"{CATALOG}.{AI_SCHEMA}.item_catalog"
VS_INDEX        = "item_catalog_index"
INDEX_FQ        = f"{CATALOG}.{AI_SCHEMA}.{VS_INDEX}"
LAKEBASE_SCHEMA = "capex_hist"   # Postgres schema the app's service principal creates & owns

from databricks.sdk import WorkspaceClient
w = WorkspaceClient()

def _brief(err):  # one-line reason only — never dump a full JVM/SDK stacktrace to the customer
    return str(err).strip().splitlines()[0][:300]

print("Running as:", w.current_user.me().user_name)
print("History    :", HIST_TABLE, " (read-only)")
print("Derived    :", f"{CATALOG}.{AI_SCHEMA}  · index {INDEX_FQ}  · app {APP_NAME}")

# COMMAND ----------

# MAGIC %md ## 2 · Schemas / volume  (create if missing)

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{AI_SCHEMA} COMMENT 'CAPEX Copilot derived assets (read from gold)'")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.{VOLUME}")
print(f"ready: {CATALOG}.{SCHEMA}.{VOLUME} (uploads) and {CATALOG}.{AI_SCHEMA} (derived)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Item catalog  (one normalized item card per historical purchase line)
# MAGIC Vendors describe the same item in different ways. An LLM reads each history row once and writes a
# MAGIC consistent card — item type, canonical name, key specs — so search matches on meaning. It only
# MAGIC *describes* rows; prices, dates and vendors are copied from gold unchanged. Re-runs add cards for
# MAGIC new rows only.

# COMMAND ----------

_cols = set(spark.table(HIST_TABLE).columns)
_required = {"item_description", "unit_rate", "po_date"}
assert _required <= _cols, f"{HIST_TABLE} is missing required columns: {sorted(_required - _cols)}"

def _col(name, cast=None):
    """Column if present in your history table, else NULL (optional columns)."""
    if name not in _cols:
        return f"CAST(NULL AS {cast or 'STRING'}) AS {name}"
    return f"CAST({name} AS {cast}) AS {name}" if cast else name

if LINE_KEY_COLUMN:
    assert LINE_KEY_COLUMN in _cols, f"LINE_KEY_COLUMN '{LINE_KEY_COLUMN}' not found in {HIST_TABLE}"
    _key = f"CAST({LINE_KEY_COLUMN} AS STRING)"
else:  # deterministic key from the row's values (+ a counter for identical duplicate lines)
    _parts = [c for c in ("po_number", "item_description", "make_brand", "model_no", "vendor_name",
                          "unit_name", "po_date", "unit_rate") if c in _cols]
    _h = "sha2(concat_ws('|', " + ", ".join(f"coalesce(CAST({c} AS STRING), '')" for c in _parts) + "), 256)"
    _key = f"concat(substr({_h}, 1, 20), '-', CAST(row_number() OVER (PARTITION BY {_h} ORDER BY {_h}) AS STRING))"

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {ITEM_CATALOG} (
  line_id STRING NOT NULL, item_type STRING, canonical_name STRING, key_specs STRING, search_text STRING,
  item_description STRING, make_brand STRING, model_no STRING, vendor_name STRING, unit_name STRING,
  po_number STRING, po_date STRING, unit_rate DOUBLE, warranty_months DOUBLE, amc_value DOUBLE,
  camc_value DOUBLE, foc_details STRING, foc_value DOUBLE, special_instructions STRING,
  card_built_at TIMESTAMP)
COMMENT 'One normalized item card per historical purchase line (derived from gold; read-only copy of values)'
TBLPROPERTIES (delta.enableChangeDataFeed = true)
""")
if REBUILD_ITEM_CARDS:
    spark.sql(f"DELETE FROM {ITEM_CATALOG}")   # DELETE (not replace) keeps the change feed the index reads

_prompt = ("'Describe this hospital purchase line as JSON with keys item_type (short generic product type, "
           "singular, lowercase, e.g. \"syringe pump\", \"patient monitor\", \"ct scanner\"), canonical_name "
           "(brand + model + product type), key_specs (semicolon-separated technical specs stated in the text). "
           "Use only information in the text; never invent specs. Line: '")
spark.sql(f"""
INSERT INTO {ITEM_CATALOG}
WITH src AS (
  SELECT {_key} AS line_id, {_col('item_description')}, {_col('make_brand')}, {_col('model_no')},
         {_col('vendor_name')}, {_col('unit_name')}, {_col('po_number', 'STRING')}, {_col('po_date', 'STRING')},
         {_col('unit_rate', 'DOUBLE')}, {_col('warranty_months', 'DOUBLE')}, {_col('amc_value', 'DOUBLE')},
         {_col('camc_value', 'DOUBLE')}, {_col('foc_details', 'STRING')}, {_col('foc_value', 'DOUBLE')},
         {_col('special_instructions', 'STRING')}
  FROM {HIST_TABLE} WHERE unit_rate IS NOT NULL AND unit_rate > 0),
todo AS (SELECT * FROM src WHERE line_id NOT IN (SELECT line_id FROM {ITEM_CATALOG})),
queried AS (   -- failOnError => false: one bad row yields a NULL card instead of failing the batch
  SELECT t.*, ai_query('{EXTRACT_MODEL}',
           concat({_prompt}, concat_ws(' | ', item_description, make_brand, model_no, special_instructions)),
           responseFormat => '{{"type":"json_object"}}', failOnError => false) AS card_res
  FROM todo t),
carded AS (SELECT q.*, q.card_res.result AS card FROM queried q)
SELECT line_id,
       get_json_object(card, '$.item_type'), get_json_object(card, '$.canonical_name'),
       get_json_object(card, '$.key_specs'),
       concat_ws(' | ', get_json_object(card, '$.item_type'), get_json_object(card, '$.canonical_name'),
                 get_json_object(card, '$.key_specs'), item_description, make_brand, model_no),
       item_description, make_brand, model_no, vendor_name, unit_name, po_number, po_date, unit_rate,
       warranty_months, amc_value, camc_value, foc_details, foc_value, special_instructions, current_timestamp()
FROM carded
""")
_n = spark.table(ITEM_CATALOG).count()
_no_card = spark.sql(f"SELECT count(*) FROM {ITEM_CATALOG} WHERE item_type IS NULL").first()[0]
print(f"item_catalog: {_n:,} cards ({_no_card:,} without an LLM card — still searchable on their raw text)")
display(spark.sql(f"SELECT item_type, count(*) AS lines FROM {ITEM_CATALOG} GROUP BY 1 ORDER BY 2 DESC LIMIT 30"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · Hybrid search index  (create, or sync if it exists)
# MAGIC A Vector Search **Delta Sync** index on `item_catalog`: it keeps itself in sync with the table —
# MAGIC nothing extra to load or maintain. Queries combine semantic similarity with BM25 keyword matching.

# COMMAND ----------

import time
from databricks.sdk.errors import NotFound
from databricks.sdk.service.vectorsearch import (
    DeltaSyncVectorIndexSpecRequest, EmbeddingSourceColumn, EndpointType, PipelineType, VectorIndexType)

try:
    w.vector_search_endpoints.get_endpoint(VS_ENDPOINT)
    print(f"Vector Search endpoint '{VS_ENDPOINT}' exists")
except NotFound:
    print(f"creating Vector Search endpoint '{VS_ENDPOINT}' … (several minutes)")
    w.vector_search_endpoints.create_endpoint(name=VS_ENDPOINT, endpoint_type=EndpointType.STANDARD)
for _ in range(120):
    _st = w.vector_search_endpoints.get_endpoint(VS_ENDPOINT).endpoint_status
    _state = getattr(getattr(_st, "state", None), "value", str(getattr(_st, "state", "")))
    if _state == "ONLINE":
        break
    time.sleep(15)
print(f"endpoint state: {_state}")

try:
    w.vector_search_indexes.get_index(INDEX_FQ)
    w.vector_search_indexes.sync_index(INDEX_FQ)
    print(f"index {INDEX_FQ} exists — sync triggered")
except NotFound:
    w.vector_search_indexes.create_index(
        name=INDEX_FQ, endpoint_name=VS_ENDPOINT, primary_key="line_id",
        index_type=VectorIndexType.DELTA_SYNC,
        delta_sync_index_spec=DeltaSyncVectorIndexSpecRequest(
            source_table=ITEM_CATALOG, pipeline_type=PipelineType.TRIGGERED,
            embedding_source_columns=[EmbeddingSourceColumn(name="search_text",
                                                            embedding_model_endpoint_name=EMBED_MODEL)]))
    print(f"created index {INDEX_FQ} — the first sync embeds every card (minutes for ~10k rows)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5 · Market search + benchmark tables  (create if missing)
# MAGIC - `market_allowlist` — the **only** websites the app may search. Maintained by your admins.
# MAGIC - `market_search_log` — every query sent out: text, time, sites searched, results returned.
# MAGIC - `market_results` — saved results, so reviews are repeatable and searches aren't repeated.
# MAGIC - `price_index_external` *(optional)* — an external index you load (e.g. India WPI), used when your
# MAGIC   own repeat purchases are too few to measure price movement for an item type. Use `item_type = '*'`
# MAGIC   for an all-items series.
# MAGIC - `oem_reference_sites` — reference manufacturers and their official domains, for comparing items
# MAGIC   never bought before (seeded from §1).
# MAGIC - `item_working_life` *(optional)* — working life in years per item type, for total cost of
# MAGIC   ownership (default 7 years when an item type isn't listed).

# COMMAND ----------

import re
_A = f"{CATALOG}.{AI_SCHEMA}"
spark.sql(f"""CREATE TABLE IF NOT EXISTS {_A}.market_allowlist (
  domain STRING NOT NULL, source_type STRING, purpose STRING, enabled BOOLEAN, added_by STRING, added_at TIMESTAMP)
  COMMENT 'Authorized websites for market search (only these are ever searched)'""")
spark.sql(f"""CREATE TABLE IF NOT EXISTS {_A}.market_search_log (
  searched_at TIMESTAMP, provider STRING, query STRING, domains_json STRING, returned_urls_json STRING,
  kept_urls_json STRING, status STRING) COMMENT 'Audit log: every market-search query sent outside Databricks'""")
spark.sql(f"""CREATE TABLE IF NOT EXISTS {_A}.market_results (
  query STRING, url STRING, domain STRING, title STRING, snippet STRING, fetched_at TIMESTAMP)
  COMMENT 'Saved market-search results from authorized websites'""")
spark.sql(f"""CREATE TABLE IF NOT EXISTS {_A}.price_index_external (
  item_type STRING, period DATE, index_value DOUBLE, source STRING)
  COMMENT 'Optional external price index (e.g. WPI). item_type = * for all items'""")
spark.sql(f"""CREATE TABLE IF NOT EXISTS {_A}.item_working_life (
  item_type STRING, working_life_years DOUBLE) COMMENT 'Working life per item type for total cost of ownership'""")
spark.sql(f"""CREATE TABLE IF NOT EXISTS {_A}.oem_reference_sites (
  manufacturer STRING NOT NULL, domain STRING NOT NULL, enabled BOOLEAN, added_at TIMESTAMP)
  COMMENT 'Reference manufacturers + their OFFICIAL domains, used to compare items never bought before'""")
for _m, _ds in OEM_REFERENCE_SITES.items():
    for _d in _ds:
        assert re.fullmatch(r"[a-z0-9.-]+\.[a-z]{2,}", _d), f"not a domain: {_d!r}"
        spark.sql(f"""MERGE INTO {_A}.oem_reference_sites t
                      USING (SELECT :m AS manufacturer, :d AS domain) s
                      ON t.manufacturer = s.manufacturer AND t.domain = s.domain
                      WHEN NOT MATCHED THEN INSERT (manufacturer, domain, enabled, added_at)
                      VALUES (s.manufacturer, s.domain, true, current_timestamp())""", args={"m": _m, "d": _d})
display(spark.sql(f"SELECT manufacturer, collect_list(domain) AS official_domains FROM {_A}.oem_reference_sites "
                  "WHERE coalesce(enabled, true) GROUP BY 1 ORDER BY 1"))

for d in ALLOWED_DOMAINS:
    _d = re.sub(r"^https?://|^www\.|/.*$", "", d.strip().lower())
    assert re.fullmatch(r"[a-z0-9.-]+\.[a-z]{2,}", _d), f"not a domain: {d!r}"
    spark.sql(f"""MERGE INTO {_A}.market_allowlist t
                  USING (SELECT '{_d}' AS domain) s ON t.domain = s.domain
                  WHEN NOT MATCHED THEN INSERT (domain, source_type, purpose, enabled, added_by, added_at)
                  VALUES (s.domain, NULL, NULL, true, current_user(), current_timestamp())""")
_allow = [r.domain for r in spark.sql(f"SELECT domain FROM {_A}.market_allowlist WHERE coalesce(enabled, true)").collect()]
print("authorized websites:", _allow or "NONE — market search stays off until you add domains")

# Smoke-test Databricks web search (ai_enrich + web_search, restricted to the allowlist).
import json
if _allow:
    try:
        _r = spark.sql("""SELECT CAST(ai_enrich('Philips IntelliVue MX450 patient monitor', '["product_name", "source_url"]',
                            :ks, map('enableRationale', 'false')) AS STRING) AS r""",
                       args={"ks": json.dumps([{"type": "web_search", "config": {"allowed_domains": _allow}}])}).first().r
        print("web search OK:", (_r or "")[:300])
    except Exception as e:
        print(f"[market search unavailable] ai_enrich web search failed here: {_brief(e)}\n"
              "  Ask a workspace admin to enable web search (Previews) and cross-Geo processing. "
              "The app works without it; reviews just skip current market prices.")

# COMMAND ----------

# MAGIC %md ## 6 · Lakebase project for conversation history  (reuse; prints the create command if missing)

# COMMAND ----------

try:
    _projects = w.api_client.do("GET", "/api/2.0/postgres/projects").get("projects") or []
except Exception as e:
    _projects = []
    print(f"[note] couldn't list Lakebase projects: {_brief(e)}")

_match = next((p for p in _projects
               if LAKEBASE_PROJECT in (p.get("project_id"), p.get("status", {}).get("display_name"))), None)
if _match:
    LAKEBASE_PROJECT = _match["project_id"]
    print(f"Lakebase project '{LAKEBASE_PROJECT}' ready (reusing existing).")
else:
    print(f"[create once] Lakebase project '{LAKEBASE_PROJECT}' not found — create it, then re-run this cell:")
    print("  databricks postgres create-project <project_id> "
          "--json '{\"spec\": {\"display_name\": \"CAPEX conversation history + feedback\"}}'")
    print("  (or Compute → Lakebase → New project). Set LAKEBASE_PROJECT in §1 to the project_id, not the display name.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7 · Deploy the CAPEX app + grant its service principal
# MAGIC Writes `app-v2/app.yaml` from §1, creates the app (or reuses it), attaches its resources, grants the
# MAGIC app's service principal exactly the Unity Catalog access it needs, and deploys the code. If the
# MAGIC auto-deploy can't complete it prints the equivalent CLI commands. Re-runs keep the same URL.

# COMMAND ----------

import json, os, time

_env = [
    ("MLFLOW_TRACKING_URI", "databricks"), ("MLFLOW_REGISTRY_URI", "databricks-uc"),
    ("CHAT_PROXY_TIMEOUT_SECONDS", "300"),
    ("CATALOG", CATALOG), ("SCHEMA", SCHEMA), ("AI_SCHEMA", AI_SCHEMA), ("VOLUME", VOLUME),
    ("VS_INDEX", VS_INDEX), ("CHAT_MODEL", CHAT_MODEL), ("EXTRACT_MODEL", EXTRACT_MODEL),
    ("LAKEBASE_SCHEMA", LAKEBASE_SCHEMA), ("LAKEBASE_PROJECT", LAKEBASE_PROJECT),
    ("INFLATION_PCT", str(INFLATION_PCT)),
]
app_yaml = 'command: ["python", "-m", "agent_server.start_server"]\n'
app_yaml += "# Generated from install_capex §1 — edit §1 and re-run; do not hand-edit.\n\nenv:\n"
for k, v in _env:
    app_yaml += f'  - name: {k}\n    value: "{v}"\n'
app_yaml += '  - name: DATABRICKS_WAREHOUSE_ID\n    valueFrom: "sql-warehouse"\n'

WS_APP_PATH = None
try:
    _nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
    _root = os.path.dirname(os.path.dirname(_nb))          # .../install/install_capex -> repo root
    WS_APP_PATH = f"/Workspace{_root}/app-v2"
    with open(f"{WS_APP_PATH}/app.yaml", "w") as fh:
        fh.write(app_yaml)
    print(f"✅ wrote {WS_APP_PATH}/app.yaml from §1\n")
except Exception as e:
    print(f"[note] couldn't auto-write app.yaml: {_brief(e)} — paste this into app-v2/app.yaml:\n\n{app_yaml}")
    WS_APP_PATH = "/Workspace/Users/<you>/kauvery-capex-poc/app-v2"

res_list = [
    {"name": "chat-llm",      "serving_endpoint": {"name": CHAT_MODEL,    "permission": "CAN_QUERY"}},
    {"name": "extract-llm",   "serving_endpoint": {"name": EXTRACT_MODEL, "permission": "CAN_QUERY"}},
    {"name": "embed-llm",     "serving_endpoint": {"name": EMBED_MODEL,   "permission": "CAN_QUERY"}},
    {"name": "sql-warehouse", "sql_warehouse":    {"id": WAREHOUSE_ID,    "permission": "CAN_USE"}},
    {"name": "postgres",      "postgres": {
        "branch":   f"projects/{LAKEBASE_PROJECT}/branches/production",
        "database": f"projects/{LAKEBASE_PROJECT}/branches/production/databases/databricks-postgres",
        "permission": "CAN_CONNECT_AND_CREATE"}},
]

def _grants(sp):
    """Least-privilege Unity Catalog grants for the app's service principal. The app never reads
    gold directly: it reads the derived capex_ai tables and writes only the market log/cache."""
    stmts = [
        f"GRANT USE CATALOG ON CATALOG {CATALOG} TO `{sp}`",
        f"GRANT USE SCHEMA ON SCHEMA {CATALOG}.{SCHEMA} TO `{sp}`",
        f"GRANT READ VOLUME, WRITE VOLUME ON VOLUME {CATALOG}.{SCHEMA}.{VOLUME} TO `{sp}`",
        f"GRANT USE SCHEMA ON SCHEMA {CATALOG}.{AI_SCHEMA} TO `{sp}`",
        f"GRANT SELECT ON TABLE {ITEM_CATALOG} TO `{sp}`",
        f"GRANT SELECT ON TABLE {INDEX_FQ} TO `{sp}`",
        f"GRANT SELECT ON TABLE {_A}.market_allowlist TO `{sp}`",
        f"GRANT SELECT ON TABLE {_A}.price_index_external TO `{sp}`",
        f"GRANT SELECT ON TABLE {_A}.item_working_life TO `{sp}`",
        f"GRANT SELECT ON TABLE {_A}.oem_reference_sites TO `{sp}`",
        f"GRANT SELECT, MODIFY ON TABLE {_A}.market_search_log TO `{sp}`",
        f"GRANT SELECT, MODIFY ON TABLE {_A}.market_results TO `{sp}`",
    ]
    failed = []
    for s in stmts:
        try:
            spark.sql(s)
        except Exception as e:
            failed.append((s, _brief(e)))
    print(f"granted Unity Catalog access to the app service principal ({len(stmts) - len(failed)}/{len(stmts)})")
    for s, e in failed:
        print(f"  [retry later] {s}  — {e}")

def _print_cli():
    print("\n── or deploy from a terminal (source is already in this Git folder) ──")
    print(f"databricks apps create {APP_NAME}")
    print("cat > resources.json <<'JSON'")
    print(json.dumps({"update_mask": "resources", "app": {"resources": res_list}}, indent=2))
    print("JSON")
    print(f"databricks apps create-update {APP_NAME} --json @resources.json")
    print(f"databricks apps deploy {APP_NAME} --source-code-path {WS_APP_PATH}")

if not WAREHOUSE_ID:
    print("\n[action needed] WAREHOUSE_ID is empty in §1 — set it, then re-run. Skipping auto-deploy.")
    _print_cli()
elif not WS_APP_PATH or WS_APP_PATH.endswith("<you>/kauvery-capex-poc/app-v2"):
    print("\n[note] couldn't resolve this Git folder's path — deploy with the CLI below.")
    _print_cli()
else:
    def _api(method, path, body=None, query=None):
        return w.api_client.do(method, path, body=body, query=query)
    try:
        try:
            _api("GET", f"/api/2.0/apps/{APP_NAME}")
            print(f"reusing existing app '{APP_NAME}'")
        except Exception:
            print(f"creating app '{APP_NAME}' … (compute provisioning, ~1–2 min)")
            _api("POST", "/api/2.0/apps", body={"name": APP_NAME, "description": "Kauvery CAPEX Copilot"})
            for _ in range(60):
                if _api("GET", f"/api/2.0/apps/{APP_NAME}").get("compute_status", {}).get("state") in ("ACTIVE", "ERROR"):
                    break
                time.sleep(5)
        # attach resources BEFORE deploy so the app's SP owns the Lakebase schema when it starts
        _api("PATCH", f"/api/2.0/apps/{APP_NAME}", body={"name": APP_NAME, "resources": res_list},
             query={"update_mask": "resources"})
        print("attached resources (models, warehouse, Lakebase)")
        _sp = _api("GET", f"/api/2.0/apps/{APP_NAME}").get("service_principal_client_id")
        if _sp:
            _grants(_sp)
        else:
            print("[note] couldn't read the app's service principal id — grant access manually.")
        print("deploying code …")
        dep = _api("POST", f"/api/2.0/apps/{APP_NAME}/deployments",
                   body={"source_code_path": WS_APP_PATH, "mode": "SNAPSHOT"})
        dep_id = dep.get("deployment_id")
        state = "PENDING"
        for _ in range(120):
            state = _api("GET", f"/api/2.0/apps/{APP_NAME}/deployments/{dep_id}").get("status", {}).get("state", "")
            if state in ("SUCCEEDED", "FAILED", "STOPPED"):
                break
            time.sleep(5)
        app = _api("GET", f"/api/2.0/apps/{APP_NAME}")
        print(f"\n✅ deploy {state} · app state {app.get('app_status', {}).get('state')}")
        print(f"   URL: {app.get('url')}")
        if state != "SUCCEEDED":
            _print_cli()
    except Exception as e:
        print(f"\n[auto-deploy didn't complete: {_brief(e)}]")
        _print_cli()

print(f"\n✅ Install complete for {CATALOG}.{AI_SCHEMA} (history read from {HIST_TABLE}).")
