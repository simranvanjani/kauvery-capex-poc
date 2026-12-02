# CAPEX Copilot: LLM Matching, Market Search and Vendor Benchmark

**Implementation guide for the installed CAPEX Copilot**

This guide upgrades the CAPEX Copilot app you already run. Today the app scores quotes with an ML
model and matches items by exact name. After the upgrade it:
- matches items with hybrid search plus an AI judge
- checks current prices on authorized websites
- ranks every vendor on total cost of ownership

The requirements come first. Part 1 shows the target architecture, and Part 2 gives one Genie Code
prompt per component, in build order.

---

## Requirements

### Business requirements

| # | Requirement | How the design meets it |
|---|---|---|
| R1 | Match a quoted item to past purchases even when vendors describe it differently | Hybrid search (meaning + keyword) over an item catalog, then an AI judge labels each candidate exact / equivalent / variant / unrelated |
| R2 | Replace the ML price score with comparisons a buyer can check | Every price is compared against named references (other quotes, authorized-site prices, past POs), each with its source |
| R3 | Adjust old purchase prices using how prices **actually** moved, not a fixed inflation rate (prices can rise or fall, e.g. pandemic or war) | Observed price index, built quarter by quarter from Kauvery's repeat purchases; shown as a range with confidence |
| R4 | Compare against **current** market prices | Real-time web search for current list prices and official specs |
| R5 | Search only by model name and specs, and only on authorized websites | Query built in code from those two fields (money stripped); search restricted to an admin-maintained allowlist and re-checked in code; every query logged |
| R6 | Benchmark more than price: warranty, AMC/CMC, FOC, training, installation, payment terms | Total cost of ownership over the item's working life, plus a gap check against what Kauvery usually gets |
| R7 | Recommend the best vendor across all quotes for a requirement | Several quotes uploaded together, ranked on total cost, plus past suppliers worth inviting |
| R8 | No made-up numbers | The AI reads and matches; all figures come from tested code. Missing data is shown as "not costed" |

### Platform requirements

| # | Requirement | Notes |
|---|---|---|
| P1 | The CAPEX Copilot app already installed (Databricks App, Lakebase, landing volume, gold history table) | This guide upgrades it in place |
| P2 | **Serverless or pro SQL warehouse** | `vector_search()` and `ai_enrich` don't run on classic warehouses |
| P3 | **Mosaic AI Vector Search** enabled | For the hybrid search index |
| P4 | Foundation Model APIs: `databricks-claude-sonnet-4-5`, `databricks-llama-4-maverick`, `databricks-gte-large-en` | Pay-per-token |
| P5 | **Cross-Geo processing** enabled | Needed in Azure Central India for Foundation Model APIs and `ai_enrich` |
| P6 | **Web search** enabled for `ai_enrich` (workspace admin, Previews) | `ai_enrich` is in Beta. Not available in workspaces with the HIPAA compliance profile |
| P7 | Permission to create the `capex_ai` schema and to update the app and its service principal grants | Gold stays read-only |
| P8 | Genie Code (Assistant, Agent mode) available in the workspace | To run the prompts in Part 2 |

### Inputs needed from Kauvery

| # | Input | Used for |
|---|---|---|
| K1 | List of authorized websites, e.g. `gem.gov.in` and manufacturer or distributor sites | Market search allowlist |
| K2 | Approval to send the model name and specs (only) to web search | Market search |
| K3 | A unique per-line key in `extracted_pdf_datas`, if one exists (e.g. PO number + line number) | Item catalog key |
| K4 | Working life per item type (default 7 years) | Total cost of ownership |
| K5 | 30–50 labeled examples (quote line → correct past purchase) | Signing off matching accuracy |

---

## Part 1: Target architecture

### 1.1 Architecture

![CAPEX Copilot target architecture](capex_architecture.png)

Green boxes marked **NEW** are what you build; everything else already exists in your installed app.
Everything runs on Databricks. Market search uses Databricks web search (the `ai_enrich` SQL AI
Function, Beta) on the existing SQL warehouse, so there's no third-party API key. Only the model name
and specs go into the search, and only authorized websites are searched. The AI reads and matches; **every number in
the review comes from the benchmark engine's code.**

### 1.2 What gets built, changed and removed

| | Component |
|---|---|
| **New** | Item catalog and hybrid search index (`capex_ai` schema, built from gold; gold stays read-only) |
| **New** | Website allowlist, search audit log, saved results; optional price index and working-life tables |
| **New** | App tools `find_matches`, `market_search`, `benchmark_item` |
| **Changed** | `parse_quotation_pdf` (extracts AMC/CMC/FOC detail), agent instructions, multi-PDF upload |
| **Unchanged** | Chat UI, Lakebase history and feedback, monitor page, landing volume, gold tables |
| **Removed** | `capex-worth-it` endpoint, `capex_worth_it` model, tools `score_line_item` / `cross_unit_history` / `recommend_vendor`, SQL functions `price_fairness` / `cross_unit_history` / `recommend_vendor` |

### 1.3 Rules the code enforces

| Rule | Where |
|---|---|
| The AI never produces a number. Prices, adjustments, total cost, rankings and verdicts come from code. | `benchmark.py` |
| Only `exact` and `equivalent` matches are used as price references; variants are shown as alternatives. | `matching.py`, `benchmark.py` |
| Price references, in order: (1) other quotes uploaded together, (2) authorized-site list prices, (3) Kauvery purchases from the last 6 months, (4) older purchases adjusted by the observed price index. | `benchmark.py` |
| Old prices are adjusted by how prices actually moved, never by a fixed inflation rate. The adjustment can go up or down and is shown as a range with confidence. | `benchmark.py` |
| Total cost = unit price + maintenance after warranty (or included AMC) over the working life − FOC value. Anything without data is "not costed". | `benchmark.py` |
| Only the model name and specs go into the web search, with money amounts stripped. `ai_enrich` is restricted with `allowed_domains`, every returned URL is re-checked in code, and every query is logged. | `market.py` |

---

## Part 2: Genie Code prompts

**How to use these prompts:**
- **Where to run them.** Open Genie Code (the Assistant panel, in Agent mode) in the right place for
  each prompt:
  - Prompts 1–3: a new notebook attached to serverless compute
  - Prompts 4–10: the app's source folder (`app-v2/`)
- **One prompt at a time.** Review the diff, then run the check listed under the prompt before moving
  on.
- **Your names.** The prompts assume `kauvey_poc` (catalog), `gold` (schema) and `capex_ai` (new
  schema); replace them if yours differ.

### Data layer

#### Prompt 1: Item catalog

```text
Create a notebook cell (SQL) that builds a derived item catalog from kauvey_poc.gold.extracted_pdf_datas.
Never write to the gold table.

1. CREATE SCHEMA IF NOT EXISTS kauvey_poc.capex_ai.
2. CREATE TABLE IF NOT EXISTS kauvey_poc.capex_ai.item_catalog with Change Data Feed enabled
   (TBLPROPERTIES delta.enableChangeDataFeed = true) and columns:
   line_id STRING NOT NULL, item_type, canonical_name, key_specs, search_text, item_description,
   make_brand, model_no, vendor_name, unit_name, po_number, po_date (all STRING), unit_rate DOUBLE,
   warranty_months DOUBLE, amc_value DOUBLE, camc_value DOUBLE, foc_details STRING, foc_value DOUBLE,
   special_instructions STRING, card_built_at TIMESTAMP.
3. line_id: if the gold table has a unique per-line column use it; otherwise use
   sha2 of concat_ws('|', po_number, item_description, make_brand, model_no, vendor_name, unit_name,
   po_date, unit_rate) (first 20 chars) + '-' + row_number() over identical hashes. Optional columns
   missing from gold become NULL.
4. INSERT only rows whose line_id is not already in item_catalog and whose unit_rate > 0.
   For each, call ai_query('databricks-llama-4-maverick', <prompt>, responseFormat => '{"type":"json_object"}',
   failOnError => false). Alias the result struct (e.g. card_res) and read card_res.result.
   Prompt: "Describe this hospital purchase line as JSON with keys item_type (short generic product
   type, singular, lowercase, e.g. "syringe pump", "patient monitor"), canonical_name (brand + model +
   product type), key_specs (semicolon-separated technical specs stated in the text). Use only
   information in the text; never invent specs. Line: " + concat_ws(' | ', item_description,
   make_brand, model_no, special_instructions).
   Parse the fields with get_json_object. search_text = concat_ws(' | ', item_type, canonical_name,
   key_specs, item_description, make_brand, model_no). Copy prices, dates and vendors from gold unchanged.
5. Finally show SELECT item_type, count(*) FROM item_catalog GROUP BY 1 ORDER BY 2 DESC.
```

**Check:** the row count matches the priced rows in gold, and each item type appears under one name
only. Merge spelling variants such as "syringe pump" and "syringe infusion pump" before continuing.

#### Prompt 2: Hybrid search index

```text
Using the Databricks Python SDK in this notebook, create a Vector Search endpoint named capex-vs
(STANDARD) if it doesn't exist and wait until it is ONLINE. Then create a Delta Sync index
kauvey_poc.capex_ai.item_catalog_index on kauvey_poc.capex_ai.item_catalog with primary key line_id,
pipeline type TRIGGERED, managed embeddings on column search_text using endpoint
databricks-gte-large-en. If the index already exists, call sync_index instead. Poll until the index
is ready and print its status. Then test it with this SQL on a serverless SQL warehouse:
SELECT * FROM vector_search(index => 'kauvey_poc.capex_ai.item_catalog_index',
  query_text => 'multipara patient monitor 12 inch', query_type => 'HYBRID', num_results => 5).
```

**Check:** the test query returns sensible matches. Note that `vector_search()` needs a serverless or
pro warehouse.

#### Prompt 3: Market and benchmark tables

```text
In kauvey_poc.capex_ai create (IF NOT EXISTS):
- market_allowlist (domain STRING NOT NULL, source_type STRING, purpose STRING, enabled BOOLEAN,
  added_by STRING, added_at TIMESTAMP) — the only websites the app may search.
- market_search_log (searched_at TIMESTAMP, provider STRING, query STRING, domains_json STRING,
  returned_urls_json STRING, kept_urls_json STRING, status STRING) — audit log of every outbound query.
- market_results (query STRING, url STRING, domain STRING, title STRING, snippet STRING,
  fetched_at TIMESTAMP) — saved results.
- price_index_external (item_type STRING, period DATE, index_value DOUBLE, source STRING) — optional
  external index such as WPI; item_type '*' means all items.
- item_working_life (item_type STRING, working_life_years DOUBLE).
Then MERGE these domains into market_allowlist (enabled = true), validating each is a bare domain:
<your authorized domains, e.g. gem.gov.in, philips.co.in>.
```

**Check:** the allowlist holds exactly the approved domains. Then test Databricks web search on a
serverless SQL warehouse:

```sql
SELECT ai_enrich('Philips IntelliVue MX450 patient monitor', '["product_name", "source_url"]',
  '[{"type": "web_search", "config": {"allowed_domains": ["gem.gov.in"]}}]',
  map('enableRationale', 'false'));
```

If this fails, ask a workspace admin to turn on web search under **Previews**, and to enable
**cross-Geo processing** (needed in India regions; the app already relies on it for Claude and Llama).
Web search is not available in workspaces with the HIPAA compliance profile.

### App code

#### Prompt 4: Shared helpers

```text
In app-v2/agent_server create db.py with shared helpers the new tools will use:
- wc(): a cached WorkspaceClient (app service principal auth).
- fq(name): returns `{CATALOG}.{AI_SCHEMA}.{name}` from env vars CATALOG and AI_SCHEMA (default
  capex_ai); reject any name not matching ^[A-Za-z0-9_]+$.
- run_sql(statement, params=None): executes on env WAREHOUSE_ID (fall back to DATABRICKS_WAREHOUSE_ID)
  via statement_execution with named parameters (StatementParameterListItem), waits for completion,
  raises on failure, and returns rows as a list of dicts using the result manifest's column names.
- ask_json(system, user): calls the CHAT_MODEL serving endpoint (default databricks-claude-sonnet-4-5)
  with temperature 0 and returns the reply parsed as a JSON object (strip code fences; return {} if
  unparseable).
- to_float(v): tolerant numeric parse (handles commas, currency symbols, None).
Move any duplicate helpers out of agent.py so agent.py imports from db.py.
```

#### Prompt 5: Matching (hybrid search and AI judge)

```text
Create app-v2/agent_server/matching.py:
1. hybrid_search(item): build a query from item_description, make_brand, model_no and specs, then run
   SELECT * FROM vector_search(index => '<catalog>.capex_ai.item_catalog_index', query_text => :q,
   query_type => 'HYBRID', num_results => 20) via db.run_sql with :q as a named parameter.
2. judge(item, candidates): send the quoted item and the candidates (line_id, item_type, canonical_name,
   key_specs, item_description, make_brand, model_no) to db.ask_json with this system prompt:
   "You match hospital equipment. Label every candidate: exact = same product and model (naming may
   differ); equivalent = same product class with matching key specs, different brand/model naming;
   variant = same class but different specs (size, capacity, channels, configuration); unrelated =
   a different kind of item (e.g. a syringe vs a syringe pump). Judge by what the item IS, not shared
   words. Give a short reason and, for variants, the spec differences. Return ONLY JSON
   {"labels": [{"line_id", "label", "confidence", "reason", "spec_differences"}]}".
   Discard any line_id the model returns that was not in the candidates, and discard unrelated ones.
   Return outcome "matched" if any exact/equivalent, "new_item_with_alternatives" if only variants,
   else "new_item_no_history", plus the labelled rows merged with their full catalog values.
3. judge_listings(item, results): same idea for web results — for each result say whether it is the
   same item (exact/equivalent/variant/unrelated) and extract listed_price_inr, gst_included, warranty
   and inclusions ONLY if stated on the page, else null.
4. index_observations(item_type): SELECT canonical_name AS item_key, po_date AS date, unit_rate AS
   price FROM item_catalog (all rows if item_type is None, else that item_type).
5. external_index(item_type) from price_index_external (fall back to item_type '*'), and
   working_life(item_type) from item_working_life (None if not set).
```

#### Prompt 6: Restricted market search

```text
Create app-v2/agent_server/market.py for market search on authorized websites only.
- build_query(model_name, specs): the ONLY text that leaves Databricks. Remove anything that looks like
  money (₹ $ € £ amounts, Rs, INR, USD, lakh/lac, crore/cr, trailing /-), strip other unusual
  characters, cap model at 120 chars and at most 8 specs of 60 chars. Raise ValueError if no model
  remains. Never include vendor names, prices or hospital details.
- normalise_domain(d) and host_allowed(url, allowlist): http/https only; host must equal an allowlisted
  domain or be a subdomain of it (reject lookalikes such as philips.co.in.evil.com or evilphilips.co.in).
- load_allowlist(): enabled domains from capex_ai.market_allowlist, cached 5 minutes.
- search(model_name, specs): if the allowlist is empty return {"status": "not_configured", "results": []}.
  Otherwise return cached results from market_results newer than MARKET_CACHE_DAYS (default 7); else
  run Databricks web search through the SQL AI Function ai_enrich on the app's warehouse (no API key):
  SELECT CAST(ai_enrich(:q, '<schema>', :sources, map('instructions', :ins, 'enableRationale', 'false'))
  AS STRING), where :sources = '[{"type": "web_search", "config": {"allowed_domains": <allowlist>}}]'
  and <schema> is a constant JSON literal (no single quotes) asking for an array "listings" of objects
  with source_url, product_name, model, seller, listed_price_inr (number, null if not stated),
  price_text, includes_gst (boolean), warranty, inclusions, key_specs. Instructions: report only what
  the pages state, never estimate a price, every listing must include its source_url.
- Parse the result: if error_message is set return status "error"; unwrap each {value} leaf; drop any
  listing whose source_url fails host_allowed (never trust the search filter alone); collect
  metadata.sources. If the SQL call itself fails (web search not enabled in this workspace/region),
  return status "unavailable" — never fail the review.
- Write one row to market_search_log (query, domains, returned URLs, kept URLs, status) and save kept
  listings to market_results. Use named SQL parameters for every value.
```

#### Prompt 7: Benchmark engine

```text
Create app-v2/agent_server/benchmark.py — pure Python standard library, no LLM calls. Every figure in a
review comes from here. Thresholds are env-tunable: ACCEPT_TOLERANCE 0.05, REJECT_THRESHOLD 0.25,
RECENT_MONTHS 6, STALE_INDEX_MONTHS 6, MIN_INDEX_OBS 3, WORKING_LIFE_YEARS 7.

1. parse_date: accept 2025-12-10, 2025-12-10 08:30:00, ISO with T, 10/12/2025, 10/12/25, 10-12-2025,
   10.12.2025; return None if unparseable.
2. Observed price index (NO fixed inflation rate): from observations {item_key, date, price}, keep only
   items bought at least twice; divide each price by that item's own median price; group by calendar
   quarter and take the median ratio per quarter, keeping quarters with >= MIN_INDEX_OBS observations;
   also keep the spread (min/max ratio) and count per quarter; rescale so the latest quarter = 1.0.
   Prices may rise or fall — e.g. a 2020 spike that later falls below 2019 must be reflected.
   Also support building an index from an external series (period, index_value).
3. adjust_price(price, purchased_date, index, today): adjusted = price × index[latest] / index[nearest
   quarter to purchase]; return raw price, adjusted price, low/high range from the quarter's spread,
   confidence (high if >= 10 observations in that quarter, medium otherwise; low if the index is not
   this item type's own or has any warning), and notes. If the index's latest quarter is
   older than STALE_INDEX_MONTHS, say movement since then is unknown and set confidence low.
4. price_references(offer, other_offers, market_listings, matches, indexes, today), ordered by tier:
   1 = other vendors' quotes in this review; 2 = authorized-site list prices labelled exact/equivalent
   (with URL); 3 = exact/equivalent purchases within RECENT_MONTHS; 4 = older exact/equivalent purchases
   adjusted with the first available index (item type → external → all items), or marked unadjusted
   with confidence "none" if no index. Variants are NEVER price references.
5. total_cost(offer, life_years, hist_amc_pct): maintenance years = life − max(warranty, included AMC
   years); annual maintenance = quoted AMC/CMC per year, else unit price × Kauvery's historical AMC %
   for this item (median amc_value / unit_rate of matches), else 0 with note "not costed". Apply
   amc_escalation_pct if quoted, else note no escalation assumed. Total = unit price + maintenance −
   FOC value. Return every component and its source.
6. gap_check(offer, matches): High if warranty is below the median of matches, High if AMC/CMC is
   missing when >= 50% of matches had it; Medium for missing FOC/training/installation that matches
   usually had, and for 100% advance payment.
7. verdict(variance_vs_best_reference, gaps): Insufficient data if no reference; Reject if variance >
   REJECT_THRESHOLD; Negotiate if variance > ACCEPT_TOLERANCE or any High gap; else Accept.
8. assess_item(offers, matches, market, indexes, life_years, today): per offer — references, variance,
   total cost, gaps, verdict; rank offers by total cost; recommended_vendor; and past suppliers from
   exact/equivalent matches who did not quote this time (past_suppliers_to_invite).
```

#### Prompt 8: Agent tools and instructions

```text
Update app-v2/agent_server/agent.py (OpenAI Agents SDK):
- Remove the tools score_line_item, cross_unit_history and recommend_vendor and any use of
  MODEL_ENDPOINT / the capex-worth-it endpoint.
- Keep parse_quotation_pdf, but validate volume_path against
  ^/Volumes/<catalog>/<schema>/<volume>/<file>.pdf (alphanumerics, _ - . only) before using it in SQL,
  and extend the extraction JSON with vendor_name, quote_ref, quote_date and per line item:
  amc_per_year, camc_per_year, amc_included_years, amc_escalation_pct, foc_value, specs (list).
- Add find_matches(item_description, make_brand="", model_no="", specs="") → calls
  matching.hybrid_search + matching.judge; stores the matched rows server-side in a dict keyed by a
  new match_id (2-hour expiry) and returns match_id with the labels and reasons — the LLM never
  passes historical figures between tools.
- Add market_search(match_id, model_name, specs: list[str]) → market.search, then
  matching.judge_listings; store listings under the match_id.
- Add benchmark_item(match_id, offers: list[Offer]) where Offer is a pydantic model (vendor_name and
  unit_rate required; qty, warranty_months, amc_present, amc_per_year, camc_per_year,
  amc_included_years, amc_escalation_pct, foc_present, foc_details, foc_value, delivery_lead_days,
  payment_terms, has_training, has_installation optional). Build indexes in order: this item
  type's repeat purchases, price_index_external, all items; get working life; call
  benchmark.assess_item. Use strict_mode=False on tools with list/object arguments.
- Replace the system instructions: when PDFs are uploaded, review immediately without asking
  questions. For every line item: find_matches → market_search → benchmark_item with ALL vendors'
  offers for that item. Present a verdict per item, the recommended vendor with total cost, the price
  references with tier and source (PO number/date or URL), adjustments as ranges with confidence,
  gaps, and past suppliers to invite. Never estimate a price, rate or inflation figure yourself; if a
  tool returns no data, say so.
```

#### Prompt 9: Multi-PDF upload

```text
In app-v2/static/index.html allow selecting several PDFs at once (multiple on the file input). Upload
each file through the existing upload endpoint, collect the returned volume paths, and if there is
more than one send: "Please review and compare these vendor quotation PDFs for the same requirement:
<path1>, <path2>, ...". Keep the single-file behaviour unchanged.
```

#### Prompt 10: App configuration and permissions

```text
Update app-v2/app.yaml: remove MODEL_ENDPOINT; add env AI_SCHEMA=capex_ai and
VS_INDEX=item_catalog_index. Update
app-v2/databricks.yml resources: remove the model-endpoint resource; add the embedding endpoint
databricks-gte-large-en (CAN_QUERY). Market search needs no extra resource: it runs through
ai_enrich on the existing SQL warehouse. Then give me the GRANT statements for the app's service principal:
USE SCHEMA on kauvey_poc.capex_ai; SELECT on item_catalog, item_catalog_index, market_allowlist,
price_index_external, item_working_life; SELECT and MODIFY on market_search_log and market_results.
```

#### Prompt 11: Tests

```text
Create pytest tests in app-v2/tests for benchmark.py and market.py:
- the index follows a spike-and-recover pattern; items bought once are ignored; too little data gives no index
- a purchase made at the price peak is adjusted DOWN; a stale index is flagged with low confidence
- reference tiers are ordered 1→4; variants never become references; an old purchase with no index
  is marked unadjusted
- total cost counts maintenance after warranty, subtracts FOC, uses the historical AMC % when the quote
  has none, and never guesses missing maintenance
- gap and verdict rules; a higher-priced quote with included AMC can win on total cost
- money (₹4,15,000 / Rs. 415000 / INR / lakh / crore / 415000/-) never appears in a search query
- lookalike domains and non-http URLs are rejected; results from non-allowlisted sites are dropped
- search returns not_configured when the allowlist is empty, and unavailable (not an exception) when
  ai_enrich web search fails
- parse_enrich keeps only allowlisted listings with a source_url and reports error_message
```

### After the prompts

1. **Redeploy the app** from the same source folder. The URL, conversation history and feedback stay
   as they are.
2. **Test four reviews:**
   - one quote
   - two or more quotes for the same requirement
   - an item never bought before (expect alternatives, no price claim)
   - one review that triggers market search. Then check `capex_ai.market_search_log`: only the model
     name and specs should have been sent, and only allowlisted URLs kept.
3. **After the parallel period,** delete the `capex-worth-it` endpoint, the `capex_worth_it` model and
   the three old SQL functions.
4. **After each gold refresh,** re-run Prompt 1's insert and sync the index. Schedule both as a job.

A complete reference implementation of every prompt is on the `web-search` branch of
https://github.com/simranvanjani/kauvery-capex-poc, if you'd rather compare against it or copy from it.
