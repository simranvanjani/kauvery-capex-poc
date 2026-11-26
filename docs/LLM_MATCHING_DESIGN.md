# CAPEX Copilot: LLM-Based Matching and Vendor Benchmarking

**Design document · v0.2 draft for review**
Kauvery Hospital × Databricks · Launch Accelerator
Authors: Simran Vanjani (Databricks) · Reviewers: Udhayakumar A, Data Engineering Team (Kauvery), Aparna Bansal (Databricks)

**Changes in v0.2:** price benchmarks now start from current market prices; old prices are adjusted
with an observed, month-by-month index instead of a fixed trend; quotes are compared on total cost
of ownership (warranty, AMC/CMC, FOC, inclusions), not price alone; multiple vendors are compared
side by side; a restricted market search adds current prices from authorized websites.

---

## 1. Summary

The CAPEX Copilot currently uses a custom ML model (`capex_worth_it`) to score vendor quotations
against Kauvery's purchase history. Following feedback from Udhayakumar A, we propose **removing the
ML model** and replacing the matching and scoring layer with an **LLM working on top of hybrid search**,
plus a transparent benchmark built from real prices.

For each quoted item, the copilot will:
1. work out what the item actually is and find its true equivalents in Kauvery's history, even when vendors name it differently;
2. compare the quote against **current market prices**: other quotes for the same purchase, and prices from authorized websites;
3. compare on **total cost of ownership** (price, warranty, AMC/CMC, free-of-cost items, inclusions), not price alone;
4. rank **all vendors**, including past suppliers who didn't quote this time, and recommend the best one.

The change touches only the consumption layer. **The gold tables stay exactly as they are.**

---

## 2. Why change

| Concern raised | What is actually happening today |
|---|---|
| **Outdated prices.** Hardware prices have risen sharply since 2024; the model scores against old prices. | The model compares a quote to the most recent comparable purchase with no adjustment for time or for the current market. |
| **No reasoning.** A fair or lower market price can be flagged as "too high". | The model was never trained on real "worth it" outcomes. Its target was generated from a weighting rubric, so it encodes a fixed formula, not judgment. |
| **Vendor naming differences.** Vendors describe the same item in very different ways. | History lookup requires an **exact match on the full item name**. "vTitan VP-2000 Syringe Pump" and "Syringe Infusion Pump, vTitan, Model VP2000" are treated as unrelated items. |
| **New items and variants.** Items outside the training data get misleading or missing scores. | When the exact name isn't found, the item is reported as having no history, even if a close variant was bought many times. |

Two root causes: **matching is done on strings, not meaning**, and **price is judged only against
the past, never against today's market.**

---

## 3. Goals and non-goals

**Goals**
- Recognize what a quoted item *is*, regardless of vendor wording.
- Find exact and equivalent historical purchases across all units and vendors.
- For items never bought before, say so and surface the closest historical alternatives, with spec differences spelled out.
- Judge price against **current market prices first**, with history as context.
- Benchmark on **total cost of ownership**, not unit price alone.
- Compare **all vendors** for a purchase and recommend the best one, with reasons.
- Keep the gold data model and the existing data pipeline unchanged.
- Remove the ML model, its serving endpoint, and the training step.

**Non-goals**
- Letting the LLM estimate prices from its own general knowledge. Every price must come from a quote, an authorized website, or Kauvery's purchase records, and the source is always shown (see §8).
- Searching the open web. Market search is restricted to an allowlist of authorized websites (see §5.6).
- Building or operating a separate vector database.
- Automatic retraining from user feedback. Feedback continues to be captured for review (Monitor page).

---

## 4. Architecture

### 4.1 App flow today

```mermaid
flowchart LR
    PDF[Quotation PDF] --> P[PDF parse<br/>ai_parse_document + ai_query]
    P --> L[Line items]
    L --> S[ML model endpoint<br/>capex-worth-it]
    L --> H[History lookup<br/>exact item-name match]
    L --> V[Vendor ranking<br/>exact item-name match]
    S --> A[Agent writes review]
    H --> A
    V --> A
```

### 4.2 App flow proposed

```mermaid
flowchart TB
    PDF["One or more quotation PDFs<br/>for the same requirement"] --> P["PDF parse (unchanged)"]
    P --> L[Line items per vendor]
    L --> M["find_matches<br/>hybrid search + LLM judge"]
    L --> MS["market_search<br/>model name + specs only,<br/>authorized sites only"]
    M --> PB["price_benchmark<br/>current market first,<br/>observed index for old prices"]
    MS --> PB
    L --> TCO["tco<br/>price + warranty + AMC/CMC<br/>+ FOC + inclusions"]
    PB --> TCO
    M --> VC["vendor_comparison<br/>all quotes + past suppliers"]
    TCO --> VC
    VC --> VD["Verdict + recommended vendor<br/>(rules)"]
    VD --> A["LLM writes the review<br/>every figure cites its source"]
```

### 4.3 What changes

| | Component | Status |
|---|---|---|
| **Kept** | Gold tables (`extracted_pdf_datas`) and the Oracle → gold pipeline | Unchanged |
| **Kept** | PDF parsing | Unchanged |
| **Kept** | App UI, conversation history (Lakebase), feedback, Monitor page | Unchanged |
| **Changed** | PDF upload: accepts several quotes for the same requirement in one review | Extended |
| **Added** | `item_catalog` (normalized item card per historical line) + hybrid search index | New, derived from gold |
| **Added** | LLM judge step | New |
| **Added** | Restricted market search, site allowlist, search audit log | New |
| **Added** | Total-cost-of-ownership calculation | New |
| **Changed** | Price benchmark: current market first, observed index for old prices | Rewritten |
| **Changed** | Vendor comparison: all quotes + past suppliers, ranked on total cost | Rewritten |
| **Changed** | Gap check: same rules as today, standalone step | Moved |
| **Removed** | `capex_worth_it` ML model, `capex-worth-it` endpoint, training notebook, `price_fairness` function | Deleted |

---

## 5. Components

### 5.1 Data layer (unchanged)

`purchase_capex_catalog.gold.extracted_pdf_datas` remains the single source of truth. Nothing writes
to it. All new assets only read from it and can be dropped without affecting gold.

### 5.2 `item_catalog` and hybrid search

Vendor naming differences are resolved **once, when the catalog is built**, not on every query. For
each historical line item, an LLM (`ai_query`, batch) writes a consistent item card:

| Column | Source | Example |
|---|---|---|
| `line_id` | Gold (stable key) | `PO-2025-05965#3` |
| price, date, vendor, unit, warranty, AMC/CMC, FOC fields | Gold, copied as is | — |
| `item_type` | LLM | `syringe pump` |
| `canonical_name` | LLM | `vTitan VP-2000 single-channel syringe pump` |
| `key_specs` | LLM | `channels: 1; syringe sizes: 5–60 ml; battery: 6 h` |

The LLM only *describes* each row; it never changes recorded values. The table lives in a separate
schema (proposed: `capex_ai`) so gold stays untouched.

A Databricks Vector Search **Delta Sync index** on `item_catalog` keeps itself in sync with the table.
Each query is **hybrid**: semantic similarity (matches meaning) plus BM25 keyword matching (matches
exact tokens such as model numbers), merged by rank. It's queried with `vector_search()`
(`query_type => 'HYBRID'`) and returns the top ~20 candidates per quoted line item. No separate
database, no embedding pipeline to build.

### 5.3 LLM judge

For each quoted line item, the LLM receives the quoted item and the ~20 candidates and labels each:

| Label | Meaning | Example |
|---|---|---|
| `exact` | Same product and model | Quote: vTitan VP-2000 · History: vTitan VP2000 Syringe Pump |
| `equivalent` | Same product class and specs, different brand or naming | Another brand's single-channel syringe pump with matching specs |
| `variant` | Same product class, different specs | Quote: 22" monitor · History: 18" monitor |
| `unrelated` | Retrieved by search but not the same kind of item | Quote: syringe pump · History: syringe (consumable) |

Output per line item (structured):

```json
{
  "quoted_item": "vTitan VP-2000 Syringe Pump",
  "outcome": "matched",
  "matches": [
    {"line_id": "PO-2025-0417#2", "label": "exact", "confidence": 0.95,
     "reason": "Same brand and model; naming differs only in punctuation."},
    {"line_id": "PO-2024-0902#1", "label": "variant", "confidence": 0.85,
     "reason": "Same vendor, dual-channel model.",
     "spec_differences": ["channels: 2 vs 1"]}
  ]
}
```

`outcome` is one of `matched`, `new_item_with_alternatives`, or `new_item_no_history`. The same
judge is reused to check market-search results (§5.6). It runs on a Databricks-hosted foundation
model (currently Claude Sonnet 4.5); the model is a configuration setting.

### 5.4 Price benchmark

Prices are compared against the best available evidence, in this order of trust:

| Priority | Reference | How it's used |
|---|---|---|
| 1 | **Other quotes for the same requirement** (uploaded together) | Direct comparison. The strongest evidence of the lowest current market price. |
| 2 | **Current market prices from authorized websites** (§5.6) | Direct comparison, shown with source link and date. |
| 3 | **Kauvery's recent purchases** (last ~6 months, exact/equivalent matches) | Direct comparison. |
| 4 | **Kauvery's older purchases** | Adjusted to today with the observed price index below, shown as a range. |

Only `exact` and `equivalent` matches are used as price benchmarks. Variants are shown for reference only.

**Observed price index, not an assumed rate.** Prices don't move smoothly. Pandemics, wars and
supply-chain shocks cause spikes, and older technology often gets cheaper. So no fixed inflation
rate is ever assumed. The index is built **month by month (or quarter by quarter) from prices
actually observed**, and can go up, down, or spike and recover:

- **Kauvery's own repeat purchases.** For each item type, compare what was paid for the *same* item at different times (comparing the same item avoids distortion from a changing mix of models). The median of those changes per period, chained over time, gives the index.
- **Fallback: India's Wholesale Price Index (WPI)**, published monthly by the Office of the Economic Adviser, for item types where Kauvery's own repeat purchases are too few.

```
adjusted price = historical price × index(latest period) ÷ index(purchase period)
```

Illustrative only. An item bought at a 2020 pandemic peak is adjusted *down*, so the old high
price doesn't make today's quote look cheap:

```
period   2019   2020   2021   2022   2023   2024
index    1.00   1.45   1.20   1.10   0.95   0.92
```

**Confidence and honesty.** Adjusted figures are shown as a **range**, wider for older purchases and
thinner data, and always next to the raw price and its date. If an item hasn't been bought recently
and the index has gaps, the review says so plainly (*"Last purchased 2022; price movement since then
is uncertain. Compare against current quotes."*) and doesn't present a confident adjusted figure.

### 5.5 Total cost of ownership

Quotes are compared on what the equipment costs over its working life, not on unit price:

```
Total cost of ownership (over the working life for that item type, e.g. 7 years)
  = unit price
  + maintenance after warranty   (years not covered × AMC/CMC per year, with escalation)
  + cost of anything missing     (training, installation, accessories, priced from past purchases)
  − value of free items          (FOC consumables / accessories)
```

Each component is benchmarked against what Kauvery typically gets, using existing gold columns
(`warranty_months`, `amc_value`, `camc_value`, `foc_details`, `foc_value`):

| Component | Benchmarked against |
|---|---|
| Price | §5.4 |
| Warranty | Typical warranty on matched purchases |
| AMC / CMC cost | Typical AMC as a % of equipment price for that item type in Kauvery's history; escalation from history or the quote's own terms |
| FOC | What vendors typically bundled for matched purchases |
| Training / installation | Included or not; if not, priced from past purchases |

Factors that can't be converted to rupees are shown alongside the total, not mixed into it:
**delivery time**, **payment terms** (e.g. 100% advance vs. on installation), and **vendor track
record with Kauvery** (past orders, units served).

### 5.6 Market search (restricted)

Adds current prices and official specs from **authorized websites only**. Two rules are enforced in
code, not left to the LLM's instructions.

**Rule 1: only model name and specs leave Databricks.** The search tool accepts only those two
inputs and builds the query itself. The LLM never writes the query text, so prices, vendor names,
or hospital details can't be included.

```python
def market_search(model_name: str, specs: list[str]) -> list[dict]:
    query = f"{model_name} " + " ".join(specs)   # nothing else can get into the query
    ...
```

**Rule 2: only authorized websites are searched.** Two layers, so a provider error can't leak
results through:
1. The search request is restricted to the allowlisted domains (`allowed_domains` on `ai_enrich` web search).
2. Every result is checked in code; anything whose address isn't on the allowlist is dropped before the LLM sees it. Pages are opened only from allowlisted addresses.

**Allowlist.** Maintained by Kauvery's admins in a table, not in code:

| Domain | Type | Used for |
|---|---|---|
| Manufacturer sites (e.g. Philips, GE, Siemens, Mindray India) | Manufacturer | Official specs |
| gem.gov.in | Government marketplace | Prices |
| Kauvery's authorized distributors | Distributor | Prices, inclusions |

**Audit log.** Every query sent out is recorded: query text, time, domains searched, results
returned. This shows exactly what left the workspace.

**Using the results.** An LLM extracts price, seller, date, warranty, AMC, FOC and specs from each
result. The judge (§5.3) checks it's the same or an equivalent item. Results are saved with source
and date so reviews are repeatable and searches aren't repeated. Market prices are shown with their
source and treated as list prices (they may differ from negotiated rates, GST treatment, or
inclusions, and the review notes such differences).

**Expectations.** Manufacturer sites usually publish specs, not prices. They're still useful for
catching a quote whose specs don't match the official model. Prices will mostly come from GeM and
authorized distributors. Expect usable prices for some items, not all.

**Provider.** Databricks web search through the SQL AI Function `ai_enrich` (Beta), with a
`web_search` knowledge source restricted by `allowed_domains`. It runs on the app's SQL warehouse,
so there's no third-party API key or outbound call from the app. It returns the listings in a fixed
schema, plus `metadata.sources`, and every listing URL is re-checked against the allowlist in code.
Requirements:
- available in Azure Central India with cross-Geo processing enabled, which the app already needs
  for Claude and Llama
- a workspace admin may need to turn on web search under Previews
- not available in workspaces with the HIPAA compliance profile
- the model writes the search queries from the input, and they go to Databricks' search provider,
  so the input is only the model name and specs

If web search is unavailable, the tool returns `unavailable` and the review continues with the
other price references.

### 5.7 Vendor comparison and recommendation

Candidates come from two places:
1. **Every quote uploaded for this requirement.** The app accepts several quotes in one review.
2. **Past suppliers** of matching items who didn't quote this time, flagged as "worth inviting to quote."

Illustrative output:

| Vendor | Price | Warranty | AMC/CMC | FOC | 7-yr total cost | Delivery | Payment | Past orders |
|---|---|---|---|---|---|---|---|---|
| **B ★** | ₹3.30L | 36 mo | 2-yr CAMC incl. | Consumables 1 yr | **₹4.6L** | 45 days | On installation | 12 |
| A | ₹3.00L | 12 mo | None | None | ₹5.4L | 95 days | 100% advance | 3 |
| C (didn't quote) | ₹3.20L (2024) | 24 mo | 1-yr AMC | Yes | ~₹4.9L | — | — | 8 |

> **Recommend Vendor B.** About 10% higher upfront than A, but roughly ₹80K lower over 7 years
> because warranty and CAMC are included, and no 100% advance. Vendor C supplied this item 8 times
> before. Worth inviting to quote.

The ranking is calculated: total cost first, then non-price limits set by Kauvery (e.g. delivery
under 60 days). The LLM explains the result; it doesn't decide it.

### 5.8 Gap check and verdict

The inclusion checks (warranty below norm, missing AMC/CMC, FOC, training, installation) stay as
deterministic rules, citing historical purchases that did include each item.

The **Accept / Negotiate / Reject** verdict comes from transparent rules:
- Total cost at or below the best available reference (other quotes, market, adjusted history), within a tolerance → **Accept**, however far the price is above an old purchase.
- Above the best reference, or any high-severity gap → **Negotiate**.
- Well above every reference with major gaps → **Reject**.

Thresholds are configuration values Kauvery can tune. The review always shows why a verdict was reached.

### 5.9 Agent tools

| Today | Proposed |
|---|---|
| `parse_quotation_pdf` | `parse_quotation_pdf` (now also extracts vendor, AMC/CMC rates, FOC value; called once per uploaded quote) |
| `score_line_item` (ML endpoint) | `find_matches`: hybrid search + LLM judge; returns a `match_id` |
| — | `market_search`: restricted, model name + specs only |
| `cross_unit_history`, `recommend_vendor` (exact name) | `benchmark_item`: price references, observed index, total cost, gap check, verdict and vendor ranking for all offers on one requirement |

The calculation steps (§5.4, §5.5, §5.7, §5.8) run inside a single `benchmark_item` tool, implemented as
pure, unit-tested functions (`agent_server/benchmark.py`). Matched history rows and market listings stay
server-side behind the `match_id`, so the LLM never copies figures between tools and can't alter them.

---

## 6. How the key scenarios play out

| Scenario | Today | Proposed |
|---|---|---|
| Same item, different vendor wording | **"No history"** | Matched (`exact` / `equivalent`), with the reason shown |
| Price far above an old purchase, but prices have risen market-wide | **Flagged "too high"** | Compared to other quotes and current market prices first; Accept if it's at or below the market |
| Old purchase made at a price spike (e.g. 2020) | Today's quote looks cheap | Old price adjusted *down* with the observed index |
| Cheapest unit price, but no warranty or AMC | Scored on price | Ranked on total cost; a higher-priced quote with CAMC can win |
| Same product class, different specs (22" vs 18") | **"No history"** | *"⚠️ New item: a 22" model hasn't been purchased before. Closest: 18" model, bought 4 times, last at ₹X; differs in screen size and resolution."* |
| Genuinely new product type | "No history" | Flagged as new; compared on other quotes and market prices if available; otherwise inclusions and terms only |
| Quote's specs don't match the manufacturer's official specs | Not checked | Flagged from the manufacturer site |

---

## 7. What the LLM will and will not do

**Will**
- Interpret what a quoted item is and compare items by meaning, not wording.
- Decide which historical purchases and market listings are true matches, and explain why.
- Extract prices and terms from quotes and authorized web pages.
- Explain benchmark results, total-cost comparisons and the vendor recommendation in plain language.

**Will not**
- Estimate a price from its own general knowledge, or assume an inflation rate. Every figure comes from a quote, an authorized website, or Kauvery's records, with its source shown.
- Write search queries or choose which websites to search.
- Alter any recorded value in Kauvery's data.
- Decide the verdict or vendor ranking. Those are calculated by rules; the LLM explains them.

---

## 8. Evaluation

Measured against labeled examples before switching the app over.

**Labeled set (from Kauvery's capex team):** 30–50 quoted line items, each paired with the historical
purchase(s) it should match: ~20 with an exact/equivalent match under different wording, ~10 variants,
~10 genuinely new items. Plus 5–10 past purchase decisions with multiple quotes, to check the vendor
recommendation.

**Metrics (proposed targets, to be agreed):**

| Metric | What it measures | Target |
|---|---|---|
| Retrieval recall@20 | Correct match appears in the top 20 search results | ≥ 95% |
| Judge accuracy | Correct label (exact / equivalent / variant / unrelated) | ≥ 85% |
| New-item detection | New items flagged as new; known items not flagged | ≥ 90% |
| Market search coverage | Share of line items with at least one usable price from an authorized site | Measured in a 15–20 item pilot; no target until then |
| Vendor recommendation agreement | Recommendation matches the vendor the capex team actually chose (or a defensible alternative) | Reviewed case by case |

Evaluation runs with MLflow, so results are repeatable after any change to prompts, models, the
catalog, or the allowlist.

---

## 9. Install and operations

**Installer changes.** Model training and the serving endpoint are removed. New steps:

| Step | What |
|---|---|
| Build `item_catalog` | Batch `ai_query` over history, then incremental after each gold refresh |
| Create search index | Vector Search endpoint + Delta Sync index on `item_catalog` |
| Create allowlist + audit log tables | Admin-maintained allowlist; append-only query log |
| Configure market search | Load the allowlist; confirm `ai_enrich` web search is enabled (Previews, cross-Geo) |
| Create benchmark functions | Price index, total cost, vendor comparison |

**Refresh.** After each gold refresh, a small scheduled job adds item cards for new rows and updates
the price index; the search index syncs automatically.

**Latency.** Per line item: one hybrid search (~1 s), one judge call and one market search (a few
seconds each). Line items and quotes are processed in parallel; saved market results are reused.

**Cost.** Removes an always-provisioned model serving endpoint. Adds a Vector Search endpoint, a
one-time batch LLM pass over history (then incremental), one judge call per line item, and
`ai_enrich` web search usage.

**Requirements.** `vector_search()` runs on serverless or pro SQL warehouses (not classic). Change
Data Feed must be enabled on `item_catalog` (the derived table, not gold). Market search needs
`ai_enrich` web search enabled in the workspace (Previews, cross-Geo processing).

---

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Judge mislabels a match | Labeled evaluation (§8); a reason per match, shown in the review; only `exact` / `equivalent` drive prices |
| Thin or patchy data makes the price index unreliable | WPI fallback; ranges instead of point figures; raw price always shown; explicit "uncertain" message |
| Authorized sites don't publish prices | Prioritize competing quotes; measure coverage in a pilot before relying on it |
| Web list prices aren't comparable to negotiated rates | Shown as list prices with source; differences (GST, inclusions) called out |
| Something other than model name and specs is sent out | Query built in code from two fields only; every query logged |
| Results from non-authorized sites | Domain filter on the search request plus an allowlist check in code |
| `vector_search()` and `ai_enrich` web search are in preview/beta | Python SDK path for search; market search degrades to `unavailable` and reviews continue on quotes and history |

---

## 11. Rollout

1. **Build and evaluate (offline).** `item_catalog`, search index, judge, price index and total cost on Kauvery's data; run the evaluation set. No change to the live app.
2. **Market search pilot.** Run restricted search on 15–20 real line items with Kauvery's allowlist; measure coverage and accuracy.
3. **Review with Kauvery.** Metrics plus side-by-side reviews against today's output.
4. **Switch the app.** New tools and multi-quote upload; keep the old endpoint briefly for comparison.
5. **Decommission.** Remove the ML model, endpoint and training notebook; update the installer.

---

## 12. Decisions and inputs needed from Kauvery

| # | Item | Why it matters |
|---|---|---|
| Q1 | Does `extracted_pdf_datas` have a stable per-line key (e.g. PO number + line number)? | The search index needs a unique key per row |
| Q2 | Is there an item master or category in Oracle we can bring in? | Improves item cards and the per-type price index |
| Q3 | Who provides the 30–50 labeled examples (and past multi-quote decisions)? | Required to sign off on accuracy |
| Q4 | The allowlist: which manufacturer sites, distributors, and GeM? | Defines where market prices and specs can come from |
| Q5 | Approval to send model name and specs (only) to the search provider | Market search sends this outside Databricks |
| Q6 | Can a workspace admin enable web search (Previews) and cross-Geo processing? | Required for `ai_enrich` web search |
| Q7 | Working life per item type (e.g. monitor 7 years, CT scanner 10) | Sets the total-cost period |
| Q8 | Non-price factors that matter and their limits (delivery, payment terms, service support) | Drives the vendor ranking beyond total cost |
| Q9 | Will the team upload all quotes for a requirement together? | Needed for side-by-side vendor comparison |
| Q10 | Is a separate `capex_ai` schema for derived tables acceptable? | Keeps gold untouched |
| Q11 | Confirm a serverless or pro SQL warehouse is available | Required for `vector_search()` |
