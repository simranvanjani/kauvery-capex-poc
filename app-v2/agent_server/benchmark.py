"""Price benchmark, total cost of ownership, gap check, verdict and vendor ranking.

Pure functions (stdlib only, no Databricks calls) so every figure in a review is computed here and
unit-tested — the LLM explains these results, it never produces a number itself.

Prices are compared against the best available evidence, in order of trust:
  1. other quotes for the same requirement
  2. current prices from authorized websites (market search)
  3. Kauvery's recent purchases (exact / equivalent matches), inflated to today
  4. Kauvery's older purchases, inflated to today

Inflation: every historical price is brought to today's terms before it is compared or scored.
An OBSERVED price index (Kauvery repeat purchases, or a Kauvery-loaded external index such as WPI)
is used for the period it covers; any months it does not cover (after its last quarter, or the whole
period when there is no index) are inflated at INFLATION_PCT per year — a configured rate, always
labelled as assumed. Set INFLATION_PCT=0 to disable the assumed-rate fallback.

Scoring: an offer is judged on the WORSE of (a) total cost vs the best competing quote and (b) unit
price vs the inflation-adjusted Kauvery purchase, so an offer that is the cheapest of several
inflated quotes still gets flagged against what Kauvery paid (in today's money).
"""
from __future__ import annotations

import os
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime

ACCEPT_TOLERANCE = float(os.getenv("ACCEPT_TOLERANCE", "0.05"))   # within +5% of the best reference
REJECT_THRESHOLD = float(os.getenv("REJECT_THRESHOLD", "0.25"))   # >25% above the best reference
RECENT_MONTHS = int(os.getenv("RECENT_MONTHS", "6"))              # purchases this recent need no adjustment
STALE_INDEX_MONTHS = int(os.getenv("STALE_INDEX_MONTHS", "6"))    # index older than this -> warn
MIN_INDEX_OBS = int(os.getenv("MIN_INDEX_OBS", "3"))              # observations needed per period
DEFAULT_WORKING_LIFE = float(os.getenv("WORKING_LIFE_YEARS", "7"))
MAX_DELIVERY_DAYS = int(os.getenv("MAX_DELIVERY_DAYS", "0")) or None
INFLATION_PCT = float(os.getenv("INFLATION_PCT", "5.0"))         # assumed %/yr, only where no index covers

BENCHMARK_LABELS = ("exact", "equivalent")   # only these drive price figures; variants are reference only


# ---------------------------------------------------------------------------- parsing helpers
def to_float(v) -> float | None:
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


def parse_date(v) -> date | None:
    if v in (None, ""):
        return None
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    s = str(v).strip()
    for cand in dict.fromkeys((s, s[:19], s[:10], s.split(" ")[0], s.split("T")[0])):
        for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S",
                    "%d/%m/%Y", "%d/%m/%y", "%d-%m-%Y", "%d-%m-%y", "%d.%m.%Y"):
            try:
                return datetime.strptime(cand, fmt).date()
            except ValueError:
                continue
    return None


def quarter(d: date) -> tuple[int, int]:
    return (d.year, (d.month - 1) // 3 + 1)


def qlabel(q: tuple[int, int]) -> str:
    return f"{q[0]}-Q{q[1]}"


def months_between(a: date, b: date) -> int:
    return (b.year - a.year) * 12 + (b.month - a.month)


def _quartiles(xs: list[float]) -> tuple[float, float]:
    if len(xs) < 2:
        return xs[0], xs[0]
    q = statistics.quantiles(xs, n=4, method="inclusive")
    return q[0], q[2]


# ---------------------------------------------------------------------------- observed price index
@dataclass
class PriceIndex:
    """Quarterly index normalised so the latest observed quarter = 1.0. Built from prices actually
    paid, so it rises, falls, or spikes and recovers exactly as the data did."""
    values: dict          # quarter -> index value
    spread: dict          # quarter -> (q25, q75) of normalised prices that quarter
    counts: dict          # quarter -> observations
    latest: tuple
    source: str = "Kauvery repeat purchases"

    def nearest(self, q: tuple) -> tuple | None:
        prior = [p for p in self.values if p <= q]
        if prior:
            return max(prior)
        return min(self.values) if self.values else None


def build_index(observations, source: str = "Kauvery repeat purchases",
                min_obs: int = MIN_INDEX_OBS) -> PriceIndex | None:
    """observations: iterable of {"item_key", "date", "price"}.

    Each item's prices are divided by that item's own median price, so a period that happened to
    buy premium models doesn't look like inflation. Only items bought in 2+ quarters carry
    information about price movement. The index for a quarter is the median of those normalised
    prices; quarters with fewer than `min_obs` observations are left out rather than guessed."""
    by_item = defaultdict(list)
    for o in observations:
        d, p = parse_date(o.get("date")), to_float(o.get("price"))
        if d and p and p > 0 and o.get("item_key"):
            by_item[o["item_key"]].append((quarter(d), p))
    ratios = defaultdict(list)
    for pts in by_item.values():
        if len({q for q, _ in pts}) < 2:
            continue
        med = statistics.median(p for _, p in pts)
        for q, p in pts:
            ratios[q].append(p / med)
    periods = sorted(q for q, r in ratios.items() if len(r) >= min_obs)
    if len(periods) < 2:
        return None
    base = statistics.median(ratios[periods[-1]])
    return PriceIndex(
        values={q: statistics.median(ratios[q]) / base for q in periods},
        spread={q: tuple(x / base for x in _quartiles(ratios[q])) for q in periods},
        counts={q: len(ratios[q]) for q in periods},
        latest=periods[-1], source=source)


def index_from_series(rows, source: str) -> PriceIndex | None:
    """External index (e.g. India WPI) loaded by Kauvery: rows of {"period", "index_value"}."""
    vals = {}
    for r in rows:
        d, v = parse_date(r.get("period")), to_float(r.get("index_value"))
        if d and v and v > 0:
            vals[quarter(d)] = v
    if len(vals) < 2:
        return None
    latest = max(vals)
    base = vals[latest]
    return PriceIndex(values={q: v / base for q, v in vals.items()},
                      spread={q: (v / base, v / base) for q, v in vals.items()},
                      counts={q: 0 for q in vals}, latest=latest, source=source)


def adjust_price(price: float, purchased: date, idx: PriceIndex, today: date) -> dict:
    """Bring an old purchase price to today's terms with an observed index. Returns a range, not
    just a point, plus explicit notes when movement after the index's last quarter is unknown."""
    qp = idx.nearest(quarter(purchased))
    point = price / idx.values[qp]
    lo_r, hi_r = idx.spread[qp]
    notes = []
    if quarter(purchased) not in idx.values:
        notes.append(f"No index point for {qlabel(quarter(purchased))}; used {qlabel(qp)}.")
    latest_end = date(idx.latest[0], idx.latest[1] * 3, 28)
    if months_between(latest_end, today) > STALE_INDEX_MONTHS:
        notes.append(f"Price movement after {qlabel(idx.latest)} is unknown: the data behind this "
                     f"index stops there. Compare against current quotes before deciding.")
    n = idx.counts.get(qp, 0)
    confidence = ("low" if notes or idx.source != "Kauvery repeat purchases (this item type)"
                  else "high" if n >= 10 else "medium")
    return {"raw_price": round(price, 2), "adjusted_price": round(point, 2),
            "range": [round(price / hi_r, 2), round(price / lo_r, 2)] if lo_r > 0 and hi_r > 0 else None,
            "purchase_period": qlabel(quarter(purchased)), "index_latest_period": qlabel(idx.latest),
            "index_source": idx.source, "observations": n, "confidence": confidence, "notes": notes}


def _quarter_end(q: tuple) -> date:
    return date(q[0], q[1] * 3, 28)


def inflate_to_today(price: float, purchased: date, idx: PriceIndex | None, today: date,
                     inflation_pct: float = INFLATION_PCT) -> dict:
    """Bring a historical price to today's terms.

    1. Observed index (if any) for the period it covers -> price in the index's latest-quarter terms.
    2. Months not covered by the index (or the whole period when there is no index) -> compounded at
       the assumed annual `inflation_pct`. Every step is listed so the review can show its working."""
    steps, notes = [], []
    point, rng, start = float(price), None, purchased
    confidence, n, source = "low", 0, None
    if idx:
        adj = adjust_price(price, purchased, idx, today)
        point, rng = adj["adjusted_price"], adj["range"]
        n, source, confidence = adj["observations"], adj["index_source"], adj["confidence"]
        notes += [x for x in adj["notes"] if "unknown" not in x]
        steps.append({"method": "observed price index", "source": idx.source,
                      "from_period": adj["purchase_period"], "to_period": adj["index_latest_period"],
                      "factor": round(point / price, 4) if price else None})
        start = max(purchased, _quarter_end(idx.latest))
    gap = max(0, months_between(start, today))
    if gap and inflation_pct > 0:
        f = (1 + inflation_pct / 100) ** (gap / 12)
        point = point * f
        rng = [round(x * f, 2) for x in rng] if rng else None
        steps.append({"method": "assumed inflation rate", "rate_pct_per_year": inflation_pct,
                      "from": start.isoformat(), "to": today.isoformat(), "months": gap,
                      "factor": round(f, 4)})
        notes.append(f"{gap} months ({start.isoformat()} to {today.isoformat()}) not covered by an observed "
                     f"index; inflated at the assumed {inflation_pct:g}% per year (INFLATION_PCT).")
        if not idx or gap > STALE_INDEX_MONTHS:
            confidence = "low"
    elif gap > STALE_INDEX_MONTHS:
        notes.append(f"Price movement since {start.isoformat()} is unknown and the assumed inflation rate "
                     "is disabled (INFLATION_PCT=0). Treat as an old reference only.")
        confidence = "none" if not idx else "low"
    return {"raw_price": round(float(price), 2), "adjusted_price": round(point, 2),
            "inflation_factor": round(point / price, 4) if price else None, "range": rng,
            "purchase_date": purchased.isoformat(), "steps": steps, "index_source": source,
            "observations": n, "confidence": confidence, "notes": notes}


# ---------------------------------------------------------------------------- price references
def _benchmark_rows(matches: list[dict]) -> list[dict]:
    return [m for m in matches if m.get("label") in BENCHMARK_LABELS and to_float(m.get("unit_rate"))]


def price_references(offer: dict, other_offers: list[dict], market: list[dict], matches: list[dict],
                     indexes: list[PriceIndex], today: date,
                     inflation_pct: float = INFLATION_PCT) -> list[dict]:
    """All usable price references for one offer, ordered by trust (tier 1 first)."""
    refs = []
    others = [o for o in other_offers if to_float(o.get("unit_rate"))]
    if others:
        best = min(others, key=lambda o: to_float(o["unit_rate"]))
        refs.append({"tier": 1, "source": "other quotes for this requirement",
                     "price": to_float(best["unit_rate"]), "vendor": best.get("vendor_name")})
    listed = [m for m in market if m.get("label") in BENCHMARK_LABELS and to_float(m.get("listed_price_inr"))]
    if listed:
        best = min(listed, key=lambda m: to_float(m["listed_price_inr"]))
        official = best.get("source_kind") == "oem_official"
        refs.append({"tier": 2, "source": (f"{best.get('manufacturer')} official website (list price)" if official
                                           else "authorized website (list price)"),
                     "price": to_float(best["listed_price_inr"]), "url": best.get("url"),
                     "fetched_at": best.get("fetched_at")})
    dated = sorted(((parse_date(m.get("po_date")), m) for m in _benchmark_rows(matches)),
                   key=lambda t: t[0] or date.min, reverse=True)
    dated = [(d, m) for d, m in dated if d]
    if dated:
        d, m = dated[0]
        base = {"line_id": m.get("line_id"), "vendor": m.get("vendor_name"),
                "unit": m.get("unit_name"), "date": d.isoformat()}
        recent = months_between(d, today) <= RECENT_MONTHS
        idx = next((i for i in indexes if i), None)
        adj = inflate_to_today(to_float(m["unit_rate"]), d, idx, today, inflation_pct)
        adjusted = adj["inflation_factor"] not in (None, 1.0)
        label = "Kauvery recent purchase" if recent else "Kauvery older purchase"
        refs.append({"tier": 3 if recent else 4,
                     "source": f"{label}, {'inflation-adjusted' if adjusted else 'NOT adjusted'}",
                     "price": adj["adjusted_price"], "raw_price": adj["raw_price"],
                     "confidence": adj["confidence"], "adjustment": adj, "notes": adj["notes"], **base})
    return refs


# ---------------------------------------------------------------------------- total cost of ownership
def historical_amc_pct(matches: list[dict]) -> float | None:
    """Median annual AMC/CMC as a share of equipment price on matched purchases."""
    pcts = []
    for m in _benchmark_rows(matches):
        amc = to_float(m.get("amc_value")) or to_float(m.get("camc_value"))
        price = to_float(m.get("unit_rate"))
        if amc and price:
            pcts.append(amc / price)
    return statistics.median(pcts) if pcts else None


def total_cost(offer: dict, life_years: float, hist_amc_pct: float | None) -> dict:
    """Per-unit cost over the working life:
    price + maintenance after warranty/included AMC − value of free items. Anything that can't be
    priced from the quote or Kauvery's history is listed as 'not costed', never guessed."""
    price = to_float(offer.get("unit_rate")) or 0.0
    notes = []
    covered = (to_float(offer.get("warranty_months")) or 0) / 12 + (to_float(offer.get("amc_included_years")) or 0)
    maint_years = max(0.0, life_years - covered)
    annual = to_float(offer.get("amc_per_year")) or to_float(offer.get("camc_per_year"))
    if annual:
        annual_src = "quote"
    elif hist_amc_pct:
        annual = price * hist_amc_pct
        annual_src = f"Kauvery history (median {hist_amc_pct:.1%} of price per year)"
    else:
        annual_src = None
        if maint_years:
            notes.append(f"{maint_years:.1f} years of maintenance after warranty not costed: no AMC rate "
                         "in the quote or in Kauvery's history for this item.")
    esc = (to_float(offer.get("amc_escalation_pct")) or 0) / 100
    if annual and not offer.get("amc_escalation_pct"):
        notes.append("No AMC escalation stated in the quote; none applied.")
    maintenance = 0.0
    if annual:
        full, frac = int(maint_years), maint_years - int(maint_years)
        maintenance = sum(annual * (1 + esc) ** i for i in range(full)) + annual * (1 + esc) ** full * frac
    foc = to_float(offer.get("foc_value")) or 0.0
    if offer.get("foc_present") and not foc:
        notes.append("Free-of-cost items included but not valued in the quote.")
    for flag, label in (("has_training", "training"), ("has_installation", "installation")):
        if offer.get(flag) is False:
            notes.append(f"{label.capitalize()} not included and not costed (no price data).")
    return {"unit_price": round(price, 2), "life_years": life_years,
            "covered_years": round(covered, 2), "maintenance_years": round(maint_years, 2),
            "annual_maintenance": round(annual, 2) if annual else None,
            "annual_maintenance_source": annual_src, "maintenance_cost": round(maintenance, 2),
            "foc_value": round(foc, 2), "total": round(price + maintenance - foc, 2), "notes": notes}


# ---------------------------------------------------------------------------- gaps + verdict
def gap_check(offer: dict, matches: list[dict]) -> list[dict]:
    rows = _benchmark_rows(matches)
    gaps = []

    def cite(pred):
        r = next((m for m in rows if pred(m)), None)
        return (f"Kauvery purchase {r.get('line_id')} ({r.get('vendor_name')}, {r.get('po_date')}) "
                "included this.") if r else None

    warr = [to_float(m.get("warranty_months")) for m in rows if to_float(m.get("warranty_months"))]
    offered = to_float(offer.get("warranty_months")) or 0
    if warr:
        typical = statistics.median(warr)
        if offered < typical:
            gaps.append({"component": "Warranty", "severity": "High",
                         "message": f"Warranty {offered:g} months, below the {typical:g} months Kauvery "
                                    "typically gets for this item.",
                         "citation": cite(lambda m: (to_float(m.get("warranty_months")) or 0) >= typical)})
    if rows:
        has_amc = lambda m: bool(to_float(m.get("amc_value")) or to_float(m.get("camc_value")))
        if sum(map(has_amc, rows)) / len(rows) >= 0.5 and not offer.get("amc_present"):
            gaps.append({"component": "AMC/CMC", "severity": "High", "message": "No AMC/CMC quoted.",
                         "citation": cite(has_amc)})
        has_foc = lambda m: bool(m.get("foc_details"))
        if sum(map(has_foc, rows)) / len(rows) >= 0.5 and not offer.get("foc_present"):
            gaps.append({"component": "Free-of-cost items", "severity": "Medium",
                         "message": "No free-of-cost items offered.", "citation": cite(has_foc)})
    if offer.get("has_training") is False:
        gaps.append({"component": "Training", "severity": "Medium", "message": "No training included.",
                     "citation": cite(lambda m: "train" in str(m.get("special_instructions", "")).lower())})
    if offer.get("has_installation") is False:
        gaps.append({"component": "Installation", "severity": "Medium",
                     "message": "Installation & commissioning not included.",
                     "citation": cite(lambda m: "install" in str(m.get("special_instructions", "")).lower())})
    terms = str(offer.get("payment_terms", "")).lower()
    if "advance" in terms and ("100" in terms or "full" in terms):
        gaps.append({"component": "Payment terms", "severity": "Medium",
                     "message": "100% advance payment; ask for payment on delivery/installation."})
    return gaps


def verdict(variance: float | None, gaps: list[dict]) -> dict:
    high = any(g["severity"] == "High" for g in gaps)
    if variance is None:
        return {"verdict": "Negotiate" if high else "Insufficient data",
                "reason": "No price reference available" + ("; high-severity gaps found." if high else ".")}
    pct = f"{variance:+.1%} vs the best reference"
    if variance <= ACCEPT_TOLERANCE and not high:
        return {"verdict": "Accept", "reason": f"{pct}, within tolerance, no high-severity gaps."}
    if variance > REJECT_THRESHOLD and high:
        return {"verdict": "Reject", "reason": f"{pct} and high-severity gaps."}
    return {"verdict": "Negotiate",
            "reason": pct + ("; high-severity gaps to close first." if high else "; above the reference.")}


# ---------------------------------------------------------------------------- whole item
def assess_item(offers: list[dict], matches: list[dict], market: list[dict],
                indexes: list[PriceIndex], life_years: float | None = None,
                today: date | None = None, inflation_pct: float = INFLATION_PCT) -> dict:
    """Benchmark every vendor's offer for ONE requirement and rank the vendors."""
    today = today or date.today()
    life = life_years or DEFAULT_WORKING_LIFE
    amc_pct = historical_amc_pct(matches)
    results = []
    for i, offer in enumerate(offers):
        others = offers[:i] + offers[i + 1:]
        refs = price_references(offer, others, market, matches, indexes, today, inflation_pct)
        tco = total_cost(offer, life, amc_pct)
        gaps = gap_check(offer, matches)
        variance, basis = None, None
        if others:   # compare on total cost against the best competing quote
            other_tco = [total_cost(o, life, amc_pct)["total"] for o in others if to_float(o.get("unit_rate"))]
            if other_tco and min(other_tco) > 0:
                variance, basis = tco["total"] / min(other_tco) - 1, "total cost vs best competing quote"
        elif refs and refs[0]["price"]:
            variance = (to_float(offer.get("unit_rate")) or 0) / refs[0]["price"] - 1
            basis = f"unit price vs {refs[0]['source']}"
        rate = to_float(offer.get("unit_rate")) or 0
        hist = next((r for r in refs if r["tier"] in (3, 4) and r["price"]), None)
        hist_var = round(rate / hist["price"] - 1, 4) if hist and rate else None
        scored, scored_basis = variance, basis
        if hist_var is not None and (scored is None or hist_var > scored):
            scored, scored_basis = hist_var, f"unit price vs {hist['source']} ({hist['date']})"
        flags = []
        dd = to_float(offer.get("delivery_lead_days"))
        if MAX_DELIVERY_DAYS and dd and dd > MAX_DELIVERY_DAYS:
            flags.append(f"delivery {dd:g} days exceeds the {MAX_DELIVERY_DAYS}-day limit")
        results.append({"vendor_name": offer.get("vendor_name"), "unit_rate": to_float(offer.get("unit_rate")),
                        "price_references": refs, "total_cost": tco, "gaps": gaps,
                        "variance": None if variance is None else round(variance, 4),
                        "variance_basis": basis,
                        "variance_vs_inflation_adjusted_history": hist_var,
                        "scored_variance": None if scored is None else round(scored, 4),
                        "scored_basis": scored_basis, "limit_flags": flags, **verdict(scored, gaps)})
    ranked = sorted(results, key=lambda r: (bool(r["limit_flags"]), r["total_cost"]["total"] or float("inf")))
    quoted = {str(o.get("vendor_name", "")).strip().lower() for o in offers}
    past = defaultdict(list)
    for m in _benchmark_rows(matches):
        v = str(m.get("vendor_name") or "").strip()
        if v and v.lower() not in quoted:
            past[v].append(m)
    invite = []
    for v, rows in past.items():
        last = max(rows, key=lambda m: parse_date(m.get("po_date")) or date.min)
        invite.append({"vendor_name": v, "past_orders": len(rows), "last_price": to_float(last.get("unit_rate")),
                       "last_date": last.get("po_date"), "last_line_id": last.get("line_id"),
                       "warranty_months": to_float(last.get("warranty_months")),
                       "had_amc": bool(to_float(last.get("amc_value")) or to_float(last.get("camc_value"))),
                       "had_foc": bool(last.get("foc_details"))})
    invite.sort(key=lambda r: -r["past_orders"])
    return {"offers": results,
            "recommended_vendor": ranked[0]["vendor_name"] if len(ranked) > 1 else None,
            "ranking": [r["vendor_name"] for r in ranked],
            "past_suppliers_to_invite": invite, "working_life_years": life,
            "historical_amc_pct": round(amc_pct, 4) if amc_pct else None,
            "inflation_pct_assumed": inflation_pct}
