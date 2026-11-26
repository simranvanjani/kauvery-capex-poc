# Databricks notebook source
# MAGIC %md
# MAGIC # CAPEX Copilot — Synthetic data generator (demo / POC workspaces only)
# MAGIC
# MAGIC Creates realistic **synthetic** data so the CAPEX app can be installed and demoed without customer data.
# MAGIC Run this **before** `install/install_capex.py`, with the same `CATALOG` / `SCHEMA` / `VOLUME`.
# MAGIC
# MAGIC | Output | What it is |
# MAGIC |---|---|
# MAGIC | `<catalog>.<schema>.extracted_pdf_datas` | Historical PO lines 2016 → last quarter: equipment from the 10 reference manufacturers, bought repeatedly across units and quarters, with **price inflation built in** (≈5–7 %/yr, a 2020–21 spike, vendor premiums, noise) so the observed price index has something real to measure |
# MAGIC | `<catalog>.<ai_schema>.item_working_life` | Working life per item type (for total cost of ownership) |
# MAGIC | `/Volumes/<catalog>/<schema>/<volume>/sample_quotes/*.pdf` | Sample vendor quotations to upload in the app: two competing quotes for an item Kauvery **has** bought (to see inflation-adjusted history) and one for an item it **never** bought (to see the manufacturer comparison) |
# MAGIC
# MAGIC Everything is synthetic: vendor (distributor) names, PO numbers, prices and terms are generated. Product
# MAGIC model names are real catalogue names used only to make matching realistic; **prices are not real**.
# MAGIC The generator refuses to overwrite a history table it did not create.

# COMMAND ----------

# MAGIC %pip install --quiet fpdf2
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

CATALOG    = "kauvey_poc"   # same values as install_capex §1
SCHEMA     = "gold"
AI_SCHEMA  = "capex_ai"
VOLUME     = "landing"
N_POS      = 1400           # purchase orders to generate (each has 1–3 lines)
SEED       = 42
OVERWRITE  = False          # True -> replace a previously GENERATED history table (never a real one)

dbutils.widgets.text("catalog", CATALOG); dbutils.widgets.text("schema", SCHEMA)
dbutils.widgets.text("ai_schema", AI_SCHEMA); dbutils.widgets.text("volume", VOLUME)
dbutils.widgets.text("n_pos", str(N_POS)); dbutils.widgets.dropdown("overwrite", str(OVERWRITE), ["True", "False"])
CATALOG, SCHEMA = dbutils.widgets.get("catalog").strip(), dbutils.widgets.get("schema").strip()
AI_SCHEMA, VOLUME = dbutils.widgets.get("ai_schema").strip(), dbutils.widgets.get("volume").strip()
N_POS, OVERWRITE = int(dbutils.widgets.get("n_pos")), dbutils.widgets.get("overwrite") == "True"
HIST = f"{CATALOG}.{SCHEMA}.extracted_pdf_datas"
print("history ->", HIST)

# COMMAND ----------

# MAGIC %md ## 1 · Item master (product, maker, base price in INR at 2016 prices, AMC % / yr, warranty)

# COMMAND ----------

ITEMS = [
    # item_type,              description,                                         make,                    model,                 base_2016, amc, warr
    ("patient monitor",       "Multipara patient monitor 12 inch, 5-parameter",   "Philips Healthcare",    "IntelliVue MX450",     310000, .08, 24),
    ("patient monitor",       "Bedside patient monitor 15 inch, 6-parameter",     "Mindray",               "BeneVision N15",       265000, .07, 24),
    ("patient monitor",       "Transport patient monitor 7 inch",                 "GE HealthCare",         "CARESCAPE B105",       145000, .08, 12),
    ("ventilator",            "ICU ventilator, invasive + NIV, 15 inch display",  "Dräger",                "Savina 300",          1450000, .09, 24),
    ("ventilator",            "ICU ventilator with HFNC",                         "Mindray",               "SV600",               1050000, .08, 24),
    ("ventilator",            "High-end ICU ventilator, neonatal to adult",       "Medtronic",             "Puritan Bennett 980", 1850000, .09, 24),
    ("anaesthesia workstation","Anaesthesia workstation with 3 vaporiser mounts",  "Dräger",                "Fabius plus XL",      1750000, .08, 24),
    ("anaesthesia workstation","Anaesthesia workstation, 15 inch touchscreen",     "GE HealthCare",         "Carestation 650",     2100000, .08, 24),
    ("ultrasound system",     "Cart-based colour doppler ultrasound, 4 probes",   "GE HealthCare",         "LOGIQ P9",            2600000, .07, 36),
    ("ultrasound system",     "Cardiac ultrasound system with TEE support",       "Philips Healthcare",    "Affiniti 50",         3900000, .07, 36),
    ("ultrasound system",     "General imaging ultrasound, 3 probes",             "Canon Medical Systems", "Aplio a450",          2900000, .07, 36),
    ("ultrasound system",     "Portable ultrasound, 2 probes",                    "Mindray",               "M9",                  1350000, .07, 24),
    ("ct scanner",            "128-slice CT scanner",                             "Siemens Healthineers",  "SOMATOM go.Top",     52000000, .06, 24),
    ("ct scanner",            "80-row CT scanner",                                "Canon Medical Systems", "Aquilion Prime SP",  41000000, .06, 24),
    ("mri scanner",           "1.5T MRI scanner, 18 channel",                     "Siemens Healthineers",  "MAGNETOM Sempra",    72000000, .06, 24),
    ("digital radiography",   "Ceiling-mounted digital radiography system",       "Philips Healthcare",    "DigitalDiagnost C90", 9500000, .06, 24),
    ("c-arm",                 "Mobile C-arm with flat detector",                  "Siemens Healthineers",  "Cios Select",         6800000, .06, 24),
    ("defibrillator",         "Biphasic defibrillator with AED + pacing",         "Philips Healthcare",    "HeartStart XL+",       390000, .06, 24),
    ("defibrillator",         "Biphasic defibrillator monitor",                   "Mindray",               "BeneHeart D6",         285000, .06, 24),
    ("electrosurgical unit",  "Electrosurgical generator with vessel sealing",    "Medtronic",             "Valleylab FT10",      1650000, .07, 12),
    ("video endoscopy system","Video gastroscope processor + light source, HD",   "Olympus Medical",       "EVIS EXERA III CV-190",4200000, .09, 12),
    ("video gastroscope",     "HD video gastroscope",                             "Olympus Medical",       "GIF-HQ190",           1900000, .10, 12),
    ("surgical camera system","HD laparoscopy camera system",                     "Stryker",               "1588 AIM",            3600000, .08, 12),
    ("surgical display",      "Surgical monitor 31 inch 4K",                      "Sony (Medical Division)","LMD-X310MT",          950000, .05, 36),
    ("medical printer",       "Medical-grade digital colour printer",             "Sony (Medical Division)","UP-D25MD",             95000, .05, 12),
    ("stretcher",             "Emergency stretcher with 5th wheel",               "Stryker",               "Prime Series",         520000, .04, 24),
    ("infusion pump",         "Volumetric infusion pump",                         "Mindray",               "BeneFusion VP5",        78000, .06, 24),
    ("syringe pump",          "Syringe pump, single channel",                     "Mindray",               "BeneFusion SP5",        62000, .06, 24),
    ("infant warmer",         "Infant radiant warmer",                            "GE HealthCare",         "Lullaby Warmer",       420000, .06, 24),
    ("ecg machine",           "12-channel ECG machine with interpretation",       "GE HealthCare",         "MAC 2000",             240000, .05, 24),
]
WORKING_LIFE = {"patient monitor": 7, "ventilator": 8, "anaesthesia workstation": 10, "ultrasound system": 8,
                "ct scanner": 10, "mri scanner": 12, "digital radiography": 10, "c-arm": 10, "defibrillator": 8,
                "electrosurgical unit": 8, "video endoscopy system": 7, "video gastroscope": 5,
                "surgical camera system": 7, "surgical display": 7, "medical printer": 5, "stretcher": 10,
                "infusion pump": 7, "syringe pump": 7, "infant warmer": 10, "ecg machine": 8}
UNITS = ["Kauvery Trichy - Cantonment", "Kauvery Chennai - Alwarpet", "Kauvery Chennai - Vadapalani",
         "Kauvery Hosur", "Kauvery Salem", "Kauvery Tirunelveli", "Kauvery Bengaluru - Electronic City"]
VENDORS = ["Medisource Distributors Pvt Ltd", "Southern Biomedical Systems", "Coromandel Medequip",
           "Precision Healthcare Solutions", "Cauvery Surgicals & Systems", "TriStar Medical Agencies",
           "Deccan Lifecare Technologies", "Apex Biomed India"]
FOC = ["1 extra probe", "Trolley and UPS", "2 years extra CMC", "Accessory kit", "Spare battery",
       "Application training for 6 staff", "Printer", None, None, None]

# COMMAND ----------

# MAGIC %md ## 2 · Historical POs with built-in price inflation

# COMMAND ----------

import random
from datetime import date, timedelta

rng = random.Random(SEED)
TODAY = date.today()
START = date(2016, 1, 1)
LAST = date(TODAY.year, ((TODAY.month - 1) // 3) * 3 + 1, 1) - timedelta(days=1)   # end of last quarter

def annual_rate(y):            # medical-equipment price movement by year (synthetic)
    return {2020: .11, 2021: .09, 2022: .03, 2023: .04}.get(y, .055)

def price_factor(d):           # cumulative inflation since START, month by month
    f, cur = 1.0, START
    while cur < d:
        f *= (1 + annual_rate(cur.year)) ** (1 / 12)
        cur = date(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)
    return f

vendor_premium = {v: rng.uniform(-0.04, 0.08) for v in VENDORS}
item_vendors = {i: rng.sample(VENDORS, 3) for i in range(len(ITEMS))}
# expensive imaging is bought rarely, consumable-like equipment often
weights = [3 if base < 500000 else 2 if base < 3000000 else 1 for *_, base, _, _ in ITEMS]

rows = []
span = (LAST - START).days
for n in range(N_POS):
    d = START + timedelta(days=rng.randrange(span))
    unit, po = rng.choice(UNITS), f"KH/PO/{d.year}/{n + 1:05d}"
    lines = sorted(set(rng.choices(range(len(ITEMS)), weights=weights, k=rng.choice([1, 1, 2, 3]))))
    vendor = rng.choice(item_vendors[lines[0]])
    for li, i in enumerate(lines):
        itype, desc, make, model, base, amc, warr = ITEMS[i]
        rate = base * price_factor(d) * (1 + vendor_premium[vendor]) * rng.uniform(0.95, 1.05)
        rate = round(rate / 100) * 100
        qty = rng.choice([1, 1, 1, 2, 2, 4]) if base < 500000 else 1
        w_m = rng.choice([warr, warr, warr + 12, max(12, warr - 12)])
        has_amc = rng.random() < 0.65
        amc_v = round(rate * amc * rng.uniform(0.9, 1.1), -2) if has_amc else None
        foc = rng.choice(FOC)
        rows.append({
            "po_number": po, "po_line_no": li + 1, "po_date": d.isoformat(), "unit_name": unit,
            "vendor_name": vendor, "item_description": f"{desc} - {make} {model}", "item_type_hint": itype,
            "make_brand": make, "model_no": model, "qty": qty, "uom": "Nos", "unit_rate": float(rate),
            "gst_pct": 12.0 if base < 500000 else 18.0, "line_total": float(rate * qty),
            "warranty_months": float(w_m),
            "amc_value": amc_v if has_amc and rng.random() < 0.6 else None,
            "camc_value": amc_v if has_amc and amc_v and rng.random() >= 0.6 else None,
            "foc_details": foc, "foc_value": round(rate * rng.uniform(0.01, 0.04), -2) if foc else None,
            "delivery_lead_days": rng.choice([15, 21, 30, 45, 60, 90]),
            "payment_terms": rng.choice(["30 days from installation", "70% on delivery, 30% on installation",
                                         "45 days credit", "100% advance", "90% on delivery, 10% after 1 year"]),
            "special_instructions": rng.choice(["Installation & commissioning included",
                                                "Application training included", "Buyback of old unit",
                                                "Installation and training included", ""]),
            "source_file_name": f"synthetic/{po.replace('/', '_')}.pdf", "is_synthetic": True,
        })
print(f"{len(rows):,} lines on {N_POS:,} POs, {START} → {LAST}")

# COMMAND ----------

# MAGIC %md ## 3 · Write (refuses to overwrite a real history table)

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{AI_SCHEMA}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.{VOLUME}")

if spark.catalog.tableExists(HIST):
    props = {r.key: r.value for r in spark.sql(f"SHOW TBLPROPERTIES {HIST}").collect()}
    if props.get("capex.synthetic") != "true":
        raise RuntimeError(f"{HIST} exists and was NOT created by this generator — refusing to touch it.")
    if not OVERWRITE:
        raise RuntimeError(f"{HIST} already holds generated data. Set overwrite=True to regenerate it.")

df = spark.createDataFrame(rows)
(df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(HIST))
spark.sql(f"ALTER TABLE {HIST} SET TBLPROPERTIES ('capex.synthetic' = 'true')")
spark.sql(f"COMMENT ON TABLE {HIST} IS 'SYNTHETIC historical PO lines generated by notebooks/synthetic_data_generator.py'")

spark.sql(f"""CREATE TABLE IF NOT EXISTS {CATALOG}.{AI_SCHEMA}.item_working_life (
  item_type STRING, working_life_years DOUBLE) COMMENT 'Working life per item type for total cost of ownership'""")
for t, y in WORKING_LIFE.items():
    spark.sql(f"""MERGE INTO {CATALOG}.{AI_SCHEMA}.item_working_life x USING (SELECT :t AS item_type, :y AS y) s
                  ON x.item_type = s.item_type WHEN NOT MATCHED THEN INSERT (item_type, working_life_years)
                  VALUES (s.item_type, CAST(s.y AS DOUBLE))""", args={"t": t, "y": y})

display(spark.sql(f"""SELECT year(po_date) AS year, count(*) AS lines,
       round(avg(CASE WHEN model_no = 'IntelliVue MX450' THEN unit_rate END)) AS avg_mx450_price
FROM {HIST} GROUP BY 1 ORDER BY 1"""))

# COMMAND ----------

# MAGIC %md ## 4 · Sample quotations to upload in the app

# COMMAND ----------

from fpdf import FPDF

def _last_price(model):
    r = spark.sql(f"SELECT unit_rate, po_date FROM {HIST} WHERE model_no = :m ORDER BY po_date DESC LIMIT 1",
                  args={"m": model}).first()
    return (r.unit_rate, r.po_date) if r else (None, None)

def quote_pdf(path, vendor, ref, lines, terms):
    pdf = FPDF(); pdf.add_page(); pdf.set_auto_page_break(True, 15)
    pdf.set_font("Helvetica", "B", 15); pdf.cell(0, 9, vendor, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 5, "Authorised distributor - medical equipment | SYNTHETIC DEMO QUOTATION", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3); pdf.set_font("Helvetica", "B", 12); pdf.cell(0, 7, "QUOTATION", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for k, v in (("Quote ref", ref), ("Date", TODAY.strftime("%d/%m/%Y")), ("To", "Kauvery Hospital, Trichy"),
                 ("Validity", "60 days")):
        pdf.cell(0, 6, f"{k}: {v}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3); pdf.set_font("Helvetica", "B", 9)
    widths = (8, 92, 12, 34, 34)
    for h, wd in zip(("#", "Item / make / model / specs", "Qty", "Unit rate (Rs.)", "Amount (Rs.)"), widths):
        pdf.cell(wd, 7, h, border=1)
    pdf.ln(); pdf.set_font("Helvetica", "", 8)
    for i, (desc, qty, rate) in enumerate(lines, 1):
        y = pdf.get_y()
        pdf.cell(widths[0], 14, str(i), border=1)
        x = pdf.get_x(); pdf.multi_cell(widths[1], 7, desc, border=1, max_line_height=7)
        pdf.set_xy(x + widths[1], y)
        pdf.cell(widths[2], 14, str(qty), border=1)
        pdf.cell(widths[3], 14, f"{rate:,.0f}", border=1, align="R")
        pdf.cell(widths[4], 14, f"{rate * qty:,.0f}", border=1, align="R"); pdf.ln()
    pdf.ln(4); pdf.set_font("Helvetica", "B", 10); pdf.cell(0, 6, "Terms & conditions", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    for t in terms:
        pdf.multi_cell(0, 5, f"- {t}", new_x="LMARGIN", new_y="NEXT")
    pdf.output(path)

out = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/sample_quotes"
dbutils.fs.mkdirs(out)
last, last_date = _last_price("IntelliVue MX450")
months = (TODAY.year - date.fromisoformat(str(last_date)[:10]).year) * 12 + TODAY.month - date.fromisoformat(str(last_date)[:10]).month

# A · item Kauvery HAS bought: two quotes, one above inflation-adjusted history, one close to it
mx = "Multipara patient monitor 12 inch, 5-parameter (ECG, SpO2, NIBP, Temp, Resp) - Philips IntelliVue MX450"
quote_pdf(f"{out}/A1_medisource_mx450.pdf", "Medisource Distributors Pvt Ltd", "MDS/Q/2611/041",
          [(mx, 4, round(last * 1.28, -2))],
          ["Warranty: 12 months from installation", "AMC: not quoted", "Delivery: 30 days",
           "Payment: 100% advance", "Installation included; training not included"])
quote_pdf(f"{out}/A2_southern_mx450.pdf", "Southern Biomedical Systems", "SBS/2026/1187",
          [(mx, 4, round(last * (1.055 ** (months / 12)) * 1.02, -2))],
          ["Warranty: 24 months comprehensive", "AMC from year 3: 8% of unit price per year, 5% annual escalation",
           "FOC: 1 additional SpO2 sensor kit per monitor (value Rs. 6,500)", "Delivery: 21 days",
           "Payment: 70% on delivery, 30% on installation", "Installation and application training included"])

# B · item Kauvery has NEVER bought (no 4K surgical camera / capsule endoscopy in history)
quote_pdf(f"{out}/B1_apex_4k_camera.pdf", "Apex Biomed India", "ABI/QT/26-27/0093",
          [("4K UHD surgical endoscopy camera system with 32 inch 4K monitor, LED light source 300W, "
            "fluorescence (ICG) imaging, recording module", 1, 7850000)],
          ["Warranty: 12 months", "CMC: Rs. 6,40,000 per year from year 2", "Delivery: 60 days",
           "Payment: 90% on delivery, 10% after installation", "Installation and training included"])
display(dbutils.fs.ls(out))
print(f"Upload these in the app. MX450 last paid Rs. {last:,.0f} on {last_date} ({months} months ago).")
