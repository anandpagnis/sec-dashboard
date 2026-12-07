"""Build the synthetic filing fixtures used by tests and offline runs.

Two fictional companies with made-up numbers. Nothing here describes a real company.
Run from backend/:  python -m tests.fixtures.make_fixtures
"""

import json
from pathlib import Path

OUT = Path(__file__).parent / "data"
YEARS = (2023, 2024, 2025)
FACT_YEARS = (2021, 2022, 2023, 2024, 2025)

FILLER = (
    " Any of these factors could reduce net sales, increase costs, and have a material adverse effect on the "
    "Company's business, results of operations, financial condition and stock price. The Company may not be able "
    "to anticipate or respond to these developments in a timely way."
)

COMPANIES = {
    "ACME": {
        "name": "Acme Devices Inc.",
        "cik": "9990001",
        "revenue_tag": "Revenues",
        "period": lambda y: (f"{y}-01-01", f"{y}-12-31"),
        "accession": lambda y: f"0009990001-{(y + 1) % 100:02d}-000010",
        "filed": lambda y: f"{y + 1}-02-14",
        "year_label": "Years ended December 31",
        "balance_label": "December 31",
        "revenue": {2021: 8200, 2022: 9100, 2023: 10000, 2024: 11500, 2025: 12400},
        "cogs": {2021: 5084, 2022: 5551, 2023: 6000, 2024: 6670, 2025: 6944},
        "rd": {2021: 1000, 2022: 1150, 2023: 1300, 2024: 1450, 2025: 1600},
        "sga": {2021: 1400, 2022: 1550, 2023: 1700, 2024: 1800, 2025: 1900},
        "net_income": {2021: 560, 2022: 660, 2023: 790, 2024: 1230, 2025: 1520},
        "liabilities": {2021: 5600, 2022: 5800, 2023: 6000, 2024: 6300, 2025: 6500},
        "equity": {2021: 3200, 2022: 3600, 2023: 4000, 2024: 4500, 2025: 5200},
        "risks": {
            "suppliers": (
                "The Company's operations depend on a limited number of suppliers located outside the United States.",
                "Many components used in the Company's devices are available only from single or limited sources, "
                "and several of those suppliers operate factories in a small number of countries.",
            ),
            "economy": (
                "Global economic conditions could materially adversely affect the Company's business, results of operations and financial condition.",
                "Demand for consumer devices falls when households face inflation, higher interest rates or rising "
                "unemployment, and the Company's customers may delay purchases.",
            ),
            "economy_2025": (
                "Global economic conditions could materially and adversely affect the Company's business, results of operations and financial condition.",
                "Demand for consumer devices falls when households face inflation, higher interest rates or rising "
                "unemployment, and the Company's customers may delay purchases.",
            ),
            "competition": (
                "The Company faces intense competition in the markets for its devices and related services.",
                "Competitors with larger budgets introduce new devices quickly, cut prices aggressively and bundle "
                "services in ways that can erode the Company's market share.",
            ),
            "erp": (
                "The Company's transition to a new enterprise resource planning system could disrupt its operations.",
                "The Company is replacing its order management, inventory and finance systems, and problems during "
                "the cutover could delay shipments or financial reporting.",
            ),
            "tariffs": (
                "New tariffs and trade restrictions could increase the Company's costs and reduce demand for its products.",
                "Governments have announced tariffs on imported electronic components and finished devices, and further "
                "restrictions could raise the Company's costs or force changes to its supply chain.",
            ),
            "ai": (
                "Laws and regulations governing artificial intelligence could increase the Company's compliance costs and limit the features it can offer.",
                "Several jurisdictions have adopted or proposed rules for products that use machine learning, including "
                "transparency, testing and data requirements that could delay new features.",
            ),
        },
        "risk_order": {
            2023: ["suppliers", "economy", "competition", "erp"],
            2024: ["suppliers", "economy", "competition", "erp", "tariffs"],
            2025: ["suppliers", "economy_2025", "competition", "tariffs", "ai"],
        },
        "business": (
            "Acme Devices Inc. designs and sells connected home devices, including smart thermostats, cameras and "
            "door locks, together with a subscription monitoring service. The Company sells through retailers, "
            "online marketplaces and its own website, primarily in North America and Europe."
        ),
    },
    "GLBX": {
        "name": "Globex Industrial Corp.",
        "industry": "Construction, Mining and Materials Handling Machinery",
        "cik": "9990002",
        "revenue_tag": "RevenueFromContractWithCustomerExcludingAssessedTax",
        "period": lambda y: (f"{y - 1}-07-01", f"{y}-06-30"),
        "accession": lambda y: f"0009990002-{y % 100:02d}-000020",
        "filed": lambda y: f"{y}-08-20",
        "year_label": "Years ended June 30",
        "balance_label": "June 30",
        "revenue": {2021: 18000, 2022: 19000, 2023: 20000, 2024: 21000, 2025: 22050},
        "cogs": {2021: 11880, 2022: 12445, 2023: 13000, 2024: 13860, 2025: 14773},
        "rd": {2021: 1000, 2022: 1050, 2023: 1100, 2024: 1150, 2025: 1200},
        "sga": {2021: 2500, 2022: 2600, 2023: 2700, 2024: 2800, 2025: 2900},
        "net_income": {2021: 1700, 2022: 2000, 2023: 2300, 2024: 2350, 2025: 2400},
        "liabilities": {2021: 15500, 2022: 15200, 2023: 15000, 2024: 14400, 2025: 13500},
        "equity": {2021: 7000, 2022: 7200, 2023: 7500, 2024: 8000, 2025: 9000},
        "risks": {
            "steel": (
                "Volatility in the price of steel and other raw materials could reduce the Company's margins.",
                "Steel, copper and aluminum make up a large share of the cost of the Company's industrial equipment, "
                "and the Company cannot always pass price increases on to customers.",
            ),
            "cyclical": (
                "Demand for the Company's equipment depends on capital spending in cyclical industries.",
                "Customers in construction, mining and energy reduce orders for new equipment when commodity prices "
                "or project financing conditions weaken.",
            ),
            "pension": (
                "The Company's pension obligations could require larger cash contributions than expected.",
                "Lower discount rates or weak investment returns would increase the funding needed for the Company's "
                "defined benefit plans.",
            ),
            "cyber": (
                "Cybersecurity incidents could disrupt the Company's manufacturing operations and expose it to liability.",
                "The Company's factories rely on connected control systems, and an attack could halt production, "
                "damage equipment or expose customer data.",
            ),
        },
        "risk_order": {
            2023: ["steel", "cyclical", "pension"],
            2024: ["steel", "cyclical", "pension"],
            2025: ["steel", "cyclical", "pension", "cyber"],
        },
        "business": (
            "Globex Industrial Corp. manufactures heavy equipment and replacement parts for construction, mining and "
            "energy customers, and provides maintenance services under multi-year contracts."
        ),
    },
}


def money(v: int, dollar: bool = False) -> str:
    return f"${v:,}" if dollar else f"{v:,}"


def gross(c: dict, y: int) -> int:
    return c["revenue"][y] - c["cogs"][y]


def op_income(c: dict, y: int) -> int:
    return gross(c, y) - c["rd"][y] - c["sga"][y]


def risk_section(c: dict, year: int) -> str:
    intro = (
        "The Company's business, reputation, results of operations, financial condition and stock price can be "
        "affected by a number of factors, whether currently known or unknown, including those described below. "
        "When any one or more of these risks materialize from time to time, the Company's business could be "
        "materially adversely affected." + FILLER
    )
    blocks = [intro, "Macroeconomic and Industry Risks"]
    for key in c["risk_order"][year]:
        heading, body = c["risks"][key]
        blocks.append(f"{heading}\n{body}{FILLER}")
    return "\n\n".join(blocks)


def mda_section(c: dict, year: int) -> str:
    rev, prev = c["revenue"][year], c["revenue"][year - 1]
    gm, gm_prev = gross(c, year) / rev * 100, gross(c, year - 1) / prev * 100
    change = (rev - prev) / prev * 100
    direction = "increased" if rev >= prev else "decreased"
    return "\n\n".join([
        "Overview\nThe following discussion should be read together with the consolidated financial statements and "
        "accompanying notes included elsewhere in this Form 10-K. Amounts are in millions unless stated otherwise." + FILLER,
        f"Net Sales\nNet sales {direction} {abs(change):.0f}% to {money(rev, True)} million in {year} compared to "
        f"{money(prev, True)} million in {year - 1}, driven by higher unit volumes and growth in subscription services.",
        f"Gross Margin\nGross margin percentage was {gm:.1f}% in {year}, compared to {gm_prev:.1f}% in {year - 1}. "
        "The change reflected product mix, component costs and manufacturing efficiencies.",
        "Liquidity and Capital Resources\nThe Company believes its cash, cash equivalents and cash generated from "
        "operations will be sufficient to meet its requirements for at least the next twelve months." + FILLER,
    ])


def tables(c: dict, year: int) -> list[dict]:
    ys = [year, year - 1, year - 2]
    income_rows = [
        [c["year_label"], *[str(y) for y in ys]],
        ["Net sales", *[money(c["revenue"][y], True) for y in ys]],
        ["Cost of sales", *[money(c["cogs"][y]) for y in ys]],
        ["Gross margin", *[money(gross(c, y)) for y in ys]],
        ["Research and development", *[money(c["rd"][y]) for y in ys]],
        ["Selling, general and administrative", *[money(c["sga"][y]) for y in ys]],
        ["Operating income", *[money(op_income(c, y)) for y in ys]],
        ["Net income", *[money(c["net_income"][y], True) for y in ys]],
    ]
    bs = [year, year - 1]
    balance_rows = [
        [c["balance_label"], *[str(y) for y in bs]],
        ["Total assets", *[money(c["liabilities"][y] + c["equity"][y], True) for y in bs]],
        ["Total liabilities", *[money(c["liabilities"][y]) for y in bs]],
        ["Total shareholders' equity", *[money(c["equity"][y]) for y in bs]],
        ["Total liabilities and shareholders' equity", *[money(c["liabilities"][y] + c["equity"][y], True) for y in bs]],
    ]
    out = []
    for ix, (title, raw, rows, keywords) in enumerate([
        ("Income Statement", "Consolidated Statements of Operations (in millions)", income_rows, ["income", "net sales", "operations"]),
        ("Balance Sheet", "Consolidated Balance Sheets (in millions)", balance_rows, ["assets", "equity", "liabilities"]),
    ], start=1):
        out.append({
            "title": title, "raw_title": raw, "section": "Financial Statements", "rows": rows,
            "normalized_text": "\n".join(" | ".join(r) for r in rows), "keywords": keywords,
            "citation_id": f"financial_tables:T{ix}",
        })
    return out


def filing(ticker: str, c: dict, year: int) -> dict:
    start, end = c["period"](year)
    return {
        "ticker": ticker, "cik": c["cik"], "company_name": c["name"],
        "accession_number": c["accession"](year), "filing_date": c["filed"](year), "report_date": end,
        "business": c["business"] + FILLER,
        "risk_factors": risk_section(c, year),
        "mda": mda_section(c, year),
        "financials": "The consolidated financial statements are presented in millions of U.S. dollars." + FILLER,
        "quantitative": "The Company is exposed to interest rate and foreign currency risk." + FILLER,
        "financial_highlights": {},
        "financial_tables": tables(c, year),
    }


def company_facts(c: dict) -> dict:
    duration = {
        c["revenue_tag"]: c["revenue"],
        "CostOfRevenue": c["cogs"],
        "GrossProfit": {y: gross(c, y) for y in FACT_YEARS},
        "OperatingIncomeLoss": {y: op_income(c, y) for y in FACT_YEARS},
        "NetIncomeLoss": c["net_income"],
    }
    instant = {
        "Liabilities": c["liabilities"],
        "StockholdersEquity": c["equity"],
        "Assets": {y: c["liabilities"][y] + c["equity"][y] for y in FACT_YEARS},
    }
    facts: dict = {}
    for tag, series in {**duration, **instant}.items():
        entries = []
        for filing_year in YEARS:
            reported = [filing_year, filing_year - 1, filing_year - 2] if tag in duration else [filing_year, filing_year - 1]
            for y in reported:
                start, end = c["period"](y)
                entry = {"end": end, "val": series[y] * 1_000_000, "accn": c["accession"](filing_year),
                         "fy": filing_year, "fp": "FY", "form": "10-K", "filed": c["filed"](filing_year)}
                if tag in duration:
                    entry["start"] = start
                entries.append(entry)
        if tag in duration:
            # A first-quarter value from a 10-Q, which annual lookups must ignore.
            start, _ = c["period"](2025)
            quarter_end = f"{start[:4]}-{int(start[5:7]) + 2:02d}-30"
            entries.append({"start": start, "end": quarter_end, "val": series[2025] * 250_000,
                            "accn": "0009999999-25-000001", "fy": 2025, "fp": "Q1", "form": "10-Q", "filed": "2025-11-01"})
        facts[tag] = {"label": tag, "units": {"USD": entries}}
    return {"cik": int(c["cik"]), "entityName": c["name"], "facts": {"us-gaap": facts}}


def submissions(ticker: str, c: dict) -> dict:
    """A small SEC submissions payload: company profile plus recent 10-K, 8-K and Form 4 filings."""
    rows = []
    for y in YEARS:
        rows.append({"form": "10-K", "filingDate": c["filed"](y), "accessionNumber": c["accession"](y),
                     "reportDate": c["period"](y)[1], "primaryDocument": f"{ticker.lower()}-{y}10k.htm", "items": ""})
    cik = c["cik"].zfill(10)
    events = [("2026-02-14", "2.02,9.01"), ("2026-01-20", "5.02"), ("2025-11-03", "1.01,2.03"), ("2025-10-30", "2.02,9.01")]
    for n, (day, items) in enumerate(events, start=1):
        rows.append({"form": "8-K", "filingDate": day, "accessionNumber": f"{cik}-{day[2:4]}-0001{n:02d}",
                     "reportDate": day, "primaryDocument": f"ex{n}.htm", "items": items})
    for n, day in enumerate(["2026-03-02", "2026-02-25", "2025-12-15", "2025-08-01"], start=1):
        rows.append({"form": "4", "filingDate": day, "accessionNumber": f"{cik}-{day[2:4]}-0002{n:02d}",
                     "reportDate": day, "primaryDocument": f"xslF345X05/form4-{n}.xml", "items": ""})
    rows.sort(key=lambda r: r["filingDate"], reverse=True)
    recent = {key: [r[key] for r in rows] for key in rows[0]}
    return {"cik": cik, "name": c["name"], "tickers": [ticker], "exchanges": ["Nasdaq"],
            "sicDescription": c.get("industry", "Electronic Computers"), "fiscalYearEnd": c["period"](2025)[1][5:].replace("-", ""),
            "filings": {"recent": recent}}


def main() -> None:
    for ticker, c in COMPANIES.items():
        folder = OUT / ticker
        folder.mkdir(parents=True, exist_ok=True)
        for year in YEARS:
            (folder / f"{year}.json").write_text(json.dumps(filing(ticker, c, year), indent=1))
        (folder / "companyfacts.json").write_text(json.dumps(company_facts(c), indent=1))
        (folder / "submissions.json").write_text(json.dumps(submissions(ticker, c), indent=1))
    print(f"Wrote fixtures to {OUT}")


if __name__ == "__main__":
    main()
