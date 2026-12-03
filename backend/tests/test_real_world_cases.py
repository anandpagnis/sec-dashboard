"""Cases copied from real 10-K filings (Apple, Microsoft, NVIDIA) that the first version got wrong."""

from models import FinancialTable
from parser import FilingParser

from agent.toolkit import _risk_blocks, match_risks, statement_score

BODY = " ".join(["This paragraph explains the risk in detail with enough words to be a real paragraph."] * 5)
BOILERPLATE = " Any of these events could materially adversely affect the Company's business, results of operations and financial condition."


def test_headings_skip_bullets_and_continuation_sentences():
    text = "\n".join([
        "the availability of third-party content on our platforms, such as GeForce NOW.", BODY,          # bullet (NVIDIA)
        "Such events can make it difficult or impossible for the Company to deliver products.", BODY,   # continuation (Apple)
        "In July 2023, the government informed us of an additional licensing requirement.", BODY,       # continuation (NVIDIA)
        "Adverse economic conditions may harm our business.", BODY,                                       # real heading
    ])
    assert [h for h, _, _ in _risk_blocks(text)] == ["Adverse economic conditions may harm our business."]


def blocks(*pairs):
    return [(heading, i * 2 + 1, body) for i, (heading, body) in enumerate(pairs)]


def test_identical_short_heading_is_unchanged():
    old = blocks(("Adverse economic conditions may harm our business.", "Recessions reduce demand for chips." + BOILERPLATE))
    new = blocks(("Adverse economic conditions may harm our business.", "Downturns cut spending on chips." + BOILERPLATE))
    assert [(i, j) for i, j, *_ in match_risks(old, new)] == [(0, 0)]


def test_shortened_heading_is_reworded_not_added():
    old = blocks(("The Company's operations and performance depend significantly on global and regional economic conditions "
                  "and adverse economic conditions can materially adversely affect the Company's business.", "Inflation and rates." + BOILERPLATE))
    new = blocks(("The Company's operations and performance depend significantly on global and regional economic conditions.",
                  "Inflation and interest rates." + BOILERPLATE))
    ((_, _, seq, _),) = match_risks(old, new)
    assert seq < 0.9  # reported as reworded


def test_rewritten_heading_matches_on_its_paragraph_but_boilerplate_does_not():
    infra = "Our datacenters need land, power, networking and servers; shortages of capacity could cause outages for customers."
    old = blocks(
        ("We may have excessive outages and data losses if we fail to maintain adequate infrastructure.", infra + BOILERPLATE),
        ("Our goodwill or intangible assets may become impaired and require a charge.", "Impairment testing of acquired goodwill." + BOILERPLATE),
    )
    new = blocks(
        ("We may be unable to develop and expand the datacenter capacity our services need.", infra + " Demand is rising." + BOILERPLATE),
        ("Laws governing artificial intelligence could raise compliance costs.", "New rules for machine learning products." + BOILERPLATE),
    )
    assert [(i, j) for i, j, *_ in match_risks(old, new)] == [(0, 0)]  # goodwill removed, AI added


def table(raw_title, title, labels):
    return FinancialTable(title=title, raw_title=raw_title, section="Financial Statements",
                          rows=[[label, "1", "2"] for label in labels], normalized_text="")


def test_statement_found_by_row_labels_not_title():
    segment = table("SEGMENT RESULTS OF OPERATIONS", "Income Statement",
                    ["Productivity and Business Processes", "Revenue", "Cost of revenue", "Operating income", "Net income"])
    real = table("INC OME STATEMENTS", "INC OME STATEMENTS",
                 ["Revenue", "Cost of revenue", "Gross margin", "Operating income", "Net income", "Earnings per share", "Diluted per share"])
    comprehensive = table("COMPREHENSIVE INCOME STATEMENTS", "Comprehensive Income", ["Net income", "Other comprehensive income"])
    assert statement_score(real, "income") > statement_score(segment, "income") > 0
    assert statement_score(comprehensive, "income") == 0
    msft_cash = table("CASH FLOWS S TATEMENTS", "Cash Flow Statement",
                      ["Operations", "Net income", "Net cash from operations", "Financing", "Net cash used in financing", "Investing"])
    assert statement_score(msft_cash, "cash_flow") > 0


def test_parser_ignores_cross_references_to_section_titles():
    html = (
        "<p>Forward-looking statements are discussed in Part II, Item 7, “Management’s Discussion and Analysis of "
        "Financial Condition and Results of Operations.” Risks are described elsewhere.</p>"
        + "<p>" + "Business text. " * 60 + "</p>"
        + "<p>Item 7.</p><p>Management’s Discussion and Analysis of Financial Condition and Results of Operations</p>"
        + "<p>" + "Net sales grew because of strong demand for products and services. " * 20 + "</p>"
        + "<p>Item 7A.</p><p>Quantitative and Qualitative Disclosures About Market Risk</p><p>" + "Rates. " * 60 + "</p>"
    )
    mda = FilingParser.parse_10k(html)["mda"]
    assert mda.startswith("Management’s Discussion and Analysis") and "Net sales grew" in mda
    assert "Forward-looking" not in mda
