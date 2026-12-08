from langchain_core.messages import ToolMessage

from agent.schemas import AgentAnswer, Citation, Claim, Evidence, Operand
from agent.verify import collect_evidence, feedback_message, verify_answer

from .conftest import ACME

MDA_TEXT = (
    "Gross Margin\nGross margin percentage was 44.0% in 2025,   compared to 42.0% in 2024. "
    "The change reflected the Company’s product mix."
)
PASSAGE = Evidence(accession=ACME[2025], locator="mda:L5-L6", kind="passage", text=MDA_TEXT, values=[44.0, 2025, 42.0, 2024])
REVENUE = Evidence(accession=ACME[2025], locator="xbrl:us-gaap:Revenues:FY2025", kind="xbrl", values=[12_400_000_000])
TABLE = Evidence(accession=ACME[2025], locator="financial_tables:T1", kind="table", text="Net sales | $12,400", values=[12_400])
EVIDENCE = [PASSAGE, REVENUE, TABLE]


def answer(*claims: Claim, summary: str = "Summary.", enough: bool = True) -> AgentAnswer:
    return AgentAnswer(summary=summary, claims=list(claims), enough_evidence=enough)


def cite(evidence: Evidence, quote=None, value=None) -> Citation:
    return Citation(accession=evidence.accession, section_or_tag=evidence.locator, quote=quote, value=value)


def test_valid_answer_passes():
    report = verify_answer(answer(
        Claim(text="Gross margin was 44.0% in 2025.", citations=[cite(PASSAGE, quote="Gross margin percentage was 44.0% in 2025")]),
        Claim(text="Net sales were $12.4 billion in 2025.", citations=[cite(REVENUE, value=12_400_000_000)]),
        summary="Net sales reached $12.4 billion with a 44.0% gross margin.",
    ), EVIDENCE)
    assert report.passed, report.failures
    assert report.citations_valid == report.citations_total == 2
    assert report.verified_claim_indexes == [0, 1]


def test_planted_fake_quote_fails():
    report = verify_answer(answer(
        Claim(text="Margins expanded.", citations=[cite(PASSAGE, quote="Gross margin percentage was 48.0% in 2025")]),
    ), EVIDENCE)
    assert not report.passed
    assert "quote not found verbatim" in report.failures[0].reasons[0]


def test_wrong_number_fails():
    report = verify_answer(answer(
        Claim(text="Net sales were $13.1 billion in 2025.", citations=[cite(REVENUE, value=12_400_000_000)]),
    ), EVIDENCE)
    assert not report.passed
    assert "$13.1 billion" in report.failures[0].reasons[0]


def test_number_must_come_from_the_claims_own_citations():
    # 44.0% exists in the passage, but this claim only cites the revenue value.
    report = verify_answer(answer(
        Claim(text="Gross margin was 44.0%.", citations=[cite(REVENUE, value=12_400_000_000)]),
    ), EVIDENCE)
    assert not report.passed


def test_citation_value_must_match_the_source():
    report = verify_answer(answer(Claim(text="Revenue grew.", citations=[cite(REVENUE, value=13_000_000_000)])), EVIDENCE)
    assert not report.passed and "is not a value" in report.failures[0].reasons[0]


def test_source_not_returned_by_any_tool_fails():
    fake = Citation(accession="0000000000-00-000000", section_or_tag="mda:L1-L2", quote="anything")
    report = verify_answer(answer(Claim(text="Something.", citations=[fake])), EVIDENCE)
    assert not report.passed and "no tool returned" in report.failures[0].reasons[0]


def test_claim_without_citation_fails():
    report = verify_answer(answer(Claim(text="Revenue grew strongly.")), EVIDENCE)
    assert not report.passed and report.failures[0].reasons == ["the claim has no citation"]


def test_text_citations_need_a_quote_or_a_value():
    report = verify_answer(answer(Claim(text="Margins expanded.", citations=[cite(PASSAGE)])), EVIDENCE)
    assert not report.passed and "neither a quote nor a value" in report.failures[0].reasons[0]


def test_figure_citations_are_checked_through_the_claims_numbers():
    ok = verify_answer(answer(Claim(text="Net sales were $12.4 billion.", citations=[cite(REVENUE)])), EVIDENCE)
    assert ok.passed, ok.failures
    wrong = verify_answer(answer(Claim(text="Net sales were $14.4 billion.", citations=[cite(REVENUE)])), EVIDENCE)
    assert not wrong.passed and "$14.4 billion" in wrong.failures[0].reasons[0]
    # A "quote" of a figure (as models sometimes give) is not text, so the numbers decide.
    quoted = verify_answer(answer(Claim(text="Net sales were $12.4 billion.",
                                        citations=[cite(REVENUE, quote='"revenue=1.24e+10"')])), EVIDENCE)
    assert quoted.passed, quoted.failures


def test_quotes_shortened_with_an_ellipsis_match_part_by_part():
    good = verify_answer(answer(Claim(text="Mix drove margins.", citations=[
        cite(PASSAGE, quote="“Gross margin percentage was 44.0% in 2025… reflected the Company's product mix”")])), EVIDENCE)
    assert good.passed, good.failures
    out_of_order = verify_answer(answer(Claim(text="Mix drove margins.", citations=[
        cite(PASSAGE, quote="reflected the Company's product mix ... Gross margin percentage was 44.0%")])), EVIDENCE)
    assert not out_of_order.passed
    too_short = verify_answer(answer(Claim(text="Mix drove margins.", citations=[cite(PASSAGE, quote="... the ...")])), EVIDENCE)
    assert not too_short.passed


def test_quote_matching_normalizes_whitespace_and_quote_marks():
    quote = "Gross margin percentage was 44.0% in 2025, compared to 42.0% in 2024. The change reflected the Company's product mix."
    report = verify_answer(answer(Claim(text="Mix drove the change.", citations=[cite(PASSAGE, quote=quote)])), EVIDENCE)
    assert report.passed, report.failures


def test_table_values_in_millions_match_billions_in_text():
    report = verify_answer(answer(
        Claim(text="Net sales were $12.4 billion, or $12,400 million.", citations=[cite(TABLE, value=12_400)]),
    ), EVIDENCE)
    assert report.passed, report.failures


def test_computed_values_and_their_inputs():
    num = Operand(value=12_400_000_000, accession=REVENUE.accession, locator=REVENUE.locator)
    good = Evidence(accession="computed", locator="computed:ratio:aaaa", kind="computed", values=[0.44], inputs=[num, num])
    invented = Operand(value=99, accession=ACME[2025], locator="xbrl:us-gaap:Made:FY2025")
    bad = Evidence(accession="computed", locator="computed:ratio:bbbb", kind="computed", values=[0.5], inputs=[num, invented])
    evidence = EVIDENCE + [good, bad]

    ok = verify_answer(answer(Claim(text="The ratio was 44.0%.", citations=[cite(good, value=0.44)])), evidence)
    assert ok.passed, ok.failures
    rejected = verify_answer(answer(Claim(text="The ratio was 50%.", citations=[cite(bad, value=0.5)])), evidence)
    assert not rejected.passed and "inputs no tool returned" in rejected.failures[0].reasons[0]


def test_summary_numbers_are_checked():
    report = verify_answer(answer(
        Claim(text="Net sales were $12.4 billion.", citations=[cite(REVENUE, value=12_400_000_000)]),
        summary="Net sales were $14.0 billion.",
    ), EVIDENCE)
    assert not report.passed and report.failures[0].claim_index == -1


def test_decline_without_claims_passes_but_empty_answer_fails():
    assert verify_answer(answer(summary="The filings do not say.", enough=False), EVIDENCE).passed
    assert not verify_answer(answer(summary="Revenue grew."), EVIDENCE).passed


def test_missing_answer_fails():
    assert not verify_answer(None, EVIDENCE).passed


def test_collect_evidence_reads_tool_artifacts():
    messages = [ToolMessage(content="{}", tool_call_id="1", artifact={"tool": "x", "evidence": [REVENUE.model_dump()]}),
                ToolMessage(content="Error: nope", tool_call_id="2")]
    assert collect_evidence(messages) == [REVENUE]


def test_feedback_names_the_bad_claims():
    report = verify_answer(answer(Claim(text="Net sales were $13.1 billion.", citations=[cite(REVENUE, value=12_400_000_000)])), EVIDENCE)
    text = feedback_message(report)
    assert "Claim 1" in text and "$13.1 billion" in text


def test_computed_locator_without_its_repeated_prefix_is_accepted():
    computed = Evidence(accession="computed", locator="computed:brief:abc12345", kind="computed", values=[0.44])
    claim = Claim(text="Gross margin was 44.0%.", citations=[Citation(accession="computed", section_or_tag="brief:abc12345")])
    assert verify_answer(answer(claim), [computed]).passed
