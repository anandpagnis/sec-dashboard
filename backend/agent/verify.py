"""Deterministic checks run on every answer before it is shown.

Rules (from the design):
1. Every claim cites at least one source, and every cited source is something a tool
   returned in this conversation (matched on accession number and locator).
2. Every quote appears verbatim in the text that source returned, after whitespace
   and quote-mark normalization (a quote shortened with "..." must match part by part, in order).
   Figures have no text, so citations of figures are checked through the numbers in the claim.
3. Every number in a claim matches a value in the sources that claim cites, either
   a value a tool returned or the output of compute_ratio or compare_periods.
   Numbers in the summary must match a value in some cited source.
4. Inputs to compute_ratio must themselves be values a tool returned.

No model is involved in any of these checks.
"""

import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from typing import Optional

from langchain_core.messages import AnyMessage, ToolMessage

from .numbers import number_matches, numbers_to_check, values_equal
from .schemas import AgentAnswer, Citation, ClaimFailure, Evidence, VerificationReport

_QUOTE_MAP = {
    ord("‘"): "'", ord("’"): "'", ord("‛"): "'",
    ord("“"): '"', ord("”"): '"', ord(" "): " ",
}


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").translate(_QUOTE_MAP)
    return re.sub(r"\s+", " ", text).strip()


def collect_evidence(messages: Iterable[AnyMessage]) -> list[Evidence]:
    """Evidence attached to tool results (the ``artifact`` of each ToolMessage)."""
    evidence = []
    for message in messages:
        if isinstance(message, ToolMessage) and isinstance(message.artifact, dict):
            for item in message.artifact.get("evidence", []):
                evidence.append(item if isinstance(item, Evidence) else Evidence.model_validate(item))
    return evidence


class EvidenceIndex:
    def __init__(self, evidence: list[Evidence]):
        self.by_key: dict[tuple[str, str], list[Evidence]] = defaultdict(list)
        for item in evidence:
            self.by_key[(item.accession.strip(), item.locator.strip())].append(item)

    def get(self, accession: str, locator: str) -> list[Evidence]:
        accession, locator = accession.strip(), locator.strip()
        found = self.by_key.get((accession, locator), [])
        if not found and accession == "computed" and not locator.startswith("computed:"):
            found = self.by_key.get((accession, f"computed:{locator}"), [])  # models often drop the repeated prefix
        return found

    def operand_supported(self, accession: str, locator: str, value: float) -> bool:
        return any(values_equal(value, item.values) for item in self.get(accession, locator))


_ELLIPSIS = re.compile(r"\.\.\.|…")
_WRAPPING_QUOTES = "\"'“”‘’"


def quote_matches(quote: str, text: str) -> bool:
    """True when the quote appears word for word in the text, after whitespace and quote-mark normalization.

    A quote shortened with an ellipsis ("first part ... last part") matches when every part appears in
    the text, in order. The parts must add up to at least 10 characters, so "..." alone proves nothing.
    """
    fragments = [normalize_text(f).strip(_WRAPPING_QUOTES + " ") for f in _ELLIPSIS.split(normalize_text(quote).strip(_WRAPPING_QUOTES))]
    fragments = [f for f in fragments if f]
    if sum(len(f) for f in fragments) < 10:
        return False
    haystack, position = normalize_text(text), 0
    for fragment in fragments:
        found = haystack.find(fragment, position)
        if found < 0:
            return False
        position = found + len(fragment)
    return True


def _check_citation(c: Citation, index: EvidenceIndex) -> tuple[Optional[str], list[Evidence]]:
    items = index.get(c.accession, c.section_or_tag)
    where = f"{c.accession} {c.section_or_tag}"
    if not items:
        return f"cites {where}, which no tool returned in this conversation", []
    for item in items:
        if item.kind == "computed":
            bad = [i for i in item.inputs if not index.operand_supported(i.accession, i.locator, i.value)]
            if bad:
                names = ", ".join(f"{i.value} from {i.accession} {i.locator}" for i in bad)
                return f"cites {where}, which was computed from inputs no tool returned ({names})", []
    textual = any(item.text for item in items)
    # Figures (XBRL values, computed results) have no text to quote: the numbers in the claim are checked
    # against them instead (see verify_answer), so a citation of a figure needs no quote or value of its own.
    if textual and c.quote is None and c.value is None:
        return f"citation {where} has neither a quote nor a value", []
    if textual and c.quote is not None and not any(quote_matches(c.quote, item.text or "") for item in items):
        return f"quote not found verbatim in {where}: \"{c.quote[:120]}\"", []
    if c.value is not None and not any(values_equal(c.value, item.values) for item in items):
        return f"value {c.value} is not a value {where} returned", []
    return None, items


def verify_answer(answer: Optional[AgentAnswer], evidence: list[Evidence]) -> VerificationReport:
    if answer is None:
        return VerificationReport(
            passed=False,
            failures=[ClaimFailure(claim_index=-1, claim_text="", reasons=["no structured answer was produced"])],
        )

    index = EvidenceIndex(evidence)
    failures: list[ClaimFailure] = []
    verified: list[int] = []
    total = valid = 0
    all_values: list[float] = []

    for i, claim in enumerate(answer.claims):
        reasons: list[str] = []
        claim_values: list[float] = []
        if not claim.citations:
            reasons.append("the claim has no citation")
        for citation in claim.citations:
            total += 1
            problem, items = _check_citation(citation, index)
            if problem:
                reasons.append(problem)
                continue
            valid += 1
            for item in items:
                claim_values.extend(item.values)
        for number in numbers_to_check(claim.text):
            if not number_matches(number, claim_values):
                reasons.append(f"number '{number.raw}' does not match any value in the sources this claim cites")
        all_values.extend(claim_values)
        if reasons:
            failures.append(ClaimFailure(claim_index=i, claim_text=claim.text, reasons=reasons))
        else:
            verified.append(i)

    summary_bad = [n.raw for n in numbers_to_check(answer.summary) if not number_matches(n, all_values)]
    if summary_bad:
        failures.append(ClaimFailure(
            claim_index=-1, claim_text=answer.summary,
            reasons=[f"number '{raw}' in the summary does not match any cited value" for raw in summary_bad],
        ))
    if answer.enough_evidence and not answer.claims:
        failures.append(ClaimFailure(claim_index=-1, claim_text=answer.summary, reasons=["the answer has no cited claims"]))

    return VerificationReport(
        passed=not failures, failures=failures, citations_total=total,
        citations_valid=valid, verified_claim_indexes=verified,
    )


def feedback_message(report: VerificationReport) -> str:
    lines = ["Your answer failed verification. Fix or drop these claims, and call tools again if you need more evidence:"]
    for f in report.failures:
        where = "Summary" if f.claim_index < 0 else f"Claim {f.claim_index + 1}"
        lines.append(f"- {where}: \"{f.claim_text[:200]}\"")
        lines.extend(f"    - {reason}" for reason in f.reasons)
    lines.append(
        "Copy accession numbers and locators exactly as tools returned them, quote text verbatim, "
        "and take every number from a tool result. Use compute_ratio or compare_periods for any arithmetic."
    )
    return "\n".join(lines)
