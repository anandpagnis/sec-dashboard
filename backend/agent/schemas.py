"""Typed data that flows between the tools, the verify step and the API.

Every tool returns a typed result for the model plus a list of ``Evidence`` items.
The verify step trusts nothing except those evidence items.
"""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Evidence: what a tool actually returned, with where it came from
# ---------------------------------------------------------------------------

EvidenceKind = Literal["passage", "table", "xbrl", "computed", "risk_heading"]


class Operand(BaseModel):
    """A number plus the source it was taken from. Used as input to the math tools."""

    value: float = Field(description="The number exactly as a tool returned it.")
    accession: str = Field(description="Accession number of the source, exactly as a tool returned it.")
    locator: str = Field(description="Locator of the source (section, table or XBRL tag), exactly as a tool returned it.")


class Evidence(BaseModel):
    accession: str
    locator: str
    kind: EvidenceKind
    company: Optional[str] = None
    fiscal_year: Optional[int] = None
    text: Optional[str] = None
    values: list[float] = Field(default_factory=list)
    inputs: list[Operand] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Tool results (what the model reads)
# ---------------------------------------------------------------------------

class Passage(BaseModel):
    rank: int
    accession: str
    company: str
    fiscal_year: Optional[int] = None
    section: str
    locator: str
    text: str


class SearchResult(BaseModel):
    company: str
    fiscal_year: Optional[int] = None
    accession: str
    query: str
    section_filter: Optional[str] = None
    passages: list[Passage]


class LineItem(BaseModel):
    label: str
    cells: list[str]
    values: list[Optional[float]]


class StatementResult(BaseModel):
    company: str
    fiscal_year: Optional[int] = None
    accession: str
    statement: str
    title: str
    locator: str
    unit_hint: Optional[str] = None
    line_items: list[LineItem]


class MetricValue(BaseModel):
    company: str
    tag: str
    fiscal_year: int
    value: float
    unit: str
    start: Optional[str] = None
    end: str
    accession: str
    form: str
    filed: Optional[str] = None
    locator: str


class RatioResult(BaseModel):
    label: str
    value: float
    formula: str
    numerator: Operand
    denominator: Operand
    accession: str = "computed"
    locator: str


class QueryResult(BaseModel):
    sql: str
    columns: list[str]
    rows: list[dict]
    citable: bool = Field(description="True when rows include accession, locator and value, so they can be cited.")


class PeriodValue(BaseModel):
    fiscal_year: int
    value: float
    numerator: MetricValue
    denominator: Optional[MetricValue] = None


class PeriodChange(BaseModel):
    from_year: int
    to_year: int
    abs_change: float
    pct_change: Optional[float] = Field(None, description="Percent change, e.g. 5.3 means 5.3 percent.")
    points_change: Optional[float] = Field(None, description="Change in percentage points, only for ratio metrics.")


class PeriodComparison(BaseModel):
    company: str
    metric: str
    denominator: Optional[str] = None
    is_ratio: bool
    periods: list[PeriodValue]
    changes: list[PeriodChange]
    accession: str = "computed"
    locator: str


class RiskHeading(BaseModel):
    heading: str
    fiscal_year: int
    accession: str
    locator: str


class RiskRewording(BaseModel):
    before: RiskHeading
    after: RiskHeading
    heading_similarity: float
    paragraph_similarity: float


class RiskFactorDiff(BaseModel):
    company: str
    from_year: int
    to_year: int
    from_accession: str
    to_accession: str
    added: list[RiskHeading]
    removed: list[RiskHeading]
    reworded: list[RiskRewording] = Field(default_factory=list)
    unchanged_count: int
    method: str = (
        "Risk factors are matched one to one across the two years when their headings are worded alike, or when "
        "the paragraphs under them are alike (TF-IDF cosine, which ignores wording repeated across most risks). "
        "Matched risks with edited headings are listed as reworded; unmatched ones as added or removed."
    )


# ---------------------------------------------------------------------------
# The structured answer and its verification
# ---------------------------------------------------------------------------

class Citation(BaseModel):
    accession: str = Field(
        description="Accession number exactly as a tool returned it, or 'computed' for compute_ratio and compare_periods results."
    )
    section_or_tag: str = Field(
        description=(
            "The locator exactly as the tool returned it, for example 'risk_factors:L12-L13', "
            "'financial_tables:T1', 'xbrl:us-gaap:GrossProfit:FY2025' or 'computed:ratio:1a2b3c4d'."
        )
    )
    quote: Optional[str] = Field(None, description="Text copied verbatim from that tool result, when the claim rests on text.")
    value: Optional[float] = Field(None, description="A number exactly as that tool result gave it, when the claim rests on a number.")


class Claim(BaseModel):
    text: str = Field(description="One factual statement.")
    citations: list[Citation] = Field(default_factory=list)


class AgentAnswer(BaseModel):
    summary: str = Field(description="A short answer that only restates the claims below.")
    claims: list[Claim] = Field(default_factory=list)
    enough_evidence: bool = Field(
        True, description="False when the filings do not contain what the question asks for."
    )


class ClaimFailure(BaseModel):
    claim_index: int = Field(description="Index into claims, or -1 for the summary.")
    claim_text: str
    reasons: list[str]


class VerificationReport(BaseModel):
    passed: bool
    failures: list[ClaimFailure] = Field(default_factory=list)
    citations_total: int = 0
    citations_valid: int = 0
    verified_claim_indexes: list[int] = Field(default_factory=list)

    @property
    def citation_validity(self) -> Optional[float]:
        return self.citations_valid / self.citations_total if self.citations_total else None


class AgentResult(BaseModel):
    model_config = ConfigDict(protected_namespaces=())  # allows the field name "model_calls"

    status: Literal["answered", "not_enough_evidence"]
    answer: AgentAnswer = Field(description="Contains verified claims only.")
    verification: Optional[VerificationReport] = None
    first_draft_verification: Optional[VerificationReport] = None
    tool_rounds: int = 0
    verify_retries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: Optional[float] = None
    stop_reason: Optional[str] = None
    model_calls: int = 0
    mode: str = "deep"
    plan: Optional[list[dict]] = None
    prompt_version: Optional[str] = None
