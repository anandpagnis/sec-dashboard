import axios from 'axios'

const api = axios.create({
  baseURL: '/api',
  timeout: 30000,
})

export interface FilingRecord {
  accession_number: string
  filing_date: string
  report_date: string | null
  form: string
  primary_document: string | null
  primary_doc_description: string | null
  size: number | null
}

export interface CompanyInfo {
  cik: string
  name: string
  tickers: string[]
  exchanges: string[]
  sic: string | null
  sic_description: string | null
  ein: string | null
  state_of_incorporation: string | null
  fiscal_year_end: string | null
  business_address: Record<string, string> | null
  mailing_address: Record<string, string> | null
  filings_10k: FilingRecord[]
}

export interface FilingDetail {
  ticker: string
  cik: string
  company_name: string
  accession_number: string
  filing_date: string
  report_date: string | null
  business: string
  risk_factors: string
  mda: string
  financials: string
  quantitative: string
  financial_highlights: Record<string, { value: number; end: string; unit: string; taxonomy?: string }>
  financial_tables: FinancialTable[]
}

export interface FinancialTable {
  title: string
  raw_title: string | null
  section: string
  rows: string[][]
  normalized_text: string
  keywords: string[]
  citation_id: string | null
}

export interface EvidenceRef {
  id: string
  label: string
  section_key: string
  line_start: number
  line_end: number
}

export interface FilingAnswer {
  answer: string
  model: string
  sources: string[]
  used_local_llm: boolean
  latency_ms: number | null
  query_class: string | null
  retrieved_chunks: string[]
  reranked_chunks: string[]
  facts: string | null
  evidence_refs: EvidenceRef[]
}

export interface AutocompleteResult {
  ticker: string
  name: string
  cik: string
}

export const searchCompany = (ticker: string) =>
  api.get<CompanyInfo>(`/search/${ticker}`).then(r => r.data)

export const getFilingDetail = (cik: string, accession: string, ticker: string) =>
  api.get<FilingDetail>(`/filing/${cik}/${accession}?ticker=${ticker}`).then(r => r.data)

export const askFiling = (question: string, filing: FilingDetail) =>
  api.post<FilingAnswer>('/ask', { question, filing }, { timeout: 130000 }).then(r => r.data)

export const autocomplete = (q: string) =>
  api.get<AutocompleteResult[]>(`/autocomplete?q=${encodeURIComponent(q)}`).then(r => r.data)

// ---------------------------------------------------------------------------
// Multi-step agent (POST /api/agent/ask, streamed as newline-delimited JSON)
// ---------------------------------------------------------------------------

export interface AgentCitation {
  accession: string
  section_or_tag: string
  quote: string | null
  value: number | null
}

export interface AgentClaim {
  text: string
  citations: AgentCitation[]
}

export interface AgentAnswer {
  summary: string
  claims: AgentClaim[]
  enough_evidence: boolean
}

export interface ClaimFailure {
  claim_index: number
  claim_text: string
  reasons: string[]
}

export interface VerificationReport {
  passed: boolean
  failures: ClaimFailure[]
  citations_total: number
  citations_valid: number
  verified_claim_indexes: number[]
}

export interface AgentResult {
  status: 'answered' | 'not_enough_evidence'
  answer: AgentAnswer
  verification: VerificationReport | null
  first_draft_verification: VerificationReport | null
  tool_rounds: number
  verify_retries: number
  input_tokens: number
  output_tokens: number
  estimated_cost_usd: number | null
  stop_reason: string | null
  model_calls: number
  mode: 'plan' | 'deep'
  plan: PlanStep[] | null
}

export interface PlanStep {
  action: string
  company: string
  metric?: string | null
  denominator?: string | null
  years?: number[]
  query?: string | null
  section?: string | null
  statement?: string | null
}

export type AgentMode = 'plan' | 'deep'

export type AgentEvent =
  | { type: 'start'; thread_id: string }
  | { type: 'tool_call'; id: string; name: string; args: Record<string, unknown> }
  | { type: 'tool_result'; id: string; name: string; ok: boolean; error: string | null; evidence_count: number; preview: string }
  | { type: 'limit'; reason: string }
  | { type: 'plan'; steps: PlanStep[] }
  | { type: 'progress'; index: number; message: string }
  | { type: 'step_result'; index: number; action: string; company: string; ok: boolean; error: string | null; evidence_count: number; preview: string }
  | { type: 'needs_input'; question: string; options: string[] }
  | { type: 'draft'; claims: number; parsed: boolean }
  | { type: 'verification'; check?: 'citations' | 'support'; passed: boolean; citations_total: number; citations_valid: number; failures: ClaimFailure[]; retrying: boolean }
  | { type: 'final'; result: AgentResult }
  | { type: 'error'; message: string }

/** Streams agent events as they arrive. Uses fetch because axios cannot read a streamed response body. */
export async function askAgent(
  question: string | null,
  threadId: string | null,
  onEvent: (event: AgentEvent) => void,
  signal?: AbortSignal,
  options: { mode?: AgentMode; resume?: string } = {},
): Promise<void> {
  const response = await fetch('/api/agent/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, thread_id: threadId, stream: true, mode: options.mode, resume: options.resume }),
    signal,
  })
  if (!response.ok || !response.body) {
    let detail = `Request failed (${response.status})`
    try { detail = (await response.json()).detail || detail } catch { /* not JSON */ }
    throw new Error(detail)
  }
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    let newline = buffer.indexOf('\n')
    while (newline >= 0) {
      const line = buffer.slice(0, newline).trim()
      buffer = buffer.slice(newline + 1)
      if (line) onEvent(JSON.parse(line) as AgentEvent)
      newline = buffer.indexOf('\n')
    }
  }
  if (buffer.trim()) onEvent(JSON.parse(buffer) as AgentEvent)
}

export default api

// ---------------------------------------------------------------------------
// Company Brief (GET /api/companies/{ticker}/brief)
// ---------------------------------------------------------------------------

export interface SourceRef { accession: string; locator: string }

export interface TrendRow {
  fiscal_year: number
  revenue: number | null
  gross_profit: number | null
  operating_income: number | null
  net_income: number | null
  operating_cash_flow: number | null
  total_liabilities: number | null
  stockholders_equity: number | null
  gross_margin: number | null
  operating_margin: number | null
  net_margin: number | null
  liabilities_to_equity: number | null
  revenue_growth_pct: number | null
  revenue_source?: SourceRef | null
}

export interface RiskHeadingRef { heading: string; fiscal_year: number; accession: string; locator: string }

export interface CompanyBriefData {
  company: string
  name: string | null
  generated_at: string
  profile: { cik?: string; name?: string; sic_description?: string | null; fiscal_year_end?: string | null; exchanges?: string[] }
  years: number[]
  trends: TrendRow[]
  quarters: { period_start: string; period_end: string; value: number; accession: string }[]
  size_rank: { metric: string; period: string; position: number; total: number; percentile: number; note: string } | null
  risk_changes: {
    from_year: number; to_year: number; added: RiskHeadingRef[]; removed: RiskHeadingRef[]
    reworded: { before: RiskHeadingRef; after: RiskHeadingRef }[]; unchanged_count: number
  } | null
  section_changes: Record<string, { from_year: number; to_year: number; change_score: number; rising_terms: string[] }>
  tone: { years: number[]; previous: { per_thousand: Record<string, number> } | null; latest: { per_thousand: Record<string, number> } } | null
  events: { date: string; form: string; accession: string; url: string; items: { code: string; description: string }[] }[]
  insiders: { filings_last_90_days: number; filings_last_365_days: number; parsed: number; shares_bought: number; shares_sold: number } | null
  summary: AgentAnswer | null
  summary_verification: VerificationReport | null
  notes: string[]
}

export const getCompanyBrief = (ticker: string, options: { fiscalYear?: number; sections?: string; summary?: boolean } = {}) =>
  api.get<CompanyBriefData>(`/companies/${encodeURIComponent(ticker)}/brief`, {
    params: { fiscal_year: options.fiscalYear, sections: options.sections, summary: options.summary || false },
    timeout: 120000,
  }).then(r => r.data)

export const briefMarkdownUrl = (ticker: string, fiscalYear?: number) =>
  `/api/companies/${encodeURIComponent(ticker)}/brief.md${fiscalYear ? `?fiscal_year=${fiscalYear}` : ''}`
