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
}

export type AgentEvent =
  | { type: 'start'; thread_id: string }
  | { type: 'tool_call'; id: string; name: string; args: Record<string, unknown> }
  | { type: 'tool_result'; id: string; name: string; ok: boolean; error: string | null; evidence_count: number; preview: string }
  | { type: 'limit'; reason: string }
  | { type: 'draft'; claims: number; parsed: boolean }
  | { type: 'verification'; passed: boolean; citations_total: number; citations_valid: number; failures: ClaimFailure[]; retrying: boolean }
  | { type: 'final'; result: AgentResult }
  | { type: 'error'; message: string }

/** Streams agent events as they arrive. Uses fetch because axios cannot read a streamed response body. */
export async function askAgent(
  question: string,
  threadId: string | null,
  onEvent: (event: AgentEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch('/api/agent/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, thread_id: threadId, stream: true }),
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
