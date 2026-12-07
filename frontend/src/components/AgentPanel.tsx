import { useRef, useState } from 'react'
import { askAgent, AgentCitation, AgentEvent, AgentMode, AgentResult, ClaimFailure, FilingDetail, PlanStep } from '../services/api'

interface Props {
  filing: FilingDetail
}

const TOOL_LABELS: Record<string, string> = {
  search_filing: 'Search filing',
  get_financial_statement: 'Financial statement',
  get_xbrl_metric: 'Reported value (XBRL)',
  compute_ratio: 'Compute ratio',
  compare_periods: 'Compare years',
  compare_risk_factors: 'Compare risk factors',
}

const STOP_REASONS: Record<string, string> = {
  step_limit: 'tool step limit reached',
  token_limit: 'token budget reached',
  cost_limit: 'cost budget reached',
}

const ACTION_LABELS: Record<string, string> = {
  metric_trend: 'Metric over years',
  ratio_trend: 'Ratio over years',
  risk_changes: 'Risk factor changes',
  search: 'Search filing',
  statement: 'Financial statement',
  sql: 'Database query',
}

function describePlanStep(step: PlanStep): string {
  const parts = [step.metric && step.denominator ? `${step.metric} / ${step.denominator}` : step.metric,
    step.statement, step.query, step.years && step.years.length ? step.years.join(', ') : 'latest years']
  return parts.filter(Boolean).join(' · ')
}

type Step =
  | { kind: 'tool'; id: string; name: string; args: Record<string, unknown>; ok?: boolean; error?: string | null; evidence?: number }
  | { kind: 'plan'; index: number; action: string; company: string; detail: string; message?: string; ok?: boolean; error?: string | null; evidence?: number }
  | { kind: 'ask'; question: string; options: string[]; answered?: string }
  | { kind: 'note'; text: string; tone: 'muted' | 'good' | 'bad' }
  | { kind: 'failures'; failures: ClaimFailure[]; retrying: boolean }

interface Turn {
  question: string
  steps: Step[]
  result: AgentResult | null
  error: string | null
}

const SECTION_LOCATOR = /^(business|risk_factors|mda|quantitative|financials):L(\d+)/

function formatArgs(args: Record<string, unknown>): string {
  return Object.entries(args)
    .map(([key, value]) => {
      if (Array.isArray(value)) return `${key}: ${value.join(', ')}`
      if (value && typeof value === 'object') {
        const v = value as { value?: unknown }
        return `${key}: ${v.value ?? JSON.stringify(value)}`
      }
      return `${key}: ${value}`
    })
    .join(' · ')
}

function citationSource(c: AgentCitation, filing: FilingDetail): { label: string; jump: (() => void) | null; note: string } {
  const sameFiling = c.accession === filing.accession_number
  const section = c.section_or_tag.match(SECTION_LOCATOR)
  if (sameFiling && section) {
    const [, sectionKey, line] = section
    return {
      label: c.section_or_tag,
      note: 'Jump to this line in the filing below',
      jump: () => window.dispatchEvent(new CustomEvent('filing-citation-jump', { detail: { sectionKey, lineStart: Number(line) } })),
    }
  }
  if (sameFiling && c.section_or_tag.startsWith('financial_tables')) {
    return {
      label: c.section_or_tag,
      note: 'Jump to the financial tables below',
      jump: () => document.getElementById('sec-financial_tables-line-1')?.scrollIntoView({ behavior: 'smooth', block: 'center' }),
    }
  }
  if (c.accession === 'computed') return { label: c.section_or_tag, jump: null, note: 'Computed by the agent from cited values' }
  if (c.section_or_tag.startsWith('xbrl:')) return { label: c.section_or_tag, jump: null, note: `Reported XBRL value from filing ${c.accession}` }
  return { label: c.section_or_tag, jump: null, note: `From another filing: ${c.accession}` }
}

export default function AgentPanel({ filing }: Props) {
  const [question, setQuestion] = useState('')
  const [turns, setTurns] = useState<Turn[]>([])
  const [threadId, setThreadId] = useState<string | null>(null)
  const [running, setRunning] = useState(false)
  const [mode, setMode] = useState<AgentMode>('plan')
  const abortRef = useRef<AbortController | null>(null)

  const year = filing.report_date ? Number(filing.report_date.slice(0, 4)) : new Date().getFullYear() - 1
  const t = filing.ticker
  const examples = [
    `How did ${t}'s gross margin change from ${year - 2} to ${year}, and what risk factors were added in that period?`,
    `What was ${t}'s ratio of total liabilities to shareholders' equity in ${year - 2}, ${year - 1} and ${year}?`,
    `What were ${t}'s revenue and net income in fiscal ${year}?`,
  ]

  const updateLast = (change: (turn: Turn) => Turn) =>
    setTurns(prev => prev.length ? [...prev.slice(0, -1), change(prev[prev.length - 1])] : prev)

  const onEvent = (event: AgentEvent) => {
    switch (event.type) {
      case 'start':
        setThreadId(event.thread_id)
        break
      case 'plan':
        updateLast(turn => ({
          ...turn,
          steps: [...turn.steps, ...event.steps.map((s, index) => ({
            kind: 'plan' as const, index, action: s.action, company: s.company.toUpperCase(), detail: describePlanStep(s),
          }))],
        }))
        break
      case 'progress':
        updateLast(turn => ({
          ...turn,
          steps: turn.steps.map(step => step.kind === 'plan' && step.index === event.index ? { ...step, message: event.message } : step),
        }))
        break
      case 'step_result':
        updateLast(turn => ({
          ...turn,
          steps: turn.steps.map(step => step.kind === 'plan' && step.index === event.index
            ? { ...step, ok: event.ok, error: event.error, evidence: event.evidence_count, company: event.company } : step),
        }))
        break
      case 'needs_input':
        updateLast(turn => ({ ...turn, steps: [...turn.steps, { kind: 'ask', question: event.question, options: event.options }] }))
        break
      case 'tool_call':
        updateLast(turn => ({ ...turn, steps: [...turn.steps, { kind: 'tool', id: event.id, name: event.name, args: event.args }] }))
        break
      case 'tool_result':
        updateLast(turn => ({
          ...turn,
          steps: turn.steps.map(step =>
            step.kind === 'tool' && step.id === event.id
              ? { ...step, ok: event.ok, error: event.error, evidence: event.evidence_count }
              : step),
        }))
        break
      case 'limit':
        updateLast(turn => ({ ...turn, steps: [...turn.steps, { kind: 'note', tone: 'muted', text: `Stopped calling tools: ${STOP_REASONS[event.reason] || event.reason}.` }] }))
        break
      case 'draft':
        updateLast(turn => ({
          ...turn,
          steps: [...turn.steps, { kind: 'note', tone: 'muted', text: event.parsed ? `Drafted an answer with ${event.claims} claim${event.claims === 1 ? '' : 's'}.` : 'The model did not return a structured answer.' }],
        }))
        break
      case 'verification':
        updateLast(turn => ({
          ...turn,
          steps: [
            ...turn.steps,
            {
              kind: 'note',
              tone: event.passed ? 'good' : 'bad',
              text: event.check === 'support'
                ? (event.passed ? 'Support check passed: the cited text supports each claim.' : 'Support check failed: some cited text does not support its claim.')
                : event.passed
                  ? `Check passed: ${event.citations_valid} of ${event.citations_total} citations confirmed against the sources.`
                  : `Check failed: ${event.citations_valid} of ${event.citations_total} citations confirmed.`,
            },
            ...(event.passed ? [] : [{ kind: 'failures' as const, failures: event.failures, retrying: event.retrying }]),
          ],
        }))
        break
      case 'final':
        updateLast(turn => ({ ...turn, result: event.result }))
        break
      case 'error':
        updateLast(turn => ({ ...turn, error: event.message }))
        break
    }
  }

  const submit = async (q = question, resume?: string) => {
    const trimmed = q.trim()
    if ((!trimmed && resume === undefined) || running) return
    setRunning(true)
    if (resume === undefined) {
      setQuestion('')
      setTurns(prev => [...prev, { question: trimmed, steps: [], result: null, error: null }])
    } else {
      updateLast(turn => ({
        ...turn,
        steps: turn.steps.map(step => step.kind === 'ask' && !step.answered ? { ...step, answered: resume } : step),
      }))
    }
    const controller = new AbortController()
    abortRef.current = controller
    try {
      await askAgent(resume === undefined ? trimmed : null, threadId, onEvent, controller.signal, { mode, resume })
    } catch (e: any) {
      if (e?.name !== 'AbortError') updateLast(turn => ({ ...turn, error: e?.message || 'Could not reach the agent.' }))
    } finally {
      setRunning(false)
      abortRef.current = null
    }
  }

  const reset = () => {
    abortRef.current?.abort()
    setTurns([])
    setThreadId(null)
    setQuestion('')
  }

  const chip = { fontSize: 11, borderRadius: 10, padding: '3px 8px', whiteSpace: 'nowrap' as const }

  return (
    <div style={{
      background: 'var(--card)', border: '1px solid var(--border)', borderRadius: 'var(--radius)',
      boxShadow: 'var(--shadow)', padding: '16px 18px',
    }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', gap: 16, alignItems: 'flex-start', marginBottom: 12 }}>
        <div>
          <h3 style={{ fontSize: 13, fontWeight: 600, color: 'var(--text2)', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: 4 }}>
            Multi-step Research Agent
          </h3>
          <p style={{ fontSize: 12, color: 'var(--text3)', maxWidth: 640 }}>
            Looks across years and companies with filing tools, does the math in code, and checks every quote and number
            against the sources before showing the answer. Slower than the Q&A above.
          </p>
          <div style={{ display: 'flex', gap: 6, marginTop: 8 }} role="group" aria-label="Agent mode">
            {(['plan', 'deep'] as AgentMode[]).map(m => (
              <button
                key={m}
                onClick={() => setMode(m)}
                disabled={running}
                aria-pressed={mode === m}
                title={m === 'plan' ? 'Plans the research, runs the steps in code, then writes: fewer model calls' : 'The model picks tools step by step: slower, more flexible'}
                style={{
                  fontSize: 11, padding: '3px 9px', borderRadius: 10, border: '1px solid var(--border2)',
                  background: mode === m ? 'var(--accent)' : 'var(--bg2)', color: mode === m ? '#fff' : 'var(--text2)',
                }}
              >
                {m === 'plan' ? 'Plan (faster)' : 'Deep'}
              </button>
            ))}
          </div>
        </div>
        {turns.length > 0 && (
          <button onClick={reset} style={{ fontSize: 12, color: 'var(--text2)', border: '1px solid var(--border2)', borderRadius: 'var(--radius)', padding: '5px 10px', background: 'var(--bg2)', whiteSpace: 'nowrap' }}>
            New conversation
          </button>
        )}
      </div>

      {turns.map((turn, ti) => (
        <div key={ti} style={{ borderTop: ti ? '1px solid var(--border)' : 'none', paddingTop: ti ? 12 : 0, marginBottom: 12 }}>
          <p style={{ fontSize: 13, fontWeight: 600, color: 'var(--text)', marginBottom: 8 }}>{turn.question}</p>

          {turn.steps.length > 0 && (
            <ol style={{ listStyle: 'none', margin: '0 0 10px', padding: '8px 10px', background: 'var(--bg2)', borderRadius: 'var(--radius)', display: 'flex', flexDirection: 'column', gap: 5 }}>
              {turn.steps.map((step, si) => {
                if (step.kind === 'tool') {
                  const state = step.ok === undefined ? '…' : step.ok ? '✓' : '✕'
                  const color = step.ok === undefined ? 'var(--text3)' : step.ok ? 'var(--green)' : 'var(--red)'
                  return (
                    <li key={si} style={{ fontSize: 12, color: 'var(--text2)', display: 'flex', gap: 8 }}>
                      <span style={{ color, fontWeight: 700, width: 12 }}>{state}</span>
                      <span>
                        <strong style={{ color: 'var(--text)' }}>{TOOL_LABELS[step.name] || step.name}</strong>
                        <span style={{ fontFamily: 'var(--mono)', fontSize: 11, color: 'var(--text3)' }}> {formatArgs(step.args)}</span>
                        {step.ok && <span style={{ color: 'var(--text3)' }}> — {step.evidence} sourced item{step.evidence === 1 ? '' : 's'}</span>}
                        {step.ok === false && <span style={{ color: 'var(--red)' }}> — {step.error}</span>}
                      </span>
                    </li>
                  )
                }
                if (step.kind === 'plan') {
                  const state = step.ok === undefined ? '…' : step.ok ? '✓' : '✕'
                  const color = step.ok === undefined ? 'var(--text3)' : step.ok ? 'var(--green)' : 'var(--red)'
                  return (
                    <li key={si} style={{ fontSize: 12, color: 'var(--text2)', display: 'flex', gap: 8 }}>
                      <span style={{ color, fontWeight: 700, width: 12 }}>{state}</span>
                      <span>
                        <strong style={{ color: 'var(--text)' }}>{ACTION_LABELS[step.action] || step.action}</strong>
                        <span style={{ color: 'var(--text2)' }}> {step.company}</span>
                        <span style={{ fontFamily: 'var(--mono)', fontSize: 11, color: 'var(--text3)' }}> {step.detail}</span>
                        {step.ok && <span style={{ color: 'var(--text3)' }}> — {step.evidence} sourced item{step.evidence === 1 ? '' : 's'}</span>}
                        {step.ok === false && <span style={{ color: 'var(--red)' }}> — {step.error}</span>}
                        {step.ok === undefined && step.message && <span style={{ color: 'var(--text3)' }}> — {step.message}</span>}
                      </span>
                    </li>
                  )
                }
                if (step.kind === 'ask') {
                  return (
                    <li key={si} style={{ fontSize: 12, color: 'var(--text)', paddingLeft: 20 }}>
                      <div style={{ marginBottom: 4 }}>{step.question}</div>
                      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                        {step.options.map(option => (
                          <button
                            key={option}
                            onClick={() => submit('', option)}
                            disabled={running || !!step.answered}
                            style={{
                              fontSize: 11, fontFamily: 'var(--mono)', padding: '3px 9px', borderRadius: 'var(--radius)',
                              border: '1px solid var(--accent)', color: step.answered === option ? '#fff' : 'var(--accent)',
                              background: step.answered === option ? 'var(--accent)' : 'var(--card)',
                            }}
                          >
                            {option}
                          </button>
                        ))}
                      </div>
                    </li>
                  )
                }
                if (step.kind === 'note') {
                  const color = step.tone === 'good' ? 'var(--green)' : step.tone === 'bad' ? 'var(--red)' : 'var(--text2)'
                  return <li key={si} style={{ fontSize: 12, color, paddingLeft: 20 }}>{step.text}</li>
                }
                return (
                  <li key={si} style={{ fontSize: 12, color: 'var(--text2)', paddingLeft: 20 }}>
                    {step.failures.map((f, fi) => (
                      <div key={fi} style={{ marginBottom: 2 }}>
                        <span style={{ color: 'var(--text3)' }}>{f.claim_index < 0 ? 'Summary' : `Claim ${f.claim_index + 1}`}:</span> {f.reasons.join('; ')}
                      </div>
                    ))}
                    {step.retrying && <div style={{ color: 'var(--text3)' }}>Sent back to the model to fix.</div>}
                  </li>
                )
              })}
              {running && ti === turns.length - 1 && !turn.result && !turn.error && (
                <li style={{ fontSize: 12, color: 'var(--text3)', paddingLeft: 20 }}>Working…</li>
              )}
            </ol>
          )}

          {turn.error && <p style={{ color: 'var(--red)', fontSize: 13 }}>{turn.error}</p>}

          {turn.result && (
            <div>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 8 }}>
                {turn.result.status === 'answered'
                  ? <span style={{ ...chip, color: 'var(--green)', background: 'var(--green-bg)' }}>Verified answer</span>
                  : <span style={{ ...chip, color: 'var(--red)', background: 'var(--red-bg)' }}>Not enough evidence</span>}
                <span style={{ ...chip, color: 'var(--text2)', background: 'var(--bg2)' }}>
                  {turn.result.tool_rounds} {turn.result.mode === 'plan' ? 'research step' : 'tool round'}{turn.result.tool_rounds === 1 ? '' : 's'}
                </span>
                <span style={{ ...chip, color: 'var(--text2)', background: 'var(--bg2)' }}>{turn.result.model_calls} model call{turn.result.model_calls === 1 ? '' : 's'}</span>
                {turn.result.verify_retries > 0 && <span style={{ ...chip, color: 'var(--text2)', background: 'var(--bg2)' }}>{turn.result.verify_retries} retry</span>}
                {turn.result.stop_reason && <span style={{ ...chip, color: 'var(--text2)', background: 'var(--bg2)' }}>{STOP_REASONS[turn.result.stop_reason] || turn.result.stop_reason}</span>}
                {turn.result.estimated_cost_usd !== null && <span style={{ ...chip, color: 'var(--text2)', background: 'var(--bg2)' }}>${turn.result.estimated_cost_usd.toFixed(4)}</span>}
              </div>
              <p style={{ color: 'var(--text)', fontSize: 13.5, lineHeight: 1.7, marginBottom: 10 }}>{turn.result.answer.summary}</p>
              {turn.result.answer.claims.length > 0 && (
                <ul style={{ margin: 0, paddingLeft: 18, display: 'flex', flexDirection: 'column', gap: 8 }}>
                  {turn.result.answer.claims.map((claim, ci) => (
                    <li key={ci} style={{ fontSize: 13, color: 'var(--text)', lineHeight: 1.6 }}>
                      {claim.text}
                      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 4 }}>
                        {claim.citations.map((c, k) => {
                          const source = citationSource(c, filing)
                          const detail = c.quote ? `“${c.quote}”` : c.value !== null ? `value ${c.value}` : ''
                          return (
                            <button
                              key={k}
                              onClick={source.jump || undefined}
                              disabled={!source.jump}
                              title={`${source.note}${detail ? `\n${detail}` : ''}`}
                              style={{
                                border: '1px solid var(--border2)', borderRadius: 'var(--radius)', padding: '3px 7px',
                                background: 'var(--bg2)', fontSize: 11, fontFamily: 'var(--mono)',
                                color: source.jump ? 'var(--accent)' : 'var(--text3)',
                                cursor: source.jump ? 'pointer' : 'default',
                              }}
                            >
                              {source.label}
                            </button>
                          )
                        })}
                      </div>
                      {claim.citations.filter(c => c.quote).map((c, k) => (
                        <blockquote key={k} style={{ margin: '4px 0 0', paddingLeft: 8, borderLeft: '2px solid var(--border2)', color: 'var(--text2)', fontSize: 12, fontStyle: 'italic' }}>
                          {c.quote!.length > 220 ? `${c.quote!.slice(0, 220)}…` : c.quote}
                        </blockquote>
                      ))}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </div>
      ))}

      <div style={{ display: 'flex', gap: 8, marginBottom: 10 }}>
        <textarea
          value={question}
          onChange={e => setQuestion(e.target.value)}
          placeholder={turns.length ? 'Ask a follow-up…' : 'Ask a question that spans years or companies…'}
          rows={2}
          style={{
            flex: 1, resize: 'vertical', minHeight: 46, maxHeight: 120, padding: '10px 12px',
            border: '1.5px solid var(--border)', borderRadius: 'var(--radius)', background: 'var(--card)',
            color: 'var(--text)', fontSize: 13, outline: 'none', lineHeight: 1.5,
          }}
          onFocus={e => { e.target.style.borderColor = 'var(--accent)'; e.target.style.boxShadow = '0 0 0 3px rgba(193,127,62,0.12)' }}
          onBlur={e => { e.target.style.borderColor = 'var(--border)'; e.target.style.boxShadow = 'none' }}
          onKeyDown={e => { if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') submit() }}
        />
        <button
          onClick={() => submit()}
          disabled={running || !question.trim()}
          style={{
            alignSelf: 'stretch', minWidth: 96, padding: '0 16px', borderRadius: 'var(--radius)',
            background: question.trim() ? 'var(--accent)' : 'var(--bg3)', color: question.trim() ? '#fff' : 'var(--text3)',
            fontWeight: 700, fontSize: 13, opacity: running ? 0.65 : 1,
          }}
        >
          {running ? 'Working…' : 'Ask agent'}
        </button>
      </div>

      {turns.length === 0 && (
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          {examples.map(example => (
            <button
              key={example}
              onClick={() => submit(example)}
              disabled={running}
              style={{ fontSize: 12, color: 'var(--text2)', border: '1px solid var(--border2)', borderRadius: 'var(--radius)', padding: '5px 9px', background: 'var(--bg2)', textAlign: 'left' }}
            >
              {example}
            </button>
          ))}
        </div>
      )}
    </div>
  )
}
