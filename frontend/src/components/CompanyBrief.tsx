import { useEffect, useState } from 'react'
import { briefMarkdownUrl, CompanyBriefData, getCompanyBrief } from '../services/api'

interface Props {
  ticker: string
  fiscalYear?: number
}

function money(value: number | null | undefined): string {
  if (value === null || value === undefined) return '—'
  const sign = value < 0 ? '-' : ''
  const v = Math.abs(value)
  if (v >= 1e12) return `${sign}$${(v / 1e12).toFixed(1)}T`
  if (v >= 1e9) return `${sign}$${(v / 1e9).toFixed(1)}B`
  if (v >= 1e6) return `${sign}$${(v / 1e6).toFixed(1)}M`
  return `${sign}$${v.toLocaleString()}`
}

const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']

/** SEC fiscal year ends come as MMDD, for example "0925". */
function fiscalYearEnd(raw?: string | null): string {
  if (!raw || !/^\d{4}$/.test(raw)) return raw || '—'
  const month = MONTHS[Number(raw.slice(0, 2)) - 1]
  return month ? `${month} ${Number(raw.slice(2))}` : raw
}

const SECTION_NAMES: Record<string, string> = {
  risk_factors: 'Risk factors', mda: 'Management discussion', business: 'Business', financials: 'Financial statements',
  quantitative: 'Market risk',
}

/** Short readable names for citation locators; the full locator stays in the tooltip. */
function sourceLabels(locators: string[]): string {
  const years: string[] = []
  const others: string[] = []
  for (const loc of locators) {
    const xbrl = loc.match(/^xbrl:.*:FY(\d{4})$/)
    const lines = loc.match(/^(\w+):L(\d+)-L(\d+)$/)
    const table = loc.match(/^financial_tables:T(\d+)$/)
    if (xbrl) years.push(xbrl[1])
    else if (loc.startsWith('computed:')) others.push('calculated from reported figures')
    else if (lines) others.push(`${SECTION_NAMES[lines[1]] || lines[1]}, line${lines[2] === lines[3] ? ` ${lines[2]}` : `s ${lines[2]}–${lines[3]}`}`)
    else if (table) others.push(`table ${table[1]}`)
    else others.push(loc)
  }
  const labels = years.length ? [`reported figures, FY${Array.from(new Set(years)).join(', FY')}`] : []
  return [...labels, ...Array.from(new Set(others))].join('; ')
}

const pct = (value: number | null | undefined, fraction = true) =>
  value === null || value === undefined ? '—' : `${(fraction ? value * 100 : value).toFixed(1)}%`

const card = {
  background: 'var(--card)', border: '1px solid var(--border)', borderRadius: 'var(--radius)',
  boxShadow: 'var(--shadow)', padding: '16px 18px', marginBottom: 28,
}
const heading = { fontSize: 12, fontWeight: 600, color: 'var(--text2)', textTransform: 'uppercase' as const, letterSpacing: '0.08em', margin: '18px 0 8px' }
const cell = { padding: '6px 10px', borderBottom: '1px solid var(--border)', fontSize: 12.5, textAlign: 'right' as const, fontFamily: 'var(--mono)' }

export default function CompanyBrief({ ticker, fiscalYear }: Props) {
  const [brief, setBrief] = useState<CompanyBriefData | null>(null)
  const [loadingCore, setLoadingCore] = useState(true)
  const [loadingDetails, setLoadingDetails] = useState(true)
  const [summarizing, setSummarizing] = useState(false)
  const [error, setError] = useState<string | null>(null)

  // Loads by itself when a filing opens: the figures first, then risk changes and recent activity.
  useEffect(() => {
    let cancelled = false
    const merge = (part: CompanyBriefData) => setBrief(prev => prev ? {
      ...prev,
      ...(part.trends.length ? { trends: part.trends, quarters: part.quarters, size_rank: part.size_rank, profile: part.profile, name: part.name } : {}),
      ...(part.risk_changes || Object.keys(part.section_changes).length || part.events.length || part.insiders
        ? { risk_changes: part.risk_changes, section_changes: part.section_changes, tone: part.tone, events: part.events, insiders: part.insiders } : {}),
      notes: Array.from(new Set([...prev.notes, ...part.notes])),
    } : part)
    const fail = (e: any) => { if (!cancelled) setError(e?.response?.data?.detail || 'Could not build the brief.') }
    getCompanyBrief(ticker, { fiscalYear, sections: 'core' })
      .then(part => { if (!cancelled) merge(part) }).catch(fail).finally(() => { if (!cancelled) setLoadingCore(false) })
    getCompanyBrief(ticker, { fiscalYear, sections: 'changes,activity' })
      .then(part => { if (!cancelled) merge(part) }).catch(fail).finally(() => { if (!cancelled) setLoadingDetails(false) })
    return () => { cancelled = true }
  }, [ticker, fiscalYear])

  const summarize = async () => {
    setSummarizing(true)
    try {
      const withSummary = await getCompanyBrief(ticker, { fiscalYear, sections: 'core,changes', summary: true })
      setBrief(prev => prev ? { ...prev, summary: withSummary.summary, summary_verification: withSummary.summary_verification,
        notes: Array.from(new Set([...prev.notes, ...withSummary.notes])) } : withSummary)
    } catch (e: any) {
      setError(e?.response?.data?.detail || 'Could not write the summary.')
    } finally {
      setSummarizing(false)
    }
  }
  const loading = loadingCore || loadingDetails

  return (
    <section style={card} className="company-brief">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 16, flexWrap: 'wrap' }}>
        <div>
          <h3 style={{ fontSize: 13, fontWeight: 600, color: 'var(--text2)', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: 4 }}>
            Company Brief
          </h3>
          <p style={{ fontSize: 12, color: 'var(--text3)', maxWidth: 620 }}>
            Five-year figures, recent quarters, size rank, what changed since last year's 10-K, recent events and insider
            filings, computed from SEC data. The optional summary is written by the model and must pass the citation check.
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
          {loading && <span style={{ fontSize: 12, color: 'var(--text3)' }}>{loadingCore ? 'Loading figures…' : 'Loading changes and activity…'}</span>}
          <button onClick={summarize} disabled={loadingCore || summarizing || !!brief?.summary}
            style={{ fontSize: 13, fontWeight: 700, padding: '7px 14px', borderRadius: 'var(--radius)', background: 'var(--accent)', color: '#fff',
              opacity: loadingCore || summarizing || brief?.summary ? 0.65 : 1 }}>
            {summarizing ? 'Writing summary…' : brief?.summary ? 'Summary added' : 'Add summary'}
          </button>
          {brief && (
            <>
              <a href={briefMarkdownUrl(ticker, fiscalYear)} style={{ fontSize: 12, color: 'var(--accent)' }}>Download Markdown</a>
              <button onClick={() => window.print()} style={{ fontSize: 12, color: 'var(--text2)', border: '1px solid var(--border2)', borderRadius: 'var(--radius)', padding: '5px 10px' }}>
                Print
              </button>
            </>
          )}
        </div>
      </div>

      {error && <p style={{ color: 'var(--red)', fontSize: 13, marginTop: 10 }}>{error}</p>}

      {brief && (
        <div>
          <p style={{ fontSize: 12, color: 'var(--text3)', marginTop: 10 }}>
            {brief.profile.sic_description || 'Industry not reported'} · fiscal year ends {fiscalYearEnd(brief.profile.fiscal_year_end)} · built {new Date(brief.generated_at).toLocaleString()}
          </p>

          {brief.summary && (
            <>
              <div style={heading}>Summary</div>
              <p style={{ fontSize: 13.5, lineHeight: 1.7 }}>{brief.summary.summary}</p>
              <ul style={{ margin: '6px 0 0', paddingLeft: 18 }}>
                {brief.summary.claims.map((c, i) => (
                  <li key={i} style={{ fontSize: 13, lineHeight: 1.6 }}>
                    {c.text}{' '}
                    <span title={c.citations.map(x => `${x.accession} ${x.section_or_tag}`).join('\n')}
                      style={{ fontSize: 11, color: 'var(--text3)', whiteSpace: 'nowrap' }}>
                      ({sourceLabels(c.citations.map(x => x.section_or_tag))})
                    </span>
                  </li>
                ))}
              </ul>
              {brief.summary_verification && (
                <p style={{ fontSize: 11.5, marginTop: 6, color: brief.summary_verification.passed ? 'var(--green, #2e7d32)' : 'var(--text3)' }}>
                  {brief.summary_verification.passed
                    ? `✓ Checked: all ${brief.summary_verification.citations_total} sources exist and every number matches them.`
                    : 'Claims that failed the check are hidden.'}
                </p>
              )}
            </>
          )}

          {brief.trends.length > 0 && (
            <>
              <div style={heading}>Five-year trend</div>
              <div style={{ overflowX: 'auto' }}>
                <table style={{ borderCollapse: 'collapse', width: '100%', minWidth: 640 }}>
                  <thead>
                    <tr>
                      {['Fiscal year', 'Revenue', 'Growth', 'Gross margin', 'Operating margin', 'Net income', 'Operating cash flow', 'Liabilities / equity'].map(h => (
                        <th key={h} style={{ ...cell, fontFamily: 'var(--sans)', color: 'var(--text3)', fontWeight: 600 }}>{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {brief.trends.map(r => (
                      <tr key={r.fiscal_year}>
                        <td style={cell}>{r.fiscal_year}</td>
                        <td style={cell} title={r.revenue_source ? `${r.revenue_source.accession} ${r.revenue_source.locator}` : ''}>{money(r.revenue)}</td>
                        <td style={{ ...cell, color: (r.revenue_growth_pct ?? 0) < 0 ? 'var(--red)' : 'var(--text)' }}>{pct(r.revenue_growth_pct, false)}</td>
                        <td style={cell}>{pct(r.gross_margin)}</td>
                        <td style={cell}>{pct(r.operating_margin)}</td>
                        <td style={cell}>{money(r.net_income)}</td>
                        <td style={cell}>{money(r.operating_cash_flow)}</td>
                        <td style={cell}>{r.liabilities_to_equity === null ? '—' : r.liabilities_to_equity.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}

          {(brief.quarters.length > 0 || brief.size_rank) && (
            <div style={{ display: 'flex', gap: 32, flexWrap: 'wrap' }}>
              {brief.quarters.length > 0 && (
                <div>
                  <div style={heading}>Recent quarters (revenue)</div>
                  {brief.quarters.map(q => (
                    <div key={q.period_end} style={{ fontSize: 12.5 }}>Quarter ending {q.period_end}: <strong>{money(q.value)}</strong></div>
                  ))}
                </div>
              )}
              {brief.size_rank && (
                <div>
                  <div style={heading}>Size</div>
                  <div style={{ fontSize: 12.5 }}>
                    Revenue rank <strong>{brief.size_rank.position}</strong> of {brief.size_rank.total} ({brief.size_rank.period})
                  </div>
                  <div style={{ fontSize: 11, color: 'var(--text3)', maxWidth: 320 }}>{brief.size_rank.note}</div>
                </div>
              )}
            </div>
          )}

          {brief.risk_changes && (
            <>
              <div style={heading}>Risk factors, fiscal {brief.risk_changes.from_year} to {brief.risk_changes.to_year}</div>
              <p style={{ fontSize: 12.5, color: 'var(--text2)' }}>
                {brief.risk_changes.added.length} added · {brief.risk_changes.removed.length} removed ·{' '}
                {brief.risk_changes.reworded.length} reworded · {brief.risk_changes.unchanged_count} unchanged
              </p>
              <ul style={{ margin: '6px 0 0', paddingLeft: 18 }}>
                {brief.risk_changes.added.map(h => <li key={h.locator} style={{ fontSize: 12.5 }}><span style={{ color: 'var(--green)' }}>Added:</span> {h.heading}</li>)}
                {brief.risk_changes.removed.map(h => <li key={h.locator} style={{ fontSize: 12.5 }}><span style={{ color: 'var(--red)' }}>Removed:</span> {h.heading}</li>)}
              </ul>
            </>
          )}

          {Object.keys(brief.section_changes).length > 0 && (
            <>
              <div style={heading}>How much the wording changed</div>
              {Object.entries(brief.section_changes).map(([section, change]) => (
                <div key={section} style={{ fontSize: 12.5, marginBottom: 4 }}>
                  <strong>{section === 'risk_factors' ? 'Risk factors' : "Management's discussion"}</strong>: {(change.change_score * 100).toFixed(0)}% from
                  fiscal {change.from_year} to {change.to_year}. Rising terms: <span style={{ fontFamily: 'var(--mono)', fontSize: 11.5 }}>{change.rising_terms.slice(0, 8).join(', ')}</span>
                </div>
              ))}
            </>
          )}

          {brief.tone && (
            <>
              <div style={heading}>Tone of the management discussion (words per thousand)</div>
              <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap', fontSize: 12.5 }}>
                {Object.entries(brief.tone.latest.per_thousand).map(([category, value]) => (
                  <span key={category}>{category.replace('_', ' ')}: <strong>{value}</strong>
                    {brief.tone?.previous && <span style={{ color: 'var(--text3)' }}> (was {brief.tone.previous.per_thousand[category]})</span>}
                  </span>
                ))}
              </div>
            </>
          )}

          {brief.events.length > 0 && (
            <>
              <div style={heading}>Recent events (8-K)</div>
              <ul style={{ margin: 0, paddingLeft: 18 }}>
                {brief.events.map(e => (
                  <li key={e.accession} style={{ fontSize: 12.5 }}>
                    <a href={e.url} target="_blank" rel="noreferrer" style={{ color: 'var(--accent)', fontFamily: 'var(--mono)' }}>{e.date}</a>{' '}
                    {e.items.map(i => i.description).join('; ') || 'Filing'}
                  </li>
                ))}
              </ul>
            </>
          )}

          {brief.insiders && (
            <>
              <div style={heading}>Insider filings (Form 4)</div>
              <p style={{ fontSize: 12.5 }}>
                {brief.insiders.filings_last_90_days} in the last 90 days, {brief.insiders.filings_last_365_days} in the last year.
                {brief.insiders.parsed > 0 && ` Of the latest ${brief.insiders.parsed} read: ${brief.insiders.shares_bought.toLocaleString()} shares bought and ${brief.insiders.shares_sold.toLocaleString()} sold on the open market.`}
              </p>
            </>
          )}

          {brief.notes.length > 0 && (
            <>
              <div style={heading}>Notes</div>
              <ul style={{ margin: 0, paddingLeft: 18 }}>
                {brief.notes.map(n => <li key={n} style={{ fontSize: 12, color: 'var(--text3)' }}>{n}</li>)}
              </ul>
            </>
          )}
          <p style={{ fontSize: 11, color: 'var(--text3)', marginTop: 14 }}>Source: SEC EDGAR filings and XBRL data. Research support, not investment advice.</p>
        </div>
      )}
    </section>
  )
}
