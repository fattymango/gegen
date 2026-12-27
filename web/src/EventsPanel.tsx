import { useState } from 'react'
import { api, clock, EVENT_KINDS, type Match, type MatchEvent } from './api'

type Props = { match: Match; events: MatchEvent[]; onChanged: () => void; onWatch: (t: number) => void; videoTime: () => number | null }

/** Every event Gegen found, shown as found (no review); a wrong one can be relabelled, moved to the other team or deleted. */
export default function EventsPanel({ match: m, events, onChanged, onWatch, videoTime }: Props) {
  const [kind, setKind] = useState('')
  const [adding, setAdding] = useState<{ t: number; kind: string; side: number } | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const run = async (f: () => Promise<unknown>) => {
    setBusy(true); setError('')
    try { await f(); onChanged() } catch (e) { setError(e instanceof Error ? e.message : String(e)) } finally { setBusy(false) }
  }
  const shown = kind ? events.filter(e => e.kind === kind) : events
  const kindSelect = (value: string, set: (k: string) => void, label: string) => (
    <select value={value} onChange={e => set(e.target.value)} aria-label={label} disabled={busy}>
      {Object.entries(EVENT_KINDS).map(([k, name]) => <option key={k} value={k}>{name}</option>)}
    </select>
  )
  const teamSelect = (value: number, set: (s: number) => void, label: string) => (
    <select value={value} onChange={e => set(Number(e.target.value))} aria-label={label} disabled={busy}>
      {m.teams.map(t => <option key={t.side} value={t.side}>{t.name}</option>)}
    </select>
  )

  return (
    <section aria-label="Events">
      <div className="review-bar">
        <label className="small ink-2">Show{' '}
          <select value={kind} onChange={e => setKind(e.target.value)}>
            <option value="">All events · {events.length}</option>
            {Object.entries(EVENT_KINDS).map(([k, name]) => {
              const n = events.filter(e => e.kind === k).length
              return n ? <option key={k} value={k}>{name} · {n}</option> : null
            })}
          </select>
        </label>
        <span className="spacer" />
        <button className="primary" disabled={busy || adding !== null}
                onClick={() => setAdding({ t: Math.round(videoTime() ?? 0), kind: 'pass', side: 0 })}>+ Add event</button>
      </div>
      <div className="hint">Everything Gegen found, marked on the video's progress line. Fix a wrong one here: change what it
        was or which team, or delete it.</div>
      {error && <p className="error small" role="alert" style={{ padding: '8px 16px', margin: 0 }}>{error}</p>}

      {adding && (
        <form className="shot-form" onSubmit={e => { e.preventDefault(); run(async () => { await api.addEvent(m.id, adding); setAdding(null) }) }}>
          <label>Time
            <span className="time">
              <input className="num" value={clock(adding.t)} readOnly size={5} />
              <button type="button" onClick={() => setAdding({ ...adding, t: Math.round(videoTime() ?? adding.t) })}>Use video time</button>
            </span>
          </label>
          <label>Event {kindSelect(adding.kind, k => setAdding({ ...adding, kind: k }), 'Event')}</label>
          <label>Team {teamSelect(adding.side, s => setAdding({ ...adding, side: s }), 'Team')}</label>
          <button className="primary" disabled={busy}>Add event</button>
          <button type="button" className="ghost" onClick={() => setAdding(null)}>Cancel</button>
        </form>
      )}

      <div className="table-scroll">
        <table className="shots-table">
          <thead><tr><th>Time</th><th>Event</th><th>Team</th><th><span className="sr-only">Actions</span></th></tr></thead>
          <tbody>
            {shown.map(e => (
              <tr key={e.id}>
                <td className="num dim">{clock(e.t)}</td>
                <td>{kindSelect(e.kind, k => run(() => api.editEvent(e.id, { kind: k })), `Event at ${clock(e.t)}`)}</td>
                <td><span style={{ display: 'inline-flex', gap: 6, alignItems: 'center' }}>
                  <i className="swatch" style={{ background: `var(--team-${e.side})` }} />
                  {teamSelect(e.side, s => run(() => api.editEvent(e.id, { side: s })), `Team of the event at ${clock(e.t)}`)}</span></td>
                <td>
                  <div className="actions">
                    <button onClick={() => onWatch(e.t + 3)}>▶ Watch</button>
                    <button className="ghost" disabled={busy} title="Move it to where the video is now"
                            onClick={() => { const v = videoTime(); if (v != null) run(() => api.editEvent(e.id, { t: Math.round(v * 10) / 10 })) }}>Set to video time</button>
                    <button className="ghost" aria-label={`Delete event at ${clock(e.t)}`} disabled={busy}
                            onClick={() => run(() => api.deleteEvent(e.id))}>Delete</button>
                  </div>
                </td>
              </tr>
            ))}
            {!shown.length && <tr><td colSpan={4} className="empty">No events.</td></tr>}
          </tbody>
        </table>
      </div>
    </section>
  )
}
