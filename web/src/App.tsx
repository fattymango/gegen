import { useCallback, useEffect, useRef, useState, type CSSProperties } from 'react'
import { api, clock, EVENT_KINDS, importMatch, SHARE, type Calibration, type Match, type MatchEvent, type MatchSummary, type Player } from './api'
import { L, LineupPitch, playerLabel, setPitch, teamVar } from './Pitch'
import PlayerModal from './PlayerModal'
import CalibrationDialog from './CalibrationDialog'
import PitchCheckDialog from './PitchCheckDialog'
import ShotsPanel from './ShotsPanel'
import EventsPanel from './EventsPanel'
import Momentum from './Momentum'
import VideoPlayer from './VideoPlayer'
import Compare from './Compare'
import BallLabel from './BallLabel'
import PitchLabel from './PitchLabel'
import FrameLabel from './FrameLabel'
import Uploads, { ProcessingBadge } from './Uploads'

const route = () => Number(location.hash.match(/^#\/match\/(\d+)/)?.[1]) || null
export default function App() {
  const [matchId, setMatchId] = useState(route)
  const [labelling, setLabelling] = useState(location.hash.startsWith('#/label'))
  const [pitches, setPitches] = useState(location.hash.startsWith('#/pitches'))
  const [frames, setFrames] = useState(location.hash.startsWith('#/frames'))
  const [title, setTitle] = useState('')
  useEffect(() => {
    const on = () => { setMatchId(route()); setLabelling(location.hash.startsWith('#/label')); setPitches(location.hash.startsWith('#/pitches')); setFrames(location.hash.startsWith('#/frames')) }
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])
  useEffect(() => { document.title = matchId && title ? `${title} · Gegen` : 'Gegen · match analysis' }, [matchId, title])
  return (
    <>
      <header className="topbar">
        <a className="brand" href="#/"><img className="mark" src="/favicon.svg" alt="" />Gegen</a>
        <nav className="appnav" aria-label="Main">
          <a href="#/" aria-current={!labelling && !pitches && !frames ? 'page' : undefined}>Matches</a>
        </nav>
        <span className="spacer" />
        {!SHARE && <ProcessingBadge />}
        {!SHARE && <details className="menu">
          <summary aria-current={labelling || pitches || frames ? 'page' : undefined}>Labelling tools</summary>
          <div onClick={e => ((e.currentTarget.parentElement as HTMLDetailsElement).open = false)}>
            <a href="#/label">Label the ball</a><a href="#/pitches">Label pitches</a><a href="#/frames">Label pitch frames</a>
          </div>
        </details>}
        {/* the share site sends it through /go/github so its log counts the clicks (gegen-visitors) */}
        <a className="gh-link" href={SHARE ? '/go/github' : 'https://github.com/fattymango/gegen'} target="_blank" rel="noopener"
           title="Gegen is free and open source: a star helps others find it">
          <svg viewBox="0 0 16 16" width="20" height="20" aria-hidden fill="currentColor"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z" /></svg>
          <span>Star us on GitHub</span><span aria-hidden>★</span>
        </a>
      </header>
      <main>{frames ? <FrameLabel /> : pitches ? <PitchLabel /> : labelling ? <BallLabel /> : matchId ? <MatchPage id={matchId} onTitle={setTitle} /> : <MatchList />}</main>
    </>
  )
}

/** Add a match exported from another Gegen (a .gegen file), then open it. */
function ImportMatch() {
  const input = useRef<HTMLInputElement>(null)
  const [state, setState] = useState<{ f: number; abort: () => void } | null>(null)
  const [error, setError] = useState('')
  const pick = async (f: File | undefined) => {
    if (!f) return
    if (!/\.gegen$/i.test(f.name)) { setError(`${f.name} isn't a Gegen match file (.gegen).`); return }
    setError('')
    const up = importMatch(f, x => setState(s => s && { ...s, f: x }))
    setState({ f: 0, abort: up.abort })
    try { location.hash = `#/match/${await up.done}` } catch (e) { setError(String((e as Error).message ?? e)) } finally { setState(null) }
  }
  return (
    <div className="import-match">
      <input ref={input} type="file" accept=".gegen" hidden onChange={e => { pick(e.target.files?.[0]); e.target.value = '' }} />
      {state
        ? <span className="muted small" role="status">{state.f < 1 ? `Sending… ${Math.round(state.f * 100)}%` : 'Unpacking…'} <button className="linkish" onClick={state.abort}>Cancel</button></span>
        : <button className="ghost" onClick={() => input.current?.click()} title="Add a match exported from another Gegen (.gegen file)">Import match</button>}
      {error && <p className="error small" role="alert">{error}</p>}
    </div>
  )
}

function MatchList() {
  const [list, setList] = useState<MatchSummary[] | null>(null)
  const [error, setError] = useState('')
  const load = () => api.matches().then(setList).catch(e => setError(String(e)))
  useEffect(() => { load() }, [])
  if (error) return <p className="error">Could not load matches: {error}</p>
  if (!list) return <p className="muted">Loading…</p>
  return (
    <>
      <div className="page-head">
        <div><h1>Matches</h1><p className="muted small" style={{ margin: '4px 0 0' }}>{list.length} analysed</p></div>
        {!SHARE && <ImportMatch />}
      </div>
      {!SHARE && <Uploads onReady={load} />}
      <div className="card">
        {!list.length ? <p className="empty">No matches yet. Import one with <code>python -m gegen.db import runs/NAME</code>.</p> : (
          <table className="match-table">
            <thead><tr><th style={{ width: 130 }}>Date</th><th>Match</th><th style={{ width: 140 }}>Analysed</th>{!SHARE && <th style={{ width: 150 }}>Shot review</th>}{!SHARE && <th style={{ width: 170 }}>Export</th>}</tr></thead>
            <tbody>
              {list.map(m => (
                <tr key={m.id} onClick={() => (location.hash = `#/match/${m.id}`)}>
                  <td className="ink-2 num">{m.played_on ?? '—'}</td>
                  <td>
                    <a href={`#/match/${m.id}`} className="fixture" style={{ textDecoration: 'none' }} onClick={e => e.stopPropagation()}
                       aria-label={`${m.teams[0].name} ${m.teams[0].goals}, ${m.teams[1].name} ${m.teams[1].goals}`}>
                      <span className="home">{m.teams[0].name}<i className="kit" style={{ background: m.teams[0].color }} /></span>
                      <span className="score num">{m.teams[0].goals} – {m.teams[1].goals}</span>
                      <span className="away"><i className="kit" style={{ background: m.teams[1].color }} />{m.teams[1].name}</span>
                    </a>
                    <div className="match-title small muted">{m.title}</div>
                  </td>
                  <td className="ink-2">{Math.round(m.duration_min)} min</td>
                  {!SHARE && <td>{m.to_review ? <span className="review-badge">{m.to_review} to review</span> : <span className="muted small">done</span>}</td>}
                  {!SHARE && <td className="small" onClick={e => e.stopPropagation()}>
                    <a href={api.exportMatch(m.id, true)} download title="One compressed .gegen file with everything, original video included">With video</a>
                    <span className="muted"> · </span>
                    <a href={api.exportMatch(m.id, false)} download title="The same without the original video: much smaller">without</a>
                  </td>}
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </>
  )
}

const TEAM_ROWS: [string, string, string?, boolean?, boolean?][] = [   // key, label, unit, approx, lower is better
  ['possession_pct', 'Possession', '%'], ['shots', 'Shots'], ['shots_on_target', 'Shots on target'],
  ['passes', 'Passes completed'], ['pass_completion_pct', 'Pass accuracy', '%'], ['final_third_entries', 'Passes into final third'],
  ['passes_into_box', 'Passes into the box'], ['progressive_passes', 'Progressive passes'], ['turnovers', 'Ball lost', '', false, true],
  ['pressures', 'Pressures', '', true],
]
const KEY_STATS = ['possession_pct', 'shots', 'shots_on_target', 'passes', 'pass_completion_pct', 'passes_into_box', 'progressive_passes', 'turnovers']

// each team on its own pitch attacks left to right: mirror the team whose keeper sits on the right
const flipsOf = (m: Match) => [0, 1].map(side => {
  const ps = m.players.filter(p => p.side === side), gk = ps.find(p => p.role === 10)
  return (gk ? gk.x : ps.reduce((a, p) => a + p.x, 0) / Math.max(ps.length, 1)) > L / 2
})

/** A kit colour brightened to read on the dark page, plus the text colour that sits on it. Greys stay grey. */
function kitShade(hex: string): { c: string; on: string; h: number | null } {
  const n = parseInt(hex.replace('#', ''), 16)
  const [r, g, b] = [(n >> 16) & 255, (n >> 8) & 255, n & 255].map(v => v / 255)
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b), l = (mx + mn) / 2, d = mx - mn
  const s = d === 0 ? 0 : d / (1 - Math.abs(2 * l - 1))
  if (s < 0.18) return l > 0.6 ? { c: '#e6e8eb', on: '#111316', h: null } : { c: '#8b95a3', on: '#111316', h: null }
  const h = 60 * (mx === r ? ((g - b) / d + 6) % 6 : mx === g ? (b - r) / d + 2 : (r - g) / d + 4)
  const S = Math.max(s, 0.6), Lt = 0.58, C = (1 - Math.abs(2 * Lt - 1)) * S, X = C * (1 - Math.abs((h / 60) % 2 - 1)), m0 = Lt - C / 2
  const [R, G, B] = h < 60 ? [C, X, 0] : h < 120 ? [X, C, 0] : h < 180 ? [0, C, X] : h < 240 ? [0, X, C] : h < 300 ? [X, 0, C] : [C, 0, X]
  const rgb = [R, G, B].map(v => Math.round((v + m0) * 255))
  const lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
  return { c: `#${rgb.map(v => v.toString(16).padStart(2, '0')).join('')}`, on: lum > 140 ? '#1a1402' : '#ffffff', h }
}
/** CSS variables for the two teams; falls back to the default pair when the kits would look alike. */
function teamColours(m: Match): CSSProperties {
  const [a, b] = m.teams.map(t => kitShade(t.color))
  const hueGap = a.h === null || b.h === null ? null : Math.min(Math.abs(a.h - b.h), 360 - Math.abs(a.h - b.h))
  if ((hueGap !== null && hueGap < 35) || (a.h === null && b.h === null && a.c === b.c)) return {}
  return { '--team-0': a.c, '--team-1': b.c, '--on-team-0': a.on, '--on-team-1': b.on } as CSSProperties
}

// 'Team A' -> 'TA', 'Woodside FC' -> 'WF'
const initials = (name: string) => name.trim().split(/\s+/).slice(0, 2).map(w => w[0]?.toUpperCase()).join('')

const Ball = ({ size = 13 }: { size?: number }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden><circle cx="12" cy="12" r="9.5" fill="none" stroke="currentColor" strokeWidth="1.8" /><path d="M12 7.2l4 2.9-1.5 4.7h-5L8 10.1z" fill="currentColor" /></svg>
)
const Chevron = () => <svg className="i" viewBox="0 0 16 16" aria-hidden><path d="M6 3l5 5-5 5" /></svg>
const Crest = ({ side, name }: { side: number; name: string }) => (
  <span className="crest" aria-hidden>
    <svg viewBox="0 0 64 64"><path d="M32 3l25 8v19c0 15-11 26-25 31C18 56 7 45 7 30V11z" fill={teamVar(side)} /><path d="M32 3l25 8v19c0 15-11 26-25 31z" fill="rgba(0,0,0,.14)" /></svg>
    <b style={{ color: `var(--on-team-${side})` }}>{initials(name)}</b>
  </span>
)

function StatRows({ m, keys }: { m: Match; keys?: string[] }) {
  return <>{TEAM_ROWS.filter(([k]) => k in m.teams[0].stats && (!keys || keys.includes(k))).map(([k, label, unit = '', approx, low]) => {
    const a = Number(m.teams[0].stats[k] ?? 0), b = Number(m.teams[1].stats[k] ?? 0), top = Math.max(a, b) || 1
    const aw = low ? a < b : a > b, bw = low ? b < a : b > a
    return (
      <div key={k} className="stat">
        <div className="stat-row">
          <span className={`v num ${aw ? 'win' : ''}`} style={aw ? { background: teamVar(0), color: 'var(--on-team-0)' } : undefined}>{a}{unit}</span>
          <span className="lbl">{label}{approx && <span className="approx"> (approx.)</span>}</span>
          <span className={`v num ${bw ? 'win' : ''}`} style={bw ? { background: teamVar(1), color: 'var(--on-team-1)' } : undefined}>{b}{unit}</span>
        </div>
        <div className="stat-bars" aria-hidden>
          <div><i style={{ width: `${(100 * a) / top}%`, background: teamVar(0), opacity: aw ? 1 : 0.35 }} /></div>
          <div><i style={{ width: `${(100 * b) / top}%`, background: teamVar(1), opacity: bw ? 1 : 0.35 }} /></div>
        </div>
      </div>
    )
  })}</>
}

type Tab = 'overview' | 'stats' | 'lineups' | 'shots' | 'events'

function MatchPage({ id, onTitle }: { id: number; onTitle: (t: string) => void }) {
  const [m, setM] = useState<Match | null>(null)
  const [error, setError] = useState('')
  const [picked, setPicked] = useState<Player | null>(null)
  const [calib, setCalib] = useState<Calibration | null>(null)
  const [calibOpen, setCalibOpen] = useState(false)
  const [checkOpen, setCheckOpen] = useState(false)
  useEffect(() => { if (!SHARE) api.calibration(id).then(setCalib).catch(() => {}) }, [id, calibOpen])
  useEffect(() => {   // while the pitch is being mapped in the background, refresh the match when it's done
    if (calib?.status !== 'running') return
    const t = window.setInterval(() => api.calibration(id).then(c => {
      setCalib(c)
      if (c.status !== 'running') api.match(id).then(setM).catch(() => {})
    }).catch(() => {}), 10000)
    return () => window.clearInterval(t)
  }, [calib?.status, id])
  const [media, setMedia] = useState('annotated')
  const [tab, setTab] = useState<Tab>('overview')
  const [view, setView] = useState(2)
  const video = useRef<HTMLVideoElement>(null)
  const [events, setEvents] = useState<MatchEvent[]>([])   // the kinds the app names (not touch noise)
  const reloadEvents = useCallback(() => api.events(id).then(es => setEvents(es.filter(e => e.kind in EVENT_KINDS))).catch(() => setEvents([])), [id])
  useEffect(() => { reloadEvents() }, [reloadEvents])
  useEffect(() => {
    api.match(id).then(x => { setM(x); onTitle(x.title); setMedia(x.media.includes('review') ? 'review' : x.media.includes('annotated') ? 'annotated' : x.media[0] ?? '') })
      .catch(e => setError(String(e)))
  }, [id, onTitle])
  if (error) return <p className="error">Could not load match: {error}</p>
  if (!m) return <p className="muted">Loading…</p>

  setPitch(m.pitch ?? [105, 68])   // before any pitch below is drawn
  const reload = () => api.match(id).then(setM).catch(e => setError(String(e)))
  const flips = flipsOf(m)
  const toReview = m.shots.filter(s => s.review === null).length
  const shots = m.shots.filter(s => s.review !== 'rejected')
  const onTarget = shots.filter(s => s.outcome === 'goal' || s.outcome === 'saved').length
  const watch = (t: number) => {
    const v = video.current
    if (!v) return
    v.currentTime = Math.max(0, t - 5)   // a few seconds of build-up
    v.play()
    v.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
  }
  const saved = (p: Player) => {
    setM({ ...m, players: m.players.map(x => x.id === p.id ? { ...x, ...p, stats: x.stats } : x) })
    setPicked(null)
  }
  const goals = [0, 1].map(side => shots.filter(s => s.side === side && s.outcome === 'goal'))
  const TABS: [Tab, string, number?][] = [['overview', 'Overview'], ['stats', 'Stats'], ['lineups', 'Lineups', m.players.length], ...(SHARE ? [] : [['shots', 'Shot review', toReview || undefined] as [Tab, string, number?], ['events', 'Events'] as [Tab, string]])]

  return (
    <div className="match" style={teamColours(m)}>
      <section className="hero" aria-label="Result">
        <div className="crumbs"><a href="#/">Matches</a><Chevron /><b>{m.title}</b></div>
        <div className="scoreline">
          {m.teams.map(t => (
            <div key={t.side} className={`team ${t.side ? 'away' : ''}`} style={{ gridColumn: t.side ? 3 : 1, gridRow: 1 }}>
              <Crest side={t.side} name={t.name} />
              <div>
                <div className="name">{t.name}</div>
                <div className="scorers num">
                  {goals[t.side].length ? goals[t.side].map(g => (
                    <button key={g.id} className="linkish" onClick={() => watch(g.t)} title="Watch the goal"><Ball />{clock(g.t)}</button>
                  )) : <span className="muted">No goals</span>}
                </div>
              </div>
            </div>
          ))}
          <div className="mid" style={{ gridColumn: 2, gridRow: 1 }}>
            <div className="big num" aria-label={`Score ${goals[0].length} – ${goals[1].length}`}>
              <span className={goals[0].length < goals[1].length ? 'lo' : ''}>{String(m.teams[0].stats.goals ?? 0)}</span>
              <span className="dash">–</span>
              <span className={goals[1].length < goals[0].length ? 'lo' : ''}>{String(m.teams[1].stats.goals ?? 0)}</span>
            </div>
            <div className="chips"><span className="chip-s num">{m.duration_min < 1 ? `${Math.round(m.duration_min * 60)} s` : `${Math.round(m.duration_min)} min`} analysed</span></div>
          </div>
        </div>
        <div className="meta">
          {m.played_on && <span><svg className="i" viewBox="0 0 16 16" aria-hidden><rect x="2" y="3" width="12" height="11" rx="2" /><path d="M2 7h12M5 1.5v3M11 1.5v3" /></svg>{m.played_on}</span>}
          <span><svg className="i" viewBox="0 0 16 16" aria-hidden><rect x="1.5" y="3.5" width="13" height="9" rx="1" /><path d="M8 3.5v9" /><circle cx="8" cy="8" r="1.8" /></svg>
            {Math.round(m.pitch?.[0] ?? 105)} × {Math.round(m.pitch?.[1] ?? 68)} m pitch{SHARE ? '' : ' · '}
            {!SHARE && <button className="linkish" onClick={() => calib?.status === 'missing' ? setCalibOpen(true) : setCheckOpen(true)}>Pitch map</button>}</span>
          {m.camera && <span><svg className="i" viewBox="0 0 16 16" aria-hidden><rect x="1.5" y="4" width="9" height="8" rx="1.5" /><path d="M10.5 7l4-2v6l-4-2" /></svg>Camera about {m.camera.height} m high</span>}
          <span>Download <a href={api.report(m.id, 'pdf')} download>PDF</a> · <a href={api.report(m.id, 'xlsx')} download>Excel</a></span>
          {!SHARE && <span title="One compressed file with everything about this match, for Import match on another Gegen">Export match <a href={api.exportMatch(m.id, true)} download>with video</a> · <a href={api.exportMatch(m.id, false)} download>without video</a></span>}
        </div>
        <nav className="pagetabs" role="tablist" aria-label="Match sections">
          {TABS.map(([k, label, n]) => (
            <button key={k} role="tab" aria-selected={tab === k} onClick={() => setTab(k)}>{label}{n !== undefined && <span className="count">{n}</span>}</button>
          ))}
        </nav>
      </section>

      {calib && calib.status !== 'ok' && (
        <div className={`calib-callout ${calib.status}`} role="status">
          {calib.status === 'running' ? <><b>Mapping the pitch…</b> the match updates when it's done.</>
            : <><b>{calib.status === 'missing' ? 'This match needs a pitch map.' : `The pitch is lost for ${Math.round(calib.lost_share * 100)}% of this match.`}</b>{' '}
                Show Gegen where the pitch is by matching 4 spots on a video frame (about 2 minutes).</>}
          <button className={calib.status === 'running' ? '' : 'primary'} onClick={() => setCalibOpen(true)}>{calib.status === 'running' ? 'Details' : 'Set pitch points'}</button>
        </div>
      )}
      {m.camera && m.camera.level !== 'good' && (
        <p className="warn camera-warn" role="status">
          <b>{m.camera.level === 'low' ? 'Filmed too low or too far away: far-side positions and the ball are unreliable.' : 'Camera could be higher or closer: far-side positions are less accurate.'}</b>{' '}
          Gegen thinks the camera was about {m.camera.height} m high and {m.camera.behind} m behind the touchline.
          Next time, film from 6 m or higher, a few metres behind the touchline on the halfway line.
        </p>
      )}

      <div className={`match-grid ${tab === 'shots' || tab === 'events' ? 'review' : ''}`}>
        <div className="col-main">
          {m.media.length > 0 && (
            <section className="card" aria-label="Video">
              <div className="card-head"><h2>Match video</h2><span className="sub keys">Space play · ←/→ 5 s · ,/. frame{SHARE ? '' : ' · S shot · G goal'} · F full screen</span></div>
              <div className="video-wrap">
                <VideoPlayer match={m} media={media} setMedia={setMedia} video={video} onChanged={reload} onPick={setPicked} events={events} />
              </div>
            </section>
          )}

          {tab === 'overview' && <>
            <section className="card">
              <div className="card-head"><h2>Match momentum</h2><span className="sub">Completed passes per 30 seconds · click to watch</span>
                <span className="legend head-right">{m.teams.map(t => <span key={t.side}><i className="swatch" style={{ background: teamVar(t.side) }} />{t.name}</span>)}</span></div>
              <div className="card-body"><Momentum match={m} onWatch={watch} /></div>
            </section>
            <section className="card">
              <div className="card-head"><h2>Average positions</h2><span className="sub">Where each player spent the match · click a player</span>
                <div className="seg head-right" role="tablist" aria-label="Team">
                  {[...m.teams.map(t => t.name), 'Both'].map((label, i) => (
                    <button key={label} role="tab" aria-selected={view === i} onClick={() => setView(i)}>{label}</button>
                  ))}
                </div></div>
              <div className="card-body"><LineupPitch players={m.players} teams={m.teams} flips={flips} view={view} onPick={setPicked} /></div>
            </section>
          </>}

          {tab === 'stats' && (
            <section className="card">
              <div className="card-head"><h2>Team stats</h2><span className="sub">From video analysis; shot numbers follow your shot review</span></div>
              <div className="stat-legend">{m.teams.map(t => <span key={t.side}><i className="swatch" style={{ background: teamVar(t.side) }} />{t.name}</span>)}</div>
              <StatRows m={m} />
              <div className="card-body"><Compare m={m} /></div>
            </section>
          )}

          {tab === 'lineups' && (
            <section className="card">
              <div className="card-head"><h2>Lineups</h2><span className="sub">Click a player for stats and maps{SHARE ? '' : ' · add names in the player card'}</span>
                <div className="seg head-right" role="tablist" aria-label="Team">
                  {[...m.teams.map(t => t.name), 'Both'].map((label, i) => (
                    <button key={label} role="tab" aria-selected={view === i} onClick={() => setView(i)}>{label}</button>
                  ))}
                </div></div>
              <div className="card-body">
                <LineupPitch players={m.players} teams={m.teams} flips={flips} view={view} onPick={setPicked} />
                <div className="squads">
                  {m.teams.map(t => (
                    <div key={t.side} className="squad">
                      <h3><i className="swatch" style={{ background: teamVar(t.side) }} />{t.name}</h3>
                      <table>
                        <thead><tr><th style={{ width: 30 }}>#</th><th>Player</th><th>Passes</th><th>Shots</th><th>km</th></tr></thead>
                        <tbody>
                          {m.players.filter(p => p.side === t.side).sort((a, b) => (a.role === 10 ? -1 : b.role === 10 ? 1 : (flips[t.side] ? b.x - a.x : a.x - b.x)))
                            .map(p => (
                              <tr key={p.id} onClick={() => setPicked(p)} tabIndex={0} onKeyDown={e => e.key === 'Enter' && setPicked(p)}
                                  aria-label={`Open ${playerLabel(p)}`}>
                                <td><span className="shirt" style={{ background: teamVar(t.side), color: `var(--on-team-${t.side})` }}>{p.number ?? '–'}</span></td>
                                <td className="who">{p.name ?? <span className="ink-2">Unnamed</span>}<span className="pos">{p.position}</span></td>
                                <td>{p.stats.passes}/{p.stats.passes_attempted}</td>
                                <td>{p.stats.shots}</td>
                                <td>{p.stats.distance_km.toFixed(1)}</td>
                              </tr>
                            ))}
                        </tbody>
                      </table>
                    </div>
                  ))}
                </div>
              </div>
            </section>
          )}
        </div>

        <div className="col-side">
          {tab === 'shots' ? (
            <section className="card"><ShotsPanel match={m} onChanged={reload} onWatch={watch} videoTime={() => video.current?.currentTime ?? null} /></section>
          ) : tab === 'events' ? (
            <section className="card"><EventsPanel match={m} events={events} onChanged={reloadEvents} onWatch={watch} videoTime={() => video.current?.currentTime ?? null} /></section>
          ) : <>
            {tab !== 'stats' && (
              <section className="card">
                <div className="card-head"><h2>Key stats</h2><button className="linkish head-right act" onClick={() => setTab('stats')}>All stats<Chevron /></button></div>
                <div className="stat-legend">{m.teams.map(t => <span key={t.side}><i className="swatch" style={{ background: teamVar(t.side) }} />{t.name}</span>)}</div>
                <StatRows m={m} keys={KEY_STATS} />
              </section>
            )}
            <section className="card">
              <div className="card-head"><h2>Shots</h2><span className="sub num">{shots.length} · {onTarget} on target</span>
                {!SHARE && <button className="linkish head-right act" onClick={() => setTab('shots')}>Review<Chevron /></button>}</div>
              {!shots.length ? <p className="empty">No shots yet.{SHARE ? '' : ' Press S while watching to add one.'}</p> : (
                <ul className="shot-list">
                  {shots.map(s => (
                    <li key={s.id}><button onClick={() => watch(s.t)} aria-label={`Watch ${s.outcome} by ${m.teams[s.side].name} at ${clock(s.t)}`}>
                      <span className="t num">{clock(s.t)}</span>
                      <span className="badge" style={{ background: teamVar(s.side), color: `var(--on-team-${s.side})` }}>{initials(m.teams[s.side].name)}</span>
                      <span className="who">{m.teams[s.side].name}</span>
                      <span className={`out ${s.outcome === 'goal' ? 'goal' : ''}`}>{s.outcome[0].toUpperCase() + s.outcome.slice(1)}</span>
                    </button></li>
                  ))}
                </ul>
              )}
            </section>
          </>}
        </div>
      </div>

      {checkOpen && <PitchCheckDialog match={m} onClose={() => setCheckOpen(false)} onPoints={() => { setCheckOpen(false); setCalibOpen(true) }}
                                      onDone={() => { reload(); api.calibration(id).then(setCalib) }} />}
      {calibOpen && <CalibrationDialog match={m} onClose={() => setCalibOpen(false)} onDone={() => { reload(); api.calibration(id).then(setCalib) }} />}

      {picked && (
        <PlayerModal player={picked} team={m.teams[picked.side]} flip={flips[picked.side]}
                     onClose={() => setPicked(null)} onSaved={saved} onWatch={watch} />
      )}
    </div>
  )
}
