import { useEffect, useMemo, useRef, useState, type RefObject } from 'react'
import { api, clock, PASS_KINDS, TURNOVER_KINDS, src, type Match, type MatchEvent, type Player } from './api'
import { DrawLayer, DrawToolbar, type Drawing } from './Draw'
import { L, PitchBase, teamVar, W } from './Pitch'

// one tracking frame from /api/matches/{id}/tracking: [t, [[id, team, role, x, y, estimated], ...], [ball x, y] | null]
// estimated = 1: the player is off camera and his position is guessed (drawn faded)
type Frame = [number, [number, number, number, number, number, number?][], [number, number] | null]
const CHUNK_S = 60
const TRAIL_S = 2
const BALL_TRAIL_S = 3
const BALL_HOLD_S = 3       // tracker: keep showing the last ball position this long when detection drops out
const POSSESSION_S = 10     // tracker: a pass or turnover says who has the ball for at most this long
const EVENT_SHOW_S = 6      // tracker: how long a shot or goal stays on screen
const PASS_SHOW_S = 1.5
const BOX_DEPTH = 16.5, BOX_HALF_W = 20.16

export type TacticalOptions = {
  mode: 'players' | 'tracker'; refs: boolean; labels: 'numbers' | 'names' | 'none'; trails: boolean; ballTrail: boolean; shape: boolean; lines: boolean; team: 'both' | 0 | 1
}
// everything off by default except numbers, both teams (and, in the player, the video window and drawing)
export const DEFAULT_OPTIONS: TacticalOptions = { mode: 'players', refs: false, labels: 'numbers', trails: false, ballTrail: false, shape: false, lines: false, team: 'both' }

const initials = (pos: string) => pos === 'goalkeeper' ? 'GK' : pos.split(' ').map(w => w[0].toUpperCase()).join('')

/** Convex hull (monotone chain) of [x, y] points. */
function hull(pts: [number, number][]) {
  const p = [...pts].sort((a, b) => a[0] - b[0] || a[1] - b[1])
  if (p.length < 3) return p
  const cross = (o: number[], a: number[], b: number[]) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
  const lower: [number, number][] = [], upper: [number, number][] = []
  for (const q of p) { while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], q) <= 0) lower.pop(); lower.push(q) }
  for (const q of [...p].reverse()) { while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], q) <= 0) upper.pop(); upper.push(q) }
  return [...lower.slice(0, -1), ...upper.slice(0, -1)]
}

const LINK_S = 0.6, LINK_M = 3, LINK_MS = 8   // a dot that ends + a new dot of its team starting this soon and close by...

/** ...are one player the tracker split into pieces: give them one id and fill the gap on the line between, so the dot
 * glides on instead of blinking out and popping back (Lisburn: 40% of dots end this way, a median dot lives 1.5 s). */
export function link(frames: Frame[]): Frame[] {
  type Dot = Frame[1][number]
  const first = new Map<number, number>(), last = new Map<number, number>()   // dot id -> frame index
  frames.forEach((fr, k) => fr[1].forEach(p => { if (!first.has(p[0])) first.set(p[0], k); last.set(p[0], k) }))
  const as = new Map<number, number>(), taken = new Set<number>(), fill = new Map<number, Dot[]>()
  for (const [id, ke] of [...last].sort((a, b) => a[1] - b[1])) {
    const pe = frames[ke][1].find(p => p[0] === id)!, te = frames[ke][0]
    let best: Dot | undefined, kb = 0, bd = Infinity
    for (let k = ke + 1; k < frames.length && frames[k][0] - te <= LINK_S; k++) for (const p of frames[k][1]) {
      if (first.get(p[0]) !== k || taken.has(p[0]) || p[1] !== pe[1]) continue
      const d = Math.hypot(p[3] - pe[3], p[4] - pe[4])
      if (d <= LINK_M + LINK_MS * (frames[k][0] - te) && d < bd) { bd = d; best = p; kb = k }
    }
    if (!best) continue
    taken.add(best[0]); as.set(best[0], as.get(id) ?? id)
    for (let k = ke + 1; k < kb; k++) {
      const f = (frames[k][0] - te) / (frames[kb][0] - te)
      fill.set(k, [...(fill.get(k) ?? []), [id, pe[1], pe[2], pe[3] + (best[3] - pe[3]) * f, pe[4] + (best[4] - pe[4]) * f, pe[5]]])
    }
  }
  return frames.map((fr, k) => [fr[0], [...fr[1], ...(fill.get(k) ?? [])].map(p => as.has(p[0]) ? [as.get(p[0])!, ...p.slice(1)] as Dot : p), fr[2]])
}

const dotScale = () => Math.min(2, Math.max(1, 700 / innerWidth))   // 1 on desktop, ~1.9 on a 375 px phone

/** Index of the last frame at or before t (frames sorted by time). */
function frameAt(frames: Frame[], t: number) {
  let lo = 0, hi = frames.length - 1
  if (hi < 0 || t < frames[0][0]) return -1
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (frames[mid][0] <= t) lo = mid; else hi = mid - 1 }
  return lo
}

export default function TacticalView({ match: m, video, options, onPick, drawing, draw = false }: {
  match: Match; video: RefObject<HTMLVideoElement | null>; options: TacticalOptions; onPick: (p: Player) => void
  drawing: Drawing; draw?: boolean
}) {
  const chunks = useRef(new Map<number, Frame[] | 'loading'>())
  const [nLoaded, setLoaded] = useState(0)   // bump to re-render when a chunk arrives
  const [t, setT] = useState(0)
  const [hover, setHover] = useState<number | null>(null)
  const [error, setError] = useState('')
  // dots and labels are sized in pitch metres: on a phone-width board they'd be a few pixels, so draw them bigger
  const [k, setK] = useState(() => dotScale())
  useEffect(() => { const on = () => setK(dotScale()); addEventListener('resize', on); return () => removeEventListener('resize', on) }, [])

  // follow the video clock every animation frame (timeupdate is only ~4 Hz)
  useEffect(() => {
    let raf = 0
    const loop = () => { const v = video.current; if (v) setT(v.currentTime); raf = requestAnimationFrame(loop) }
    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [video])

  // fetch the minute we're in plus the next one
  const ci = Math.floor(t / CHUNK_S)
  useEffect(() => {
    // the minute on screen first, then its neighbours (the server answers one at a time)
    const load = async () => {
      for (const k of [ci, ci + 1, ci - 1]) {
        if (k < 0 || chunks.current.has(k)) continue
        chunks.current.set(k, 'loading')
        try {
          const r = await fetch(src(`/api/matches/${m.id}/tracking?t0=${k * CHUNK_S}&t1=${(k + 1) * CHUNK_S}`))
          if (!r.ok) throw new Error(`tracking ${r.status}`)
          chunks.current.set(k, (await r.json()).frames)
          setLoaded(x => x + 1)
        } catch (e) { chunks.current.delete(k); setError(String(e)) }
      }
    }
    load()
  }, [ci, m.id])

  // the current minute with its neighbours, so interpolation and trails work across a boundary
  const get = (k: number) => { const c = chunks.current.get(k); return Array.isArray(c) ? c : [] }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const frames = useMemo(() => link([...get(ci - 1), ...get(ci), ...get(ci + 1)]), [ci, nLoaded, m.id])

  const [events, setEvents] = useState<MatchEvent[]>([])
  useEffect(() => { if (options.mode === 'tracker' && !events.length) api.events(m.id).then(setEvents).catch(e => setError(String(e))) },
    [options.mode, m.id, events.length])

  const who = useMemo(() => new Map(m.players.map(p => [`${p.side}:${p.role}`, p])), [m.players])
  const i = frameAt(frames, t)
  const drawLayer = <DrawLayer d={drawing} t={t} active={draw} onStart={() => video.current?.pause()} />
  const seekTo = (to: number) => { const v = video.current; if (v) { v.pause(); v.currentTime = to } }
  const loaded = Array.isArray(chunks.current.get(ci))
  if (i < 0) return <div className="tactical-msg">{error || (loaded
    ? 'The pitch isn’t mapped at this moment of the video yet; play on or skip ahead.'
    : 'Loading tracking… (the first time for a match takes a few seconds)')}</div>

  // linear interpolation to the next frame, matched by track id: smooth movement at any frame rate
  const a = frames[i], b = frames[Math.min(i + 1, frames.length - 1)]
  const f = b[0] > a[0] ? Math.min(1, Math.max(0, (t - a[0]) / (b[0] - a[0]))) : 0
  const next = new Map(b[1].map(p => [p[0], p]))
  const shown = (team: number) => options.team === 'both' || options.team === team
  // team -1: referees and people the tracker could not put in a team
  const players = a[1].filter(p => p[1] < 0 ? options.team === 'both' && options.refs : shown(p[1])).map(p => {
    const q = next.get(p[0])
    return { id: p[0], team: p[1], role: p[2], x: q ? p[3] + (q[3] - p[3]) * f : p[3], y: q ? p[4] + (q[4] - p[4]) * f : p[4], est: p[5] === 1 }
  })
  const ball = a[2] && b[2] ? [a[2][0] + (b[2][0] - a[2][0]) * f, a[2][1] + (b[2][1] - a[2][1]) * f] : a[2]

  const since = (s: number) => frames.slice(Math.max(0, frameAt(frames, t - s)), i + 1)
  const trails = options.trails ? (() => {
    const by = new Map<number, [number, number][]>()
    for (const fr of since(TRAIL_S)) for (const p of fr[1]) if (p[1] >= 0 && shown(p[1])) by.set(p[0], [...(by.get(p[0]) ?? []), [p[3], p[4]]])
    return by
  })() : null
  const ballTrail = options.ballTrail ? since(BALL_TRAIL_S).filter(fr => fr[2]).map(fr => fr[2]!) : []

  const outfield = (team: number) => players.filter(p => p.team === team && p.role >= 0 && p.role !== 10)
  const keeperX = (team: number) => players.find(p => p.team === team && p.role === 10)?.x

  if (options.mode === 'tracker') {
    // last known ball (detection drops out often), possession from the latest pass / turnover
    let lastBall: [number, number] | null = null, ballAge = 0
    for (let k = i; k >= 0 && t - frames[k][0] <= BALL_HOLD_S; k--) if (frames[k][2]) { lastBall = frames[k][2]; ballAge = t - frames[k][0]; break }
    const bxy = ball ?? lastBall
    let lo = 0, hi = events.length - 1, ev = -1
    while (lo <= hi) { const mid = (lo + hi) >> 1; if (events[mid].t <= t) { ev = mid; lo = mid + 1 } else hi = mid - 1 }
    let owner: number | null = null
    for (let k = ev; k >= 0 && t - events[k].t <= POSSESSION_S; k--) {
      const e = events[k]
      if (PASS_KINDS.includes(e.kind)) { owner = e.side; break }
      if (TURNOVER_KINDS.includes(e.kind)) { owner = 1 - e.side; break }
    }
    const kx = (team: number) => {   // which goal a team defends: its keeper, else its average x
      const gk = players.find(p => p.team === team && p.role === 10)
      const ps = players.filter(p => p.team === team)
      return gk ? gk.x : ps.length ? ps.reduce((a, p) => a + p.x, 0) / ps.length : (team === 0 ? 0 : L)
    }
    const attacksRight = owner !== null ? kx(owner) < kx(1 - owner) : true
    const gx = attacksRight ? L : 0
    const dx = bxy ? Math.abs(gx - bxy[0]) : 99
    const inBox = !!bxy && dx <= BOX_DEPTH && Math.abs(bxy[1] - W / 2) <= BOX_HALF_W
    const state = owner === null || !bxy ? null : inBox || (dx <= 25 && Math.abs(bxy[1] - W / 2) <= 25) ? 'Dangerous attack' : dx <= 35 ? 'Attack' : 'Ball safe'
    const recent = m.shots.filter(x => x.review !== 'rejected' && x.t <= t && t - x.t <= EVENT_SHOW_S)
    const goal = recent.find(x => x.outcome === 'goal')
    const lastPass = ev >= 0 ? events.slice(Math.max(0, ev - 6), ev + 1).reverse()
      .find(e => PASS_KINDS.includes(e.kind) && t - e.t <= PASS_SHOW_S && e.x0 != null && e.x1 != null) : undefined
    const zoneX = bxy ? (attacksRight ? bxy[0] : 0) : 0, zoneW = bxy ? (attacksRight ? L - bxy[0] : bxy[0]) : 0
    return (
      <div className="tactical tracker">
        <div className="tracker-banner" aria-live="polite">
          {goal ? <span className="goal-banner">GOAL · {m.teams[goal.side].name} · {clock(goal.t)}</span>
            : state && owner !== null ? <><i className="swatch" style={{ background: teamVar(owner) }} /><b>{state}</b><span>{m.teams[owner].name}</span></>
            : <span className="muted">{bxy ? 'Ball in play' : 'Ball not visible'}</span>}
        </div>
        <PitchBase label={`Match tracker: ${goal ? 'goal' : state ?? 'no possession'}`}>
          <defs>
            {[0, 1].flatMap(tm => (['r', 'l'] as const).map(d => (
              <linearGradient key={`${tm}${d}`} id={`zone-${tm}-${d}`} x1={d === 'r' ? 0 : 1} x2={d === 'r' ? 1 : 0}>
                <stop offset="0" style={{ stopColor: teamVar(tm), stopOpacity: 0 }} />
                <stop offset="1" style={{ stopColor: teamVar(tm), stopOpacity: 0.45 }} />
              </linearGradient>
            )))}
          </defs>
          {state && owner !== null && state !== 'Ball safe' && <>
            <rect x={zoneX} y={0} width={zoneW} height={W} fill={`url(#zone-${owner}-${attacksRight ? 'r' : 'l'})`} />
            {state === 'Dangerous attack' && <rect className="danger" x={attacksRight ? L - BOX_DEPTH : 0} y={W / 2 - BOX_HALF_W}
                                                    width={BOX_DEPTH} height={2 * BOX_HALF_W} fill={teamVar(owner)} />}
          </>}
          {lastPass && <g opacity={0.9}>
            <line x1={lastPass.x0!} y1={lastPass.y0!} x2={lastPass.x1!} y2={lastPass.y1!} stroke={teamVar(lastPass.side)} strokeWidth={0.5} strokeLinecap="round" />
            <circle cx={lastPass.x1!} cy={lastPass.y1!} r={0.9} fill={teamVar(lastPass.side)} />
          </g>}
          {recent.filter(x => x.x != null && x.y != null && !x.edited).map(x => (
            <g key={x.id} transform={`translate(${x.x} ${x.y})`}>
              <circle r={2.6} fill={teamVar(x.side)} stroke="#fff" strokeWidth={0.4} />
              <text y={0.7} textAnchor="middle" fontSize={2} fontWeight={700} fill="#fff">{x.outcome === 'goal' ? 'G' : 'S'}</text>
              <text y={-3.6} textAnchor="middle" fontSize={2} className="dot-name">{x.outcome === 'goal' ? 'Goal' : `Shot · ${x.outcome}`}</text>
            </g>
          ))}
          {bxy && <>
            <circle cx={bxy[0]} cy={bxy[1]} r={2.4} fill="#fff" opacity={0.18} className="ball-glow" />
            <circle cx={bxy[0]} cy={bxy[1]} r={1} fill="#fff" stroke="#0b0b0b" strokeWidth={0.3} opacity={ball ? 1 : Math.max(0.3, 1 - ballAge / BALL_HOLD_S)} />
          </>}
          {drawLayer}
        </PitchBase>
        {draw && <DrawToolbar d={drawing} t={t} onSeek={seekTo} />}
        <div className="tracker-legend">
          {m.teams.map(tm => <span key={tm.side}><i className="swatch" style={{ background: teamVar(tm.side) }} />{tm.name}</span>)}
          <span>Shaded: the attacking team's zone · box lit: dangerous attack · S shot · G goal</span>
        </div>
      </div>
    )
  }

  return (
    <div className="tactical">
      <PitchBase label="Live tactical view">
        {options.shape && [0, 1].filter(shown).map(team => {
          const h = hull(outfield(team).map(p => [p.x, p.y]))
          return h.length >= 3 && <polygon key={team} points={h.map(q => q.join(',')).join(' ')} fill={teamVar(team)} fillOpacity={0.1}
                                          stroke={teamVar(team)} strokeOpacity={0.6} strokeWidth={0.3} />
        })}
        {options.lines && [0, 1].filter(shown).map(team => {
          const of = outfield(team), gk = keeperX(team)
          if (!of.length) return null
          const defendsLeft = gk !== undefined ? gk < L / 2 : of.reduce((s, p) => s + p.x, 0) / of.length < L / 2
          const xs = of.map(p => p.x)
          const back = defendsLeft ? Math.min(...xs) : Math.max(...xs), front = defendsLeft ? Math.max(...xs) : Math.min(...xs)
          return (
            <g key={team} stroke={teamVar(team)} strokeWidth={0.35} opacity={0.8}>
              <line x1={back} x2={back} y1={0} y2={W} />
              <line x1={front} x2={front} y1={0} y2={W} strokeOpacity={0.4} />
              <text x={(back + front) / 2} y={team === 0 ? 2.6 : W - 1} textAnchor="middle" fontSize={1.8} fill="var(--ink-2)" stroke="none">
                {Math.round(Math.abs(front - back))} m
              </text>
            </g>
          )
        })}
        {trails && [...trails.entries()].map(([id, pts]) => {
          const team = players.find(p => p.id === id)?.team ?? 0
          return pts.length > 1 && <polyline key={id} points={pts.map(q => q.join(',')).join(' ')} fill="none" stroke={teamVar(team)}
                                            strokeOpacity={0.45} strokeWidth={0.35} strokeLinecap="round" />
        })}
        {ballTrail.length > 1 && <polyline points={ballTrail.map(q => q.join(',')).join(' ')} fill="none" stroke="var(--ink)" strokeOpacity={0.35}
                                           strokeWidth={0.3} strokeLinecap="round" strokeLinejoin="round" />}
        {players.map(p => {
          const info = p.team >= 0 && p.role >= 0 ? who.get(`${p.team}:${p.role}`) : undefined
          const label = options.labels === 'numbers' && info ? (info.number ?? initials(info.position)) : ''
          const name = options.labels === 'names' && info ? (info.name ?? info.position) : ''
          const r = p.team < 0 ? 0.9 : 1.6
          return (
            <g key={p.id} transform={`translate(${p.x} ${p.y}) scale(${k})`} className={info ? 'tac-player' : undefined}
               onClick={info ? () => onPick(info) : undefined} onMouseEnter={() => setHover(p.id)} onMouseLeave={() => setHover(null)}>
              {info && <circle r={r + 1.6} fill="transparent" />}
              <circle r={r} fill={p.team < 0 ? 'var(--muted)' : teamVar(p.team)} fillOpacity={p.est ? 0.35 : 1}
                      stroke={hover === p.id ? 'var(--ink)' : p.est ? teamVar(p.team) : 'var(--pitch)'} strokeWidth={0.4}
                      strokeDasharray={p.est ? '0.8 0.5' : undefined}>
                {p.est && <title>off camera: estimated position</title>}
              </circle>
              {label !== '' && <text y={0.55} textAnchor="middle" fontSize={String(label).length > 2 ? 1.2 : 1.5} fontWeight={700} fill="#fff" pointerEvents="none">{label}</text>}
              {(name || hover === p.id) && info &&
                <text y={-2.4} textAnchor="middle" fontSize={1.7} className="dot-name">{name || (info.name ?? info.position)}</text>}
            </g>
          )
        })}
        {ball && <circle cx={ball[0]} cy={ball[1]} r={0.8 * k} fill="#fff" stroke="#0b0b0b" strokeWidth={0.3} pointerEvents="none" />}
        {drawLayer}
      </PitchBase>
      {draw && <DrawToolbar d={drawing} t={t} onSeek={seekTo} />}
    </div>
  )
}
