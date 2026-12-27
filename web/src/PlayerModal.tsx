import { useEffect, useMemo, useRef, useState } from 'react'
import { api, clock, PASS_KINDS, TURNOVER_KINDS, SHARE, type Heat, type MatchEvent, type Player, type PlayerDetail, type Team } from './api'
import { flipXY, L, PitchBase, teamVar, Tooltip, tipAt, W, type Tip } from './Pitch'

type Props = {
  player: Player; team: Team; flip: boolean
  onClose: () => void; onSaved: (p: Player) => void; onWatch: (t: number) => void
}
type MapKind = 'heat' | 'passes' | 'shots'
const HEAT_FLOOR = 0.12   // share of the busiest zone below which a zone is not drawn
const HEAT_STEPS = 5   // sequential blue ramp, light -> dark (dark mode: dark -> light), see index.css --heat-*

export default function PlayerModal({ player, team, flip, onClose, onSaved, onWatch }: Props) {
  const [detail, setDetail] = useState<PlayerDetail | null>(null)
  const [heat, setHeat] = useState<Heat | null>(null)
  const [events, setEvents] = useState<MatchEvent[] | null>(null)
  const [name, setName] = useState(player.name ?? '')
  const [number, setNumber] = useState(player.number?.toString() ?? '')
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [map, setMap] = useState<MapKind>('heat')
  const [tip, setTip] = useState<Tip>(null)
  const [wrap, setWrap] = useState<HTMLDivElement | null>(null)
  const dialog = useRef<HTMLDialogElement>(null)

  useEffect(() => { dialog.current?.showModal() }, [])
  useEffect(() => {
    const fail = (e: unknown) => setError(String(e))
    api.player(player.id).then(d => { setDetail(d); api.events(d.match_id).then(setEvents).catch(fail) }).catch(fail)
    api.heat(player.id, 42, 28).then(setHeat).catch(fail)
  }, [player.id])

  const passes = useMemo(() => (events ?? []).filter(e => e.side === player.side && e.from_role === player.role
    && (PASS_KINDS.includes(e.kind) || TURNOVER_KINDS.includes(e.kind)) && e.x0 != null && e.x1 != null), [events, player.side, player.role])
  const shots = (detail?.shots ?? []).filter(s => s.review !== 'rejected')

  const save = async (e: React.FormEvent) => {
    e.preventDefault()
    const n = number.trim() === '' ? null : Number(number)
    if (n !== null && (!Number.isInteger(n) || n < 0 || n > 99)) { setError('Shirt number must be 0–99'); return }
    setSaving(true); setError('')
    try { onSaved(await api.savePlayer(player.id, name, n)) } catch (err) { setError(String(err)) } finally { setSaving(false) }
  }

  const s = player.stats
  const groups: [string, [string, string | number, string?][]][] = [
    ['Passing', [['Completed passes', `${s.passes}`, `/${s.passes_attempted}`], ['Pass completion', s.pass_completion_pct ?? '–', s.pass_completion_pct == null ? '' : '%'],
                 ['Passes received', s.received], ['Ball lost', s.lost]]],
    ['Shooting', [['Shots', s.shots], ['Goals', s.goals], ['xG', s.xg == null ? '–' : s.xg.toFixed(2)], ['Touches', s.touches]]],
    ['Movement', [['Distance', s.distance_km, ' km'], ['Top speed', s.top_speed_kmh ?? '–', s.top_speed_kmh == null ? '' : ' km/h'],
                  ['Time on camera', s.minutes_on_camera, ' min']]],
  ]

  // heat: quantile steps over the non-empty cells, so a few hot cells don't wash the rest out
  const heatCells = useMemo(() => {
    if (!heat) return []
    const top = Math.max(...heat.cells.flat())
    const floor = HEAT_FLOOR * top   // zones visited only in passing are left blank
    const vals = heat.cells.flat().filter(v => v > floor).sort((a, b) => a - b)
    const cut = (q: number) => vals[Math.min(vals.length - 1, Math.floor(q * vals.length))] ?? 0
    const edges = Array.from({ length: HEAT_STEPS - 1 }, (_, i) => cut((i + 1) / HEAT_STEPS))
    const cw = L / heat.nx, ch = W / heat.ny
    return heat.cells.flatMap((row, j) => row.map((v, i) => {
      if (v <= floor) return null
      const [x, y] = flipXY(flip, i * cw + (flip ? cw : 0), j * ch + (flip ? ch : 0))
      return { key: `${i}-${j}`, x, y, w: cw, h: ch, step: edges.filter(e => v > e).length, share: v }
    })).filter(c => c !== null)
  }, [heat, flip])

  const done = passes.filter(p => PASS_KINDS.includes(p.kind)).length
  return (
    <dialog ref={dialog} className="modal" onClose={onClose} aria-labelledby="player-title"
            onClick={e => e.target === dialog.current && dialog.current?.close()}>
      <div className="modal-head">
        <span className="shirt" style={{ background: teamVar(player.side) }} aria-hidden>{player.number ?? '–'}</span>
        <div>
          <h2 id="player-title">{player.name ?? 'Unnamed player'}</h2>
          <div className="small ink-2"><i className="kit" style={{ background: team.color, marginRight: 6 }} />{team.name} · {player.position}</div>
        </div>
        <button className="ghost close" onClick={() => dialog.current?.close()} aria-label="Close">×</button>
      </div>

      <div className="modal-body">
        <div>
          {!SHARE && <form className="edit" onSubmit={save}>
            <label>Name<input value={name} onChange={e => setName(e.target.value)} placeholder="Player name" /></label>
            <label>Shirt<input value={number} onChange={e => setNumber(e.target.value)} inputMode="numeric" placeholder="#" /></label>
            <button className="primary" disabled={saving}>{saving ? 'Saving…' : 'Save'}</button>
          </form>}
          {error && <p className="error small" role="alert">{error}</p>}
          {groups.map(([title, tiles]) => (
            <div key={title} className="group">
              <h3>{title}</h3>
              <div className="tiles">
                {tiles.map(([label, value, unit]) => (
                  <div key={label} className="tile"><div className="value">{value}{unit && <small>{unit}</small>}</div><div className="label">{label}</div></div>
                ))}
              </div>
            </div>
          ))}
        </div>

        <div>
          <div className="map-head">
            <div className="seg" role="tablist" aria-label="Map">
              {(['heat', 'passes', 'shots'] as const).map(k => (
                <button key={k} role="tab" aria-selected={map === k} onClick={() => { setMap(k); setTip(null) }}>
                  {k === 'heat' ? 'Heat map' : k === 'passes' ? `Passes (${passes.length})` : `Shots (${shots.length})`}
                </button>
              ))}
            </div>
            {map === 'heat' && (
              <div className="scale" aria-label="Scale: less to more time spent">less
                {Array.from({ length: HEAT_STEPS }, (_, i) => <i key={i} style={{ background: `var(--heat-${i})` }} />)}more</div>
            )}
          </div>

          <div className="pitch-wrap" ref={setWrap} onMouseLeave={() => setTip(null)}>
            <PitchBase label={`${map} map for ${player.name ?? player.position}, attacking left to right`}>
              <defs>
                <filter id="heat-soft" x="-5%" y="-5%" width="110%" height="110%"><feGaussianBlur stdDeviation="1.1" /></filter>
                <clipPath id="pitch-clip"><rect x={0} y={0} width={L} height={W} /></clipPath>
              </defs>
              {map === 'heat' && <g filter="url(#heat-soft)" clipPath="url(#pitch-clip)">{heatCells.map(c => (
                <rect key={c.key} x={c.x} y={c.y} width={c.w} height={c.h} fill={`var(--heat-${c.step})`} opacity={0.9}
                      onMouseEnter={e => setTip(tipAt(e, wrap, 'Time spent here', [['Share of time', `${(100 * c.share).toFixed(1)}%`]]))} />
              ))}</g>}
              {map === 'passes' && passes.map((p, i) => {
                const [x0, y0] = flipXY(flip, p.x0!, p.y0!), [x1, y1] = flipXY(flip, p.x1!, p.y1!)
                const ok = PASS_KINDS.includes(p.kind)
                return (
                  <g key={i} onMouseEnter={e => setTip(tipAt(e, wrap, ok ? 'Completed pass' : 'Pass not completed',
                    [['Time', clock(p.t)], ['Length', `${Math.round(Math.hypot(x1 - x0, y1 - y0))} m`]]))}>
                    <line x1={x0} y1={y0} x2={x1} y2={y1} stroke="transparent" strokeWidth={2.4} />
                    <line x1={x0} y1={y0} x2={x1} y2={y1} stroke={ok ? teamVar(player.side) : 'var(--muted)'} strokeWidth={0.4} strokeLinecap="round" opacity={ok ? 0.9 : 0.8} />
                    <circle cx={x1} cy={y1} r={0.75} fill={ok ? teamVar(player.side) : 'var(--muted)'} stroke="var(--pitch)" strokeWidth={0.4} />
                  </g>
                )
              })}
              {map === 'shots' && shots.filter(x => x.x != null && x.y != null && !x.edited).map(x => {
                const [sx, sy] = flipXY(flip, x.x!, x.y!)
                const filled = x.outcome === 'goal' || x.outcome === 'saved' || x.outcome === 'on target / unclear'
                const r = 1.1 + 3.2 * Math.sqrt(x.xg ?? 0.05)
                return (
                  <g key={x.id} style={{ cursor: 'pointer' }} onClick={() => { onWatch(x.t); dialog.current?.close() }}
                     onMouseEnter={e => setTip(tipAt(e, wrap, x.outcome === 'goal' ? 'Goal' : 'Shot',
                       [['Time', clock(x.t)], ['Outcome', x.outcome], ['xG', x.xg == null ? '–' : x.xg.toFixed(2)]]))}>
                    <circle cx={sx} cy={sy} r={r + 1.5} fill="transparent" />
                    <circle cx={sx} cy={sy} r={r} fill={filled ? teamVar(player.side) : 'var(--pitch)'} stroke={filled ? 'var(--pitch)' : teamVar(player.side)} strokeWidth={filled ? 0.5 : 0.45} />
                    {x.outcome === 'goal' && <text x={sx} y={sy + r * 0.38} textAnchor="middle" fontSize={r * 1.05} fontWeight={700} fill="#fff" pointerEvents="none">G</text>}
                  </g>
                )
              })}
            </PitchBase>
            <Tooltip tip={tip} />
          </div>
          <div className="dir">attacking direction →</div>

          <div className="legend" style={{ marginTop: 10 }}>
            {map === 'heat' && <span>Where {player.name ?? 'this player'} spent their on-camera time (2.5 m zones, rarely visited zones hidden)</span>}
            {map === 'passes' && <>
              <span><i className="swatch" style={{ background: teamVar(player.side) }} />Completed ({done})</span>
              <span><i className="swatch" style={{ background: 'var(--muted)' }} />Not completed ({passes.length - done})</span>
              <span>dot = where the ball went</span>
            </>}
            {map === 'shots' && <>
              <span><i className="swatch" style={{ background: teamVar(player.side) }} />On target / goal (G)</span>
              <span><i className="swatch" style={{ border: `1.5px solid ${teamVar(player.side)}` }} />Off target / blocked</span>
              <span>size = xG · click to watch</span>
            </>}
          </div>

          {map === 'shots' && (
            shots.length ? (
              <ul className="player-shots">
                {shots.map(x => (
                  <li key={x.id}>
                    <span className="num">{clock(x.t)}</span>
                    <span className={x.outcome === 'goal' ? 'outcome-goal' : ''}>{x.outcome === 'goal' ? 'Goal' : x.outcome}</span>
                    <span className="muted small">{x.xg != null && !x.edited ? `xG ${x.xg.toFixed(2)}` : ''}{x.review ? ` · ${x.review}` : ''}{x.source === 'human' ? ' · added' : ''}</span>
                    <button onClick={() => { onWatch(x.t); dialog.current?.close() }}>Watch</button>
                  </li>
                ))}
              </ul>
            ) : <p className="muted small">No shots recorded for this player.</p>
          )}
          <p className="muted small" style={{ marginTop: 12 }}>Counts come from video analysis and are approximate. Times are video time.</p>
        </div>
      </div>
    </dialog>
  )
}
