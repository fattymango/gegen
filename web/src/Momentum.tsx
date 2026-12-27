import { useEffect, useState } from 'react'
import { api, clock, PASS_KINDS, type Match, type MatchEvent } from './api'
import { teamVar } from './Pitch'

const BIN_S = 30

/** Who was on the ball over the match: completed passes per 30 s, team 1 above the line, team 2 below. Goals marked; click to watch. */
export default function Momentum({ match: m, onWatch }: { match: Match; onWatch: (t: number) => void }) {
  const [events, setEvents] = useState<MatchEvent[] | null>(null)
  const [wrap, setWrap] = useState<HTMLDivElement | null>(null)
  const [W, setW] = useState(800)   // drawn at the container's real width so text keeps its size
  useEffect(() => { api.events(m.id).then(setEvents).catch(() => setEvents([])) }, [m.id])
  useEffect(() => {
    if (!wrap) return
    const ro = new ResizeObserver(([e]) => setW(Math.max(320, Math.round(e.contentRect.width))))
    ro.observe(wrap)
    return () => ro.disconnect()
  }, [wrap])
  if (!events) return <div className="momentum" ref={setWrap} style={{ height: 224 }} />

  const end = m.duration_min * 60, n = Math.max(2, Math.ceil(end / BIN_S))
  const bins = Array.from({ length: n }, () => [0, 0])
  for (const e of events) if (PASS_KINDS.includes(e.kind) && e.side >= 0 && e.side <= 1) bins[Math.min(n - 1, Math.floor(e.t / BIN_S))][e.side]++
  const diff = bins.map(([a, b]) => a - b), top = Math.max(1, ...diff.map(Math.abs))
  const H = 200, mid = H / 2, x = (t: number) => (t / end) * W
  const pts = diff.map((d, i) => [((i + 0.5) / n) * W, mid - (d / top) * (mid - 12)])
  let path = `M0 ${mid} L${pts[0][0]} ${pts[0][1]}`
  for (let i = 1; i < pts.length; i++) {
    const [px, py] = pts[i - 1], [cx, cy] = pts[i], hx = (px + cx) / 2
    path += ` C${hx} ${py} ${hx} ${cy} ${cx} ${cy}`
  }
  path += ` L${W} ${mid} Z`
  const goals = m.shots.filter(s => s.outcome === 'goal' && s.review !== 'rejected')
  const step = end > 1800 ? 900 : end > 600 ? 300 : 180
  const ticks = Array.from({ length: Math.floor(end / step) + 1 }, (_, i) => i * step)
  return (
    <div className="momentum" ref={setWrap}>
      <svg width={W} height={H + 22} viewBox={`0 0 ${W} ${H + 22}`} role="img" aria-label="Completed passes per 30 seconds for each team, with goals marked"
           onClick={e => onWatch((e.nativeEvent.offsetX / W) * end)}>
        <defs>
          <clipPath id="mom-up"><rect width={W} height={mid} /></clipPath>
          <clipPath id="mom-dn"><rect y={mid} width={W} height={mid} /></clipPath>
          <linearGradient id="mom-a" x1="0" y1="0" x2="0" y2="1"><stop offset="0" style={{ stopColor: teamVar(0), stopOpacity: 0.9 }} /><stop offset="1" style={{ stopColor: teamVar(0), stopOpacity: 0.15 }} /></linearGradient>
          <linearGradient id="mom-b" x1="0" y1="1" x2="0" y2="0"><stop offset="0" style={{ stopColor: teamVar(1), stopOpacity: 0.9 }} /><stop offset="1" style={{ stopColor: teamVar(1), stopOpacity: 0.15 }} /></linearGradient>
        </defs>
        {ticks.map(t => <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={0} y2={H} stroke="var(--grid)" />
          <text x={Math.min(Math.max(x(t), 10), W - 10)} y={H + 16} fill="var(--muted)" fontSize={11} textAnchor="middle">{t / 60}′</text>
        </g>)}
        <path d={path} fill="url(#mom-a)" clipPath="url(#mom-up)" />
        <path d={path} fill="url(#mom-b)" clipPath="url(#mom-dn)" />
        <line x1={0} x2={W} y1={mid} y2={mid} stroke="var(--axis)" />
        <text x={8} y={16} fill="var(--muted)" fontSize={11}>{m.teams[0].name} on top</text>
        <text x={8} y={H - 8} fill="var(--muted)" fontSize={11}>{m.teams[1].name} on top</text>
        {goals.map(g => {
          const gx = x(g.t), gy = g.side ? H - 30 : 8
          return (
            <g key={g.id} className="mom-goal" onClick={e => { e.stopPropagation(); onWatch(g.t) }}>
              <title>{`Goal · ${m.teams[g.side].name} · ${clock(g.t)}`}</title>
              <line x1={gx} x2={gx} y1={4} y2={H} stroke={teamVar(g.side)} strokeDasharray="3 3" />
              <rect x={gx - 11} y={gy} width={22} height={22} rx={6} fill={teamVar(g.side)} />
              <g transform={`translate(${gx - 6.5} ${gy + 4.5}) scale(.54)`} style={{ color: `var(--on-team-${g.side})` }}>
                <circle cx="12" cy="12" r="9.5" fill="none" stroke="currentColor" strokeWidth="2.2" /><path d="M12 7.2l4 2.9-1.5 4.7h-5L8 10.1z" fill="currentColor" />
              </g>
            </g>
          )
        })}
      </svg>
    </div>
  )
}
