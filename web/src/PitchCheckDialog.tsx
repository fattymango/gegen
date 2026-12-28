import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, clock, type FrameView, type Match, type PitchMap } from './api'

// "Check the pitch": the whole match stitched into one picture, with the pitch gegen found drawn on it. If a line is
// off, the user drags its dot onto the real spot; gegen re-fits the camera for the whole match around the dragged dots.
export const NAMES: Record<string, string> = {
  circle_far: 'Centre circle, far side', circle_near: 'Centre circle, near side',
  circle_left: 'Centre circle, left side', circle_right: 'Centre circle, right side',
  halfway_far: 'Halfway line, far end', halfway_near: 'Halfway line, near end (touchline)',
  corner_far_left: 'Corner, far left', corner_far_right: 'Corner, far right',
  corner_near_left: 'Corner, near left', corner_near_right: 'Corner, near right',
  box_left_far: 'Left penalty box, far front corner', box_left_near: 'Left penalty box, near front corner',
  box_right_far: 'Right penalty box, far front corner', box_right_near: 'Right penalty box, near front corner',
  boxline_left_far: 'Left penalty box, far corner on the goal line', boxline_left_near: 'Left penalty box, near corner on the goal line',
  boxline_right_far: 'Right penalty box, far corner on the goal line', boxline_right_near: 'Right penalty box, near corner on the goal line',
  sixline_left_far: 'Left six-yard box, far corner on the goal line', sixline_left_near: 'Left six-yard box, near corner on the goal line',
  sixline_right_far: 'Right six-yard box, far corner on the goal line', sixline_right_near: 'Right six-yard box, near corner on the goal line',
  six_left_far: 'Left six-yard box, far front corner', six_left_near: 'Left six-yard box, near front corner',
  six_right_far: 'Right six-yard box, far front corner', six_right_near: 'Right six-yard box, near front corner',
  touch_far_left: 'Far touchline, left half', touch_far_right: 'Far touchline, right half',
  touch_near_left: 'Near touchline, left half', touch_near_right: 'Near touchline, right half',
}

// circle far + near dots moved, sides not: the sides follow, scaled about the moved middle (gegen/panofit.py circle_sides)
type UV = { u: number; v: number }
function circleSides(moved: Record<string, UV>, at: Record<string, UV>) {
  const f1 = moved.circle_far, n1 = moved.circle_near, f0 = at.circle_far, n0 = at.circle_near
  if (!f1 || !n1 || !f0 || !n0) return moved
  const k = Math.hypot(n1.u - f1.u, n1.v - f1.v) / Math.max(Math.hypot(n0.u - f0.u, n0.v - f0.v), 1e-9)
  const m0 = { u: (f0.u + n0.u) / 2, v: (f0.v + n0.v) / 2 }, m1 = { u: (f1.u + n1.u) / 2, v: (f1.v + n1.v) / 2 }
  const out = { ...moved }
  for (const s of ['circle_left', 'circle_right']) if (!out[s] && at[s]) out[s] = { u: m1.u + k * (at[s].u - m0.u), v: m1.v + k * (at[s].v - m0.v) }
  return out
}

// piecewise linear through knots xs -> ys (increasing), straight on past the ends
function pwl(x: number, xs: number[], ys: number[]) {
  const n = xs.length
  const k = x <= xs[0] ? 0 : x >= xs[n - 1] ? n - 2 : xs.findIndex((v, i) => i < n - 1 && x >= v && x <= xs[i + 1])
  return ys[k] + (x - xs[k]) * (ys[k + 1] - ys[k]) / (xs[k + 1] - xs[k])
}

export default function PitchCheckDialog({ match: m, onClose, onDone, onPoints }:
  { match: Match; onClose: () => void; onDone: () => void; onPoints: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null)
  const svg = useRef<SVGSVGElement>(null)
  const [pm, setPm] = useState<PitchMap | null>(null)
  const [drag, setDrag] = useState<{ name: string; u: number; v: number } | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [imgKey, setImgKey] = useState(0)
  const running = pm?.job?.state === 'running'
  const wasRunning = useRef(false)

  const act = useCallback(async (f: () => Promise<PitchMap>) => {
    setBusy(true); setError('')
    try { setPm(await f()) } catch (e) { setError(e instanceof Error ? e.message : String(e)) } finally { setBusy(false) }
  }, [])
  useEffect(() => { dialog.current?.showModal(); act(() => api.pitchmap(m.id)) }, [m.id, act])
  useEffect(() => {   // follow a background job; when a save finishes the match is refreshed
    if (!running) {
      if (wasRunning.current && pm?.job?.state === 'done') { setImgKey(k => k + 1); if (pm.job.step === 'saved') onDone() }
      wasRunning.current = false
      return
    }
    wasRunning.current = true
    const id = window.setInterval(() => api.pitchmap(m.id).then(setPm).catch(() => {}), 4000)
    return () => window.clearInterval(id)
  }, [running, m.id, pm?.job?.state, pm?.job?.step, onDone])

  const toPic = (e: React.PointerEvent) => {
    const r = svg.current!.getBoundingClientRect()
    return { u: (e.clientX - r.left) * (pm!.width! + 2 * mx) / r.width - mx, v: Yi((e.clientY - r.top) * (Hd + 2 * my) / r.height - my) }
  }
  // dots the user moved; the lines bend with them live (same field as gegen/panofit.py Fitter.warp), saved on "use"
  const [placed, setPlaced] = useState<Record<string, { u: number; v: number }>>({})
  useEffect(() => { setPlaced(Object.fromEntries((pm?.pins ?? []).map(p => [p.name, { u: p.u, v: p.v }]))) }, [pm?.pins])
  const drop = () => {
    if (!drag || !pm) return
    setPlaced(p => ({ ...p, [drag.name]: { u: drag.u, v: drag.v } }))
    setDrag(null)
  }
  const pinned = new Set(Object.keys(placed))
  const moved = drag ? { ...placed, [drag.name]: { u: drag.u, v: drag.v } } : placed
  // triangles between the dots (from the server), each bent evenly: one arch between two dots (gegen/panofit.py warp)
  const bend = useMemo(() => {
    const all = pm?.anchors ?? [], tri = pm?.tri ?? []
    const mv = circleSides(moved, Object.fromEntries(all.map(h => [h.name, h])))
    const D = all.map(h => mv[h.name] ? [mv[h.name].u - h.u, mv[h.name].v - h.v] : [0, 0])
    if (!D.some(d => d[0] || d[1])) return (p: number[]) => p
    return ([x, y]: number[]) => {
      for (const [i, j, k] of tri) {
        const a = all[i], b = all[j], c = all[k]
        const det = (b.v - c.v) * (a.u - c.u) + (c.u - b.u) * (a.v - c.v)
        const l1 = ((b.v - c.v) * (x - c.u) + (c.u - b.u) * (y - c.v)) / det
        const l2 = ((c.v - a.v) * (x - c.u) + (a.u - c.u) * (y - c.v)) / det, l3 = 1 - l1 - l2
        if (l1 >= -1e-9 && l2 >= -1e-9 && l3 >= -1e-9)
          return [x + l1 * D[i][0] + l2 * D[j][0] + l3 * D[k][0], y + l1 * D[i][1] + l2 * D[j][1] + l3 * D[k][1]]
      }
      return [x, y]
    }
  }, [pm?.anchors, pm?.tri, moved])
  const [view, setView] = useState<'picture' | 'frame'>('picture')
  const save = () => act(() => api.savePitchmap(m.id, Object.entries(placed).map(([name, p]) => ({ name, ...p }))))
  const r = (pm?.width ?? 4000) / 260   // dot size in picture pixels
  // the picture is shown stretched row by row (far end taller: gegen/panofit.py Fitter.rows); fitting stays in picture px
  const [ky, kd] = pm?.rows ?? [[0, 1], [0, 1]]
  const Y = (v: number) => pwl(v, ky, kd), Yi = (v: number) => pwl(v, kd, ky)
  const Hd = Y(pm?.height ?? 800)
  // margin around the picture: dots just off it can still be dragged (same as gegen/panofit.py drawing)
  const mx = 0.06 * (pm?.width ?? 4000), my = 0.2 * Hd

  return (
    <dialog ref={dialog} className="modal calib" onClose={onClose} aria-labelledby="pcheck-title">
      <div className="modal-head">
        <h2 id="pcheck-title">Check the pitch</h2>
        <span className="ink-2 small">{m.title}</span>
        <button className="ghost close" onClick={() => dialog.current?.close()} aria-label="Close">×</button>
      </div>
      <div className="calib-body">
        {pm?.rig ? (
          <div className="pcheck-start">
            <p>Two lenses on a fixed mast: Gegen fitted the pitch once for the whole match
              ({Math.round(pm.rig.L)} × {Math.round(pm.rig.W)} m). Yellow is where it puts the lines; they should sit on the paint.</p>
            <img src={api.rigCheck(m.id)} alt="The panorama with the fitted pitch lines drawn on it" style={{ width: '100%', borderRadius: 6 }} />
            <div className="calib-actions"><button className="primary" onClick={() => dialog.current?.close()}>Close</button></div>
          </div>
        ) : running ? (
          <div className="calib-running" role="status">
            <div className="spinner" aria-hidden />
            <div><b>{pm?.job?.step?.startsWith('stitch') || pm?.job?.step === 'finding the pitch' ? 'Finding the pitch…' : 'Working…'}</b>
              <p className="ink-2 small">{pm?.job?.step}. You can close this window; it carries on.</p></div>
          </div>
        ) : !pm?.ready ? (
          <div className="pcheck-start">
            <p>Gegen stitches the whole match into one picture, finds the pitch on it and shows it to you to check.
              It takes a few minutes of computing (about 1 minute per 4 minutes of video).</p>
            {pm?.job?.state === 'failed' && <p className="error">The last attempt failed: {pm.job.step}</p>}
            <div className="calib-actions">
              <button className="ghost" onClick={onPoints}>Mark points on video frames instead</button>
              <button className="primary" disabled={busy} onClick={() => act(() => api.buildPitchmap(m.id))}>Make the picture</button>
            </div>
          </div>
        ) : <>
          <p className="small ink-2">Yellow is the pitch Gegen found. If a line is off, <b>drag its dot onto the real spot</b>: the lines
            near it bend with it. Move as many dots as you need (double-click a dot to put it back), then press <b>Looks right</b>.
            Only move dots onto lines you can see: if the real spot is off the picture, leave that dot alone.</p>
          <div className="pcheck-views" role="tablist" aria-label="Where to place the dots">
            <button role="tab" aria-selected={view === 'picture'} onClick={() => setView('picture')}>Stitched picture</button>
            <button role="tab" aria-selected={view === 'frame'} onClick={() => setView('frame')}>Video frame (sharper far away)</button>
          </div>
          {view === 'frame' ? <FrameEditor match={m} placed={placed} setPlaced={setPlaced} /> :
          <div className="pcheck-image">
            <svg ref={svg} viewBox={`${-mx} ${-my} ${pm.width! + 2 * mx} ${Hd + 2 * my}`} className="pcheck-svg"
                 onPointerMove={e => drag && setDrag({ ...drag, ...toPic(e) })} onPointerUp={drop} onPointerLeave={drop}>
              <image key={imgKey} href={`${api.pitchmapImage(m.id)}&k=${imgKey}`} x={0} y={0} width={pm.width} height={Hd} preserveAspectRatio="none" />
              <rect x={0} y={0} width={pm.width} height={Hd} fill="none" stroke="#666" strokeWidth={r / 4} strokeDasharray={`${r} ${r}`} />
              {pm.lines!.map((l, i) => <polyline key={i} points={l.map(p => { const [x, y] = bend(p); return `${x},${Y(y)}` }).join(' ')} fill="none" stroke="#facc15"
                                                strokeWidth={r / 3} opacity={busy ? 0.4 : 0.9} />)}
              {pm.handles!.map(h => {
                const d = drag?.name === h.name ? drag : placed[h.name] ?? h
                return (
                  <g key={h.name} transform={`translate(${d.u} ${Y(d.v)})`} className="pcheck-dot" role="button" tabIndex={0}
                     aria-label={`${NAMES[h.label] ?? h.label}${pinned.has(h.name) ? ' (placed by you)' : ''}`}
                     onPointerDown={e => { e.preventDefault(); svg.current?.setPointerCapture(e.pointerId); setDrag({ name: h.name, ...toPic(e) }) }}
                     onDoubleClick={() => setPlaced(p => { const q = { ...p }; delete q[h.name]; return q })}>
                    <title>{NAMES[h.label] ?? h.label}</title>
                    <circle r={r * 1.8} fill="transparent" />
                    <circle r={r} fill={pinned.has(h.name) ? '#ff3df0' : 'rgba(0,0,0,.35)'} stroke="#ff3df0" strokeWidth={r / 3} />
                  </g>
                )
              })}
            </svg>
          </div>}
          <div className="pcheck-facts small ink-2" aria-live="polite">
            {drag ? NAMES[pm.handles!.find(h => h.name === drag.name)?.label ?? ''] : <>
              {pinned.size > 0 && `${pinned.size} dot${pinned.size === 1 ? '' : 's'} moved · `}Pitch {pm.pitch![0]} × {pm.pitch![1]} m · camera {pm.camera!.height} m up, {pm.camera!.behind_touchline} m behind the near touchline
              {pm.player_size != null && Math.abs(Math.log(pm.player_size)) > 0.2 && <span className="bad"> · players come out {pm.player_size > 1 ? 'too big' : 'too small'} for this pitch: check the circle and boxes</span>}
            </>}
          </div>
          {error && <p className="error" role="alert">{error}</p>}
          <div className="calib-actions">
            {pinned.size > 0 && <button className="ghost" disabled={busy} onClick={() => setPlaced({})}>Undo my changes</button>}
            <button className="ghost" onClick={onPoints}>Mark points on video frames instead</button>
            <button className="primary" disabled={busy} onClick={save}>Looks right: use this pitch</button>
          </div>
        </>}
      </div>
    </dialog>
  )
}

// One video frame with the same pitch and dots: drag a dot onto the real line here (sharp, even at the far touchline);
// the spot is carried onto the stitched picture through this frame's camera, so it is the same dot as in the picture.
function FrameEditor({ match: m, placed, setPlaced }: {
  match: Match; placed: Record<string, { u: number; v: number }>; setPlaced: (f: (p: Record<string, { u: number; v: number }>) => Record<string, { u: number; v: number }>) => void
}) {
  const dur = Math.max(1, Math.floor(m.duration_min * 60) - 1)
  const [t, setT] = useState(Math.min(155, dur))
  const [fv, setFv] = useState<FrameView | null>(null)
  const [error, setError] = useState('')
  const [drag, setDrag] = useState<{ name: string; x: number; y: number } | null>(null)
  const svg = useRef<SVGSVGElement>(null)
  const pins = useMemo(() => Object.entries(placed).map(([name, p]) => ({ name, ...p })), [placed])
  useEffect(() => {   // redraw after a short pause in scrubbing / dragging
    const id = window.setTimeout(() => api.pitchmapFrame(m.id, t, pins).then(v => { setFv(v); setError('') })
      .catch(e => { setFv(null); setError(e instanceof Error ? e.message : String(e)) }), 250)
    return () => window.clearTimeout(id)
  }, [m.id, t, pins])
  const toFrame = (e: React.PointerEvent) => {
    const r = svg.current!.getBoundingClientRect()
    return { x: (e.clientX - r.left) * 1920 / r.width, y: (e.clientY - r.top) * 1080 / r.height }
  }
  const drop = async () => {
    if (!drag) return
    const d = drag; setDrag(null)
    try {
      const uv = await api.pitchmapToPicture(m.id, t, d.x, d.y)
      setPlaced(p => ({ ...p, [d.name]: uv }))
    } catch (e) { setError(e instanceof Error ? e.message : String(e)) }
  }
  const step = (s: number) => setT(x => Math.max(0, Math.min(dur, x + s)))
  return <>
    <div className="pcheck-image">
      <svg ref={svg} viewBox="0 0 1920 1080" className="pcheck-svg" onPointerMove={e => drag && setDrag({ ...drag, ...toFrame(e) })}
           onPointerUp={drop} onPointerLeave={drop}>
        <image href={api.frame(m.id, t)} x={0} y={0} width={1920} height={1080} />
        {fv?.lines.map((l, i) => <polyline key={i} points={l.map(p => p.join(',')).join(' ')} fill="none" stroke="#facc15" strokeWidth={3} opacity={0.9} />)}
        {fv?.handles.map(h => {
          const d = drag?.name === h.name ? drag : h
          return (
            <g key={h.name} transform={`translate(${d.x} ${d.y})`} className="pcheck-dot" role="button" tabIndex={0}
               aria-label={`${NAMES[h.label] ?? h.label}${placed[h.name] ? ' (placed by you)' : ''}`}
               onPointerDown={e => { e.preventDefault(); svg.current?.setPointerCapture(e.pointerId); setDrag({ name: h.name, ...toFrame(e) }) }}>
              <title>{NAMES[h.label] ?? h.label}</title>
              <circle r={22} fill="transparent" />
              <circle r={10} fill={placed[h.name] ? '#ff3df0' : 'rgba(0,0,0,.35)'} stroke="#ff3df0" strokeWidth={3} />
            </g>)
        })}
      </svg>
    </div>
    <div className="pcheck-time small">
      <button className="ghost" onClick={() => step(-10)}>−10 s</button>
      <button className="ghost" onClick={() => step(-1)}>−1 s</button>
      <input type="range" min={0} max={dur} step={1} value={t} onChange={e => setT(Number(e.target.value))} aria-label="Video time" />
      <button className="ghost" onClick={() => step(1)}>+1 s</button>
      <button className="ghost" onClick={() => step(10)}>+10 s</button>
      <span className="ink-2">{clock(t)}</span>
    </div>
    <p className="small ink-2">Find a moment where the line you want to fix is clear, then drag its dot onto it. Dots you place here and on
      the stitched picture are the same dots. {fv && !fv.handles.length && 'No dots in view at this moment: move the time.'}</p>
    {error && <p className="error" role="alert">{error}</p>}
  </>
}
