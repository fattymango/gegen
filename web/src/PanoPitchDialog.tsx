import { useEffect, useRef, useState } from 'react'
import { api, type Job } from './api'

// "Mark the pitch" for a panorama or fixed camera: click the spots in the order asked (skip what isn't visible).
// The camera never moves, so one still and a handful of spots map the whole match (gegen.panocal on the server).
const SPOTS: [string, string][] = [
  ['corner_far_left', 'Far left corner'], ['half_far', 'Halfway line, far end'], ['corner_far_right', 'Far right corner'],
  ['corner_near_right', 'Near right corner'], ['half_near', 'Halfway line, near end'], ['corner_near_left', 'Near left corner'],
  ['box_left_far_front', 'Left penalty box, far front corner'], ['box_left_near_front', 'Left penalty box, near front corner'],
  ['box_right_far_front', 'Right penalty box, far front corner'], ['box_right_near_front', 'Right penalty box, near front corner'],
  ['centre', 'Centre spot'],
]
const ZOOM = 4, LOUPE = 170

export default function PanoPitchDialog({ job, onClose, onSaved }: { job: Job; onClose: () => void; onSaved: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [pts, setPts] = useState<Record<string, [number, number]>>({})
  const [cur, setCur] = useState(0)
  const [img, setImg] = useState<{ w: number; h: number } | null>(null)
  const [fit, setFit] = useState<{ lines: number[][][]; errors: number[]; L: number; W: number } | null>(null)
  const [known, setKnown] = useState(false)
  const [size, setSize] = useState<[number, number]>([100, 64])
  const [loupe, setLoupe] = useState<{ x: number; y: number; r: DOMRect } | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const src = api.jobFrame(job.id)
  const marked = SPOTS.filter(([k]) => pts[k])
  const body = () => ({ pitch: known ? size : 'auto' as const, points: marked.map(([k]) => [k, ...pts[k]] as [string, number, number]) })

  useEffect(() => { dialog.current?.showModal() }, [])
  useEffect(() => {   // refit as spots change (the server does the camera model)
    if (marked.length < 4) { setFit(null); setError(''); return }
    let stale = false   // a fit takes seconds: a reply for older spots must not replace a newer one
    const t = window.setTimeout(() => api.pitchPreview(job.id, body()).then(f => { if (!stale) { setFit(f); setError('') } })
      .catch(e => { if (!stale) { setFit(null); setError(String(e.message ?? e)) } }), 250)
    return () => { stale = true; window.clearTimeout(t) }
  }, [pts, known, size])   // eslint-disable-line react-hooks/exhaustive-deps

  const at = (e: React.MouseEvent<HTMLElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    return { x: e.clientX - r.left, y: e.clientY - r.top, u: (e.clientX - r.left) * img!.w / r.width, v: (e.clientY - r.top) * img!.h / r.height, r }
  }
  const place = (e: React.MouseEvent<HTMLElement>) => {
    if (!img || cur >= SPOTS.length) return
    const { u, v } = at(e)
    const next = { ...pts, [SPOTS[cur][0]]: [Math.round(u * 10) / 10, Math.round(v * 10) / 10] as [number, number] }
    setPts(next)
    const after = SPOTS.findIndex(([k], i) => i > cur && !next[k])
    setCur(after < 0 ? SPOTS.length : after)
  }
  const skip = () => { const after = SPOTS.findIndex(([k], i) => i > cur && !pts[k]); setCur(after < 0 ? SPOTS.length : after) }
  const save = async () => {
    setBusy(true); setError('')
    try { await api.setJobPitch(job.id, body()); onSaved(); dialog.current?.close() } catch (e) { setError(String((e as Error).message ?? e)) } finally { setBusy(false) }
  }
  const errOf = (k: string) => fit?.errors[marked.findIndex(([m]) => m === k)]
  const r = img ? img.w / 1000 : 1

  return (
    <dialog ref={dialog} className="modal calib panopitch" onClose={onClose} aria-labelledby="pp-title">
      <div className="modal-head">
        <h2 id="pp-title">Mark the pitch</h2>
        <span className="ink-2 small">{job.title}</span>
        <button className="ghost close" onClick={() => dialog.current?.close()} aria-label="Close">×</button>
      </div>
      <div className="calib-body">
        <p className="pp-ask" aria-live="polite">
          {cur < SPOTS.length ? <>Click the <b>{SPOTS[cur][1].toLowerCase()}</b> <button className="ghost" onClick={skip}>Can't see it: skip</button></>
            : fit ? <>Check the pink lines sit on the painted lines, then start. Click a spot in the list to move it.</>
            : <>Mark at least 4 spots, two of them on a penalty box or the centre spot (or give the pitch size).</>}
        </p>
        <div className="calib-image pp-image" onClick={place} onMouseMove={e => img && setLoupe(at(e))} onMouseLeave={() => setLoupe(null)}>
          <img src={src} alt="A still from the video" draggable={false} onLoad={e => setImg({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })} />
          {img && (
            <svg viewBox={`0 0 ${img.w} ${img.h}`} className="calib-overlay" aria-hidden>
              {fit?.lines.map((l, i) => <polyline key={i} points={l.map(p => p.join(',')).join(' ')} fill="none" stroke="#ff3df0" strokeWidth={1.6 * r} opacity={0.9} />)}
              {marked.map(([k]) => {
                const i = SPOTS.findIndex(([m]) => m === k), e = errOf(k)
                return (
                  <g key={k} transform={`translate(${pts[k][0]} ${pts[k][1]})`}>
                    <circle r={7 * r} fill="#000" stroke={e != null && e > 12 ? '#ef4444' : '#facc15'} strokeWidth={2 * r} />
                    <text y={3.5 * r} textAnchor="middle" fontSize={10 * r} fontWeight={700} fill="#fff">{i + 1}</text>
                  </g>
                )
              })}
            </svg>
          )}
          {loupe && img && cur < SPOTS.length && (   // magnifier: the far corners are a few pixels on a panorama
            <div className="pp-loupe" style={{
              left: loupe.x - LOUPE / 2, top: loupe.y - LOUPE - 14, width: LOUPE, height: LOUPE, backgroundImage: `url(${src})`,
              backgroundSize: `${loupe.r.width * ZOOM}px ${loupe.r.height * ZOOM}px`,
              backgroundPosition: `${LOUPE / 2 - loupe.x * ZOOM}px ${LOUPE / 2 - loupe.y * ZOOM}px`,
            }} />
          )}
        </div>
        <div className="pp-row">
          <ol className="pp-spots small">
            {SPOTS.map(([k, label], i) => {
              const e = errOf(k)
              return (
                <li key={k} className={`${i === cur ? 'on' : ''} ${pts[k] ? 'set' : ''}`}>
                  <button className="linkish" onClick={() => setCur(i)}><b>{i + 1}</b> {label}</button>
                  {e != null && e > 12 && <span className="bad"> {Math.round(e)} px off: check it</span>}
                  {pts[k] && <button className="ghost" onClick={() => { const { [k]: _, ...rest } = pts; setPts(rest); setCur(i) }} aria-label={`Remove ${label}`}>×</button>}
                </li>
              )
            })}
          </ol>
          <div className="pp-side">
            <label className="check"><input type="checkbox" checked={known} onChange={e => setKnown(e.target.checked)} /> I know the pitch size</label>
            {known
              ? <span className="size"><input type="number" min={30} max={120} step={0.5} value={size[0]} onChange={e => setSize([Number(e.target.value), size[1]])} aria-label="Length in metres" /> ×
                <input type="number" min={20} max={90} step={0.5} value={size[1]} onChange={e => setSize([size[0], Number(e.target.value)])} aria-label="Width in metres" /> m</span>
              : fit && <span className="muted small">Measured: {fit.L} × {fit.W} m</span>}
            {error && <p className="error small" role="alert">{error}</p>}
            <button className="primary" disabled={!fit || busy} onClick={save}>{busy ? 'Saving…' : 'Start processing'}</button>
          </div>
        </div>
      </div>
    </dialog>
  )
}
