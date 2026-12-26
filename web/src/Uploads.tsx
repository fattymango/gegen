import { useEffect, useRef, useState } from 'react'
import { api, uploadLensFile, uploadVideo, type Job } from './api'
import PanoPitchDialog from './PanoPitchDialog'

const ACTIVE = new Set(['uploading', 'queued', 'running'])
const mb = (b?: number) => b == null ? '' : b > 1e9 ? `${(b / 1e9).toFixed(1)} GB` : `${Math.round(b / 1e6)} MB`
const dur = (s: number) => s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min` : s >= 60 ? `${Math.round(s / 60)} min` : `${Math.max(1, Math.round(s))} s`
const clockLen = (s: number) => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, '0')}`

/** Upload a match video and follow its automatic processing. Calls onReady when a match lands in the library. */
export default function Uploads({ onReady }: { onReady: () => void }) {
  const [jobs, setJobs] = useState<Job[]>([])
  const [file, setFile] = useState<File | null>(null)
  const [title, setTitle] = useState('')
  const [date, setDate] = useState('')
  const [sending, setSending] = useState<{ name: string; f: number; abort: () => void } | null>(null)
  const [error, setError] = useState('')
  const [over, setOver] = useState(false)
  const [mode, setMode] = useState<'single' | 'pano' | 'rig'>('single')
  const [marking, setMarking] = useState<Job | null>(null)
  const [lenses, setLenses] = useState<{ left: File[]; right: File[] }>({ left: [], right: [] })
  const input = useRef<HTMLInputElement>(null)
  const seenDone = useRef(new Set<string>())

  const refresh = () => api.jobs().then(js => {
    setJobs(js)
    const fresh = js.filter(j => j.state === 'done' && !seenDone.current.has(j.id))
    fresh.forEach(j => seenDone.current.add(j.id))
    if (fresh.length) onReady()
  }).catch(() => {})
  const busy = jobs.some(j => ACTIVE.has(j.state)) || !!sending
  useEffect(() => {
    api.jobs().then(js => { js.filter(j => j.state === 'done').forEach(j => seenDone.current.add(j.id)); setJobs(js) }).catch(() => {})
  }, [])
  useEffect(() => {   // poll quickly while something is processing
    const t = window.setInterval(refresh, busy ? 1500 : 15000)
    return () => window.clearInterval(t)
  })   // eslint-disable-line react-hooks/exhaustive-deps

  const pick = (f: File | undefined) => {
    if (!f) return
    if (!f.type.startsWith('video/') && !/\.(mp4|mov|mkv|avi|m4v|webm)$/i.test(f.name)) { setError(`${f.name} isn't a video file.`); return }
    setError(''); setFile(f); setTitle(f.name.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').trim())
  }
  const start = async () => {
    if (!file) return
    const up = uploadVideo(file, { title: title.trim() || undefined, played_on: date || undefined, kind: mode === 'pano' ? 'pano' : undefined }, f => setSending(s => s && { ...s, f }))
    setSending({ name: file.name, f: 0, abort: up.abort })
    setFile(null)
    try { await up.done; await refresh() } catch (e) { setError(String((e as Error).message ?? e)) } finally { setSending(null) }
  }
  const isVideo = (f: File) => f.type.startsWith('video/') || /\.(mp4|mov|mkv|avi|m4v|webm)$/i.test(f.name)
  const pickLens = (lens: 'left' | 'right', fs: FileList | null) => {
    const files = [...(fs ?? [])]
    const bad = files.find(f => !isVideo(f))
    if (bad) { setError(`${bad.name} isn't a video file.`); return }
    setError('')
    // a camera splits a long recording into numbered files: their names sort in recording order
    setLenses(l => ({ ...l, [lens]: files.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true })) }))
    if (!title && files[0]) setTitle('Two-lens match')
  }
  const startRig = async () => {
    const all = [...lenses.left.map((f, i) => ['left', i, f] as const), ...lenses.right.map((f, i) => ['right', i, f] as const)]
    const total = all.reduce((a, [, , f]) => a + f.size, 0)
    let sent = 0, abort = () => {}, stopped = false
    setSending({ name: `${all.length} lens files`, f: 0, abort: () => { stopped = true; abort() } })
    try {
      const job = await api.newRigUpload({ left: lenses.left.map(f => f.name), right: lenses.right.map(f => f.name), title: title.trim() || undefined, played_on: date || undefined })
      for (const [lens, i, f] of all) {   // one at a time: the disk writes one file well, several badly
        if (stopped) throw new Error('upload cancelled')
        const up = uploadLensFile(job.id, lens, i, f, x => setSending(s => s && { ...s, name: `${lens} lens: ${f.name}`, f: (sent + x * f.size) / total }))
        abort = up.abort
        await up.done
        sent += f.size
      }
      await api.startRigUpload(job.id)
      setLenses({ left: [], right: [] }); setTitle(''); setMode('single')
      await refresh()
    } catch (e) { setError(String((e as Error).message ?? e)) } finally { setSending(null) }
  }
  const act = (p: Promise<unknown>) => p.then(refresh).catch(e => setError(String(e.message ?? e)))
  const shown = queueOrder(jobs.filter(j => j.state !== 'uploading'))
  const waiting = shown.filter(j => j.state === 'queued')

  return (
    <div className="uploads">
      <section className={`card dropzone ${over ? 'over' : ''}`} aria-label="Upload a match"
               onDragOver={e => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)}
               onDrop={e => { e.preventDefault(); setOver(false); mode !== 'rig' && pick(e.dataTransfer.files[0]) }}>
        <input ref={input} type="file" accept="video/*,.mp4,.mov,.mkv,.m4v" hidden onChange={e => { pick(e.target.files?.[0]); e.target.value = '' }} />
        {!file && !sending && (
          <div className="dz-mode" role="radiogroup" aria-label="What was the match filmed with?">
            <button role="radio" aria-checked={mode === 'single'} className={mode === 'single' ? 'on' : ''} onClick={() => setMode('single')}>Follow cam (Veo)</button>
            <button role="radio" aria-checked={mode === 'pano'} className={mode === 'pano' ? 'on' : ''} onClick={() => setMode('pano')}>Panorama or fixed camera</button>
            <button role="radio" aria-checked={mode === 'rig'} className={mode === 'rig' ? 'on' : ''} onClick={() => setMode('rig')}>Two lenses (left + right)</button>
          </div>
        )}
        {!file && !sending && mode === 'rig' && (
          <form className="dz-form rig" onSubmit={e => { e.preventDefault(); startRig() }}>
            <p className="muted small span">Two cameras side by side on one mast, one filming each half. Pick each lens's video files; a long recording split into several files is fine. Gegen lines them up, finds the pitch and does the rest.</p>
            {(['left', 'right'] as const).map(lens => (
              <label key={lens}>{lens === 'left' ? 'Left lens' : 'Right lens'} <span className="muted">(the camera filming the {lens} half)</span>
                <input type="file" accept="video/*,.mp4,.mov,.mkv,.m4v" multiple onChange={e => { pickLens(lens, e.target.files); e.target.value = '' }} />
                {lenses[lens].length > 0 && <span className="muted small">{lenses[lens].map(f => `${f.name} (${mb(f.size)})`).join(' → ')}</span>}
              </label>
            ))}
            <label>Match name<input value={title} onChange={e => setTitle(e.target.value)} maxLength={120} /></label>
            <label>Date <span className="muted">(optional)</span><input type="date" value={date} onChange={e => setDate(e.target.value)} /></label>
            <div className="dz-actions">
              <button type="button" className="ghost" onClick={() => { setMode('single'); setLenses({ left: [], right: [] }) }}>Cancel</button>
              <button className="primary" disabled={!lenses.left.length || !lenses.right.length}>Start processing</button>
            </div>
          </form>
        )}
        {!file && !sending && mode !== 'rig' && (
          <div className="dz-empty">
            <span className="dz-icon" aria-hidden><svg className="i" viewBox="0 0 16 16"><path d="M8 11V2.5M4.5 6L8 2.5 11.5 6M2.5 10.5v2a1 1 0 0 0 1 1h9a1 1 0 0 0 1-1v-2" /></svg></span>
            <div>
              <h2>Add a match</h2>
              {mode === 'pano'
                ? <p>Drop a panorama or a video from a camera that never moves, or <button className="linkish" onClick={() => input.current?.click()}>choose a file</button>. You mark a few pitch spots once, then Gegen does the rest.</p>
                : <p>Drop your Veo video here, or <button className="linkish" onClick={() => input.current?.click()}>choose a file</button>. Gegen finds the players, the ball and the pitch by itself.</p>}
            </div>
            <button className="primary" onClick={() => input.current?.click()}>Upload video</button>
          </div>
        )}
        {file && (
          <form className="dz-form" onSubmit={e => { e.preventDefault(); start() }}>
            <div className="dz-file"><b>{file.name}</b><span className="muted">{mb(file.size)}</span></div>
            <label>Match name<input value={title} onChange={e => setTitle(e.target.value)} maxLength={120} /></label>
            <label>Date <span className="muted">(optional)</span><input type="date" value={date} onChange={e => setDate(e.target.value)} /></label>
            <div className="dz-actions">
              <button type="button" className="ghost" onClick={() => setFile(null)}>Cancel</button>
              <button className="primary">Start processing</button>
            </div>
          </form>
        )}
        {sending && (
          <div className="dz-sending" role="status">
            <div className="job-top"><b>Uploading {sending.name}</b><span className="num">{Math.round(sending.f * 100)}%</span>
              <button className="ghost" onClick={sending.abort}>Cancel</button></div>
            <div className="bar"><i style={{ width: `${sending.f * 100}%` }} /></div>
          </div>
        )}
        {error && <p className="error small" role="alert">{error}</p>}
      </section>

      {shown.map(j => j.state === 'queued'
        ? <QueuedCard key={j.id} job={j} place={waiting.indexOf(j)} running={shown.some(x => x.state === 'running')} onCancel={() => act(api.cancelJob(j.id))} />
        : <JobCard key={j.id} job={j} onCancel={() => act(api.cancelJob(j.id))} onRetry={() => act(api.retryJob(j.id))}
                   onDismiss={() => act(api.dismissJob(j.id))} onMark={() => setMarking(j)} />)}
      {marking && <PanoPitchDialog job={marking} onClose={() => setMarking(null)} onSaved={refresh} />}
    </div>
  )
}

/** The match being processed first, then the queue in the order it will run (oldest first), then finished ones, newest first. */
export function queueOrder(jobs: Job[]): Job[] {
  const rank = (j: Job) => j.state === 'running' ? 0 : j.state === 'queued' ? 1 : 2
  return [...jobs].sort((a, b) => rank(a) - rank(b) || (rank(a) === 1 ? a.created - b.created : b.created - a.created))
}

const ordinal = (n: number) => `${n}${n % 10 === 1 && n % 100 !== 11 ? 'st' : n % 10 === 2 && n % 100 !== 12 ? 'nd' : n % 10 === 3 && n % 100 !== 13 ? 'rd' : 'th'}`

/** A match waiting its turn: one line with its place in the queue. */
function QueuedCard({ job: j, place, running, onCancel }: { job: Job; place: number; running: boolean; onCancel: () => void }) {
  const info = j.video_info
  const when = place === 0 ? (running ? 'Next up' : 'Starting…') : `${ordinal(place + 1)} in line`
  return (
    <section className="card job queued compact" aria-label={`${j.title}: ${when}`}>
      <div className="job-top">
        <span className="qpos num" aria-hidden>{place + 1}</span>
        <div className="job-title">
          <b>{j.title}</b>
          <span className="muted small">{j.filename}{j.size ? ` · ${mb(j.size)}` : ''}{info ? ` · ${clockLen(info.duration_s)}` : ''}</span>
        </div>
        <span className="pill queued">{when}</span>
        <button className="ghost" onClick={onCancel}>Cancel</button>
      </div>
    </section>
  )
}

/** For the top bar on every page: the match being processed and how many wait after it; links to the Matches page. */
export function ProcessingBadge() {
  const [jobs, setJobs] = useState<Job[]>([])
  const active = jobs.filter(j => j.state === 'running' || j.state === 'queued')
  useEffect(() => {
    const load = () => api.jobs().then(setJobs).catch(() => {})
    load()
    const t = window.setInterval(load, active.length ? 2000 : 15000)
    return () => window.clearInterval(t)
  }, [active.length])
  if (!active.length) return null
  const run = jobs.find(j => j.state === 'running'), waiting = active.length - (run ? 1 : 0)
  const pct = run ? Math.round(run.progress * 100) : 0
  return (
    <a className="procbadge" href="#/" title={run ? `Processing ${run.title}` : 'Matches waiting to be processed'}>
      <i className="spin" aria-hidden />
      {run ? <>Processing <b className="num">{pct}%</b></> : 'Starting…'}
      {waiting > 0 && <span className="muted">· {waiting} waiting</span>}
      {run && <span className="mini" aria-hidden><i style={{ width: `${pct}%` }} /></span>}
    </a>
  )
}

function JobCard({ job: j, onCancel, onRetry, onDismiss, onMark }: { job: Job; onCancel: () => void; onRetry: () => void; onDismiss: () => void; onMark: () => void }) {
  const [details, setDetails] = useState(false)
  const [now, setNow] = useState(Date.now() / 1000)
  useEffect(() => { if (j.state !== 'running') return; const t = window.setInterval(() => setNow(Date.now() / 1000), 1000); return () => window.clearInterval(t) }, [j.state])
  const cur = j.stages.find(s => s.key === j.stage)
  const pct = Math.round(j.progress * 100)
  const elapsed = j.started ? (j.finished ?? now) - j.started : 0
  const status = { uploading: 'Uploading', queued: 'Waiting', running: 'Processing', needs_pitch: 'Needs you', done: 'Ready', failed: 'Stopped', cancelled: 'Cancelled' }[j.state]
  const info = j.video_info
  return (
    <section className={`card job ${j.state}`} aria-label={`${j.title}: ${status}`}>
      <div className="job-top">
        <div className="job-title">
          <b>{j.title}</b>
          <span className="muted small">{j.filename}{j.size ? ` · ${mb(j.size)}` : ''}{info ? ` · ${clockLen(info.duration_s)} · ${info.height}p` : ''}</span>
        </div>
        <span className={`pill ${j.state}`}>{status}</span>
      </div>

      {j.state !== 'done' && (
        <>
          <div className="bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct} aria-label="Overall progress">
            <i style={{ width: `${Math.max(pct, j.state === 'running' ? 1 : 0)}%` }} />
          </div>
          <div className="job-now">
            {j.state === 'running' && cur ? <span><b>{cur.label}</b> · {cur.detail}</span>
              : j.state === 'queued' ? <span>Waiting for the match before it to finish.</span>
              : j.state === 'failed' ? <span className="error">{j.error}</span>
              : <span>{j.message}</span>}
            <span className="num muted">
              {j.state === 'running' && `${pct}%${j.eta_s != null ? ` · about ${dur(j.eta_s)} left` : ''} · ${dur(elapsed)} so far`}
            </span>
          </div>
        </>
      )}
      {j.state === 'done' && <p className="job-now"><span>Processed in {dur(elapsed)}. Everything below is ready to explore.</span></p>}

      <ol className="steps">
        {j.stages.map(s => (
          <li key={s.key} className={s.state}>
            <span className="dot" aria-hidden>{s.state === 'done' ? <svg className="i" viewBox="0 0 16 16"><path d="M3.5 8.5l3 3 6-7" /></svg>
              : s.state === 'failed' ? '!' : s.state === 'skipped' ? '–' : s.state === 'running' ? <i className="spin" /> : null}</span>
            <span className="lbl">{s.label}</span>
            {s.state === 'skipped' && <span className="muted small">skipped</span>}
            {s.state === 'running' && s.progress > 0 && <span className="num muted">{Math.round(s.progress * 100)}%</span>}
            {s.started && s.finished && <span className="num muted">{dur(s.finished - s.started)}</span>}
          </li>
        ))}
      </ol>

      {j.warnings.length > 0 && <ul className="warns">{j.warnings.map(w => <li key={w}>{w}</li>)}</ul>}

      <div className="job-actions">
        {j.log.length > 0 && <button className="ghost" aria-expanded={details} onClick={() => setDetails(x => !x)}>{details ? 'Hide details' : 'Details'}</button>}
        <span className="spacer" />
        {(j.state === 'running' || j.state === 'queued' || j.state === 'needs_pitch') && <button onClick={onCancel}>Cancel</button>}
        {j.state === 'needs_pitch' && <button className="primary" onClick={onMark}>Mark the pitch</button>}
        {(j.state === 'failed' || j.state === 'cancelled') && <><button className="ghost" onClick={onDismiss}>Dismiss</button><button className="primary" onClick={onRetry}>Retry</button></>}
        {j.state === 'done' && <><button className="ghost" onClick={onDismiss}>Dismiss</button>
          {j.match_id && <a className="btn primary" href={`#/match/${j.match_id}`}>Open match</a>}</>}
      </div>
      {details && <pre className="job-log">{j.log.join('\n')}</pre>}
    </section>
  )
}
