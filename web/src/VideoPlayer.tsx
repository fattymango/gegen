import { straightView, type PanoAngles } from './straight'
import { useCallback, useEffect, useRef, useState, type RefObject } from 'react'
import { api, clock, EVENT_KINDS, SHARE, type Match, type MatchEvent } from './api'
import type { Player } from './api'
import TacticalView, { DEFAULT_OPTIONS, type TacticalOptions } from './TacticalView'
import { L, W } from './Pitch'
import { useDrawing } from './Draw'
import ShotPrompt from './ShotPrompt'
import VideoTagger from './VideoTagger'

type Props = {
  match: Match; media: string; setMedia: (k: string) => void
  video: RefObject<HTMLVideoElement | null>; onChanged: () => void; onPick: (p: Player) => void
  events: MatchEvent[]   // passes, tackles, ...: marked on the progress line like shots
}
const SPEEDS = [0.5, 1, 1.5, 2]
const FRAME_S = 1 / 25
const IDLE_MS = 2500   // controls fade out after this long without the mouse moving while playing
const PROMPT_AFTER_S = 2.5   // ask about an unreviewed shot once it has played out...
const PROMPT_WINDOW_S = 4    // ...if playback passes through this window after it (seeking far past it doesn't ask)
// Follow view: the panorama shown this many times the player's height, more when the play is far away (it looks
// smaller there), as a camera operator zooms: from the play's height in the picture (0 = top)
// zoom by how far away the play is (fy: 0 top of the picture); 2x at most so the whole move stays in shot (3x lost
// the ball on long passes, 2.5x cut the far touchline off)
const followZoom = (fy: number) => Math.min(2, Math.max(1.4, 2.6 - 2.4 * fy))
const FOLLOW_AT = 0.6   // the play sits a little below the middle, leaving room for the far side of it

const Ico = ({ d, fill }: { d: string; fill?: boolean }) => (
  <svg className="i" viewBox="0 0 16 16" aria-hidden style={fill ? { fill: 'currentColor', stroke: 'none' } : undefined}><path d={d} /></svg>
)
const I = {
  play: 'M4 2.5l9.5 5.5L4 13.5z', pause: 'M4 2.5h3v11H4zM9 2.5h3v11H9z',
  back: 'M3 8a5 5 0 1 0 1.5-3.5M3 2v3h3', fwd: 'M13 8a5 5 0 1 1-1.5-3.5M13 2v3h-3',
  prev: 'M10 3L5 8l5 5', next: 'M6 3l5 5-5 5',
  vol: 'M2 6v4h3l4 3V3L5 6zM11.5 5.5a3.5 3.5 0 0 1 0 5', mute: 'M2 6v4h3l4 3V3L5 6zM11 6l4 4M15 6l-4 4',
  full: 'M2 6V2h4M14 6V2h-4M2 10v4h4M14 10v4h-4', exit: 'M6 2v4H2M10 2v4h4M6 14v-4H2M10 14v-4h4',
}

type Box = { x: number; y: number; w: number }

/** A small window over the player the user can drag and resize, kept per browser (localStorage key).
 * aspect = width / height; place = where it sits until first moved; onClick = a plain click (no drag) on it. */
function useFloat(key: string, player: RefObject<HTMLDivElement | null>, aspect: number,
                  place: (bw: number, bh: number, w: number, h: number) => { x: number; y: number }, onClick?: () => void) {
  const [saved, setSaved] = useState<Box | null>(() => {
    try { return JSON.parse(localStorage.getItem(key) ?? 'null') } catch { return null }
  })
  const drag = useRef<{ mode: 'move' | 'size'; px: number; py: number; x: number; y: number; w: number; moved: boolean; to?: Box } | null>(null)
  const bw = player.current?.clientWidth ?? 960, bh = player.current?.clientHeight ?? 540
  const w0 = saved?.w ?? Math.max(180, bw * 0.26)
  const b0 = saved ?? { ...place(bw, bh, w0, w0 / aspect), w: w0 }
  const w = Math.min(Math.max(b0.w, 160), bw * 0.8), h = w / aspect
  const x = Math.min(Math.max(b0.x, 0), Math.max(0, bw - w)), y = Math.min(Math.max(b0.y, 0), Math.max(0, bh - h))
  const start = (mode: 'move' | 'size') => (e: React.PointerEvent<HTMLElement>) => {
    e.stopPropagation()
    if (mode === 'size') e.currentTarget.setPointerCapture(e.pointerId)
    drag.current = { mode, px: e.clientX, py: e.clientY, x, y, w, moved: false }
  }
  const move = (e: React.PointerEvent<HTMLElement>) => {
    const g = drag.current
    if (!g) return
    const dx = e.clientX - g.px, dy = e.clientY - g.py
    if (!g.moved && Math.abs(dx) + Math.abs(dy) > 4) {   // a drag, not a click: from now on the window follows the pointer
      g.moved = true
      e.currentTarget.setPointerCapture(e.pointerId)
    }
    g.to = g.mode === 'move' ? { x: g.x + dx, y: g.y + dy, w: g.w } : { x: g.x, y: g.y, w: g.w + dx }
    setSaved(g.to)
  }
  const end = () => {
    const g = drag.current
    drag.current = null
    if (!g) return
    if (g.moved && g.to && w > 0) localStorage.setItem(key, JSON.stringify(g.to))   // never keep a size taken while the player had none
    else if (g.mode === 'move') onClick?.()
  }
  return { x, y, w, h, start, move, end }
}

const isTyping = (el: EventTarget | null) => el instanceof HTMLElement && !!el.closest('input, select, textarea, dialog[open]')

export default function VideoPlayer({ match: m, media, setMedia, video, onChanged, onPick, events }: Props) {
  // tactical mode draws the pitch from tracking data; the last real video keeps playing as a small picture-in-picture
  const tactical = media === 'tactical'
  const lastSource = useRef(m.media.includes('annotated') ? 'annotated' : m.media[0])
  if (!tactical) lastSource.current = media
  const source = lastSource.current
  const [opts, setOpts] = useState<TacticalOptions>(DEFAULT_OPTIONS)
  const [pipOn, setPipOn] = useState(true)
  const [draw, setDraw] = useState(() => !matchMedia('(max-width: 640px)').matches)   // off on phones: the tools take half the screen
  const drawing = useDrawing(m.id, m.duration_min * 60)
  // the tactical board laid over the Original / Review video (needs tracking data); on or off is kept per browser
  const canBoard = m.media.includes('tactical')
  const [board, setBoard] = useState(() => localStorage.getItem('boardOverlay') === 'on')
  const showBoard = board && canBoard && !tactical
  const setBoardOn = (on: boolean) => { setBoard(on); localStorage.setItem('boardOverlay', on ? 'on' : 'off') }
  // Follow: a camera that never moves shows the whole pitch small; zoom in on the play and move with it, as a
  // camera operator would (from the run's focus track: the ball where seen, else the middle of the players)
  const canFollow = !!m.fixed_camera && !tactical
  const [followOn, setFollowOn] = useState(() => localStorage.getItem('follow') === 'on')
  const follow = followOn && canFollow
  const setFollow = (on: boolean) => { setFollowOn(on); localStorage.setItem('follow', on ? 'on' : 'off') }
  const focusTrack = useRef<{ step: number; points: [number, number, number][]; pano?: PanoAngles | null } | null>(null)
  const straight = useRef<HTMLCanvasElement>(null)
  const [straightOn, setStraightOn] = useState(false)   // drawn straight (WebGL) rather than as a crop of the curved panorama
  useEffect(() => {
    if (!follow || focusTrack.current) return
    api.focus(m.id).then(f => { focusTrack.current = f; setStraightOn(!!f.pano) }).catch(() => setFollowOn(false))
  }, [follow, m.id])
  useEffect(() => {   // move the zoomed video every frame (straight on the element: no React render per frame)
    const v = video.current
    if (!follow || !v) return
    let raf = 0, view: ReturnType<typeof straightView> | undefined
    const tick = () => {
      raf = requestAnimationFrame(tick)
      const f = focusTrack.current, b = box.current
      if (!f || !b || !v.videoWidth) return
      if (view === undefined && f.pano && straight.current) {
        try { view = straightView(straight.current, v, f.pano) } catch { view = null }
        if (!view) setStraightOn(false)
      }
      const i = Math.min(Math.max(v.currentTime / f.step, 0), f.points.length - 1), a = Math.floor(i), c = Math.min(a + 1, f.points.length - 1)
      const fx = f.points[a][1] + (f.points[c][1] - f.points[a][1]) * (i - a), fy = f.points[a][2] + (f.points[c][2] - f.points[a][2]) * (i - a)
      const bw = b.clientWidth, bh = bw * 9 / 16, hh = bh * followZoom(fy), ww = hh * v.videoWidth / v.videoHeight
      const left = ww <= bw ? (bw - ww) / 2 : Math.min(0, Math.max(bw - ww, bw / 2 - fx * ww))
      const top = Math.min(0, Math.max(bh - hh, bh * FOLLOW_AT - fy * hh))
      Object.assign(v.style, { width: `${ww}px`, height: `${hh}px`, left: `${left}px`, top: `${top}px` })
      view?.((bw / 2 - left) / ww, (bh / 2 - top) / hh, f.pano!.down * bh / hh)
    }
    tick()
    return () => { cancelAnimationFrame(raf); Object.assign(v.style, { width: '', height: '', left: '', top: '' }) }
  }, [follow, video, source, straightOn])
  // switching Original / Annotated remounts the <video>: carry the moment and play state across
  const carry = useRef<{ t: number; play: boolean } | null>(null)
  const switchTo = (k: string) => {
    const v = video.current
    if (v) carry.current = { t: v.currentTime, play: !v.paused }
    setMedia(k)
  }
  const box = useRef<HTMLDivElement>(null)
  // the floating windows are placed in px of the player box: lay them out again whenever it changes size
  const [, relayout] = useState(0)
  useEffect(() => {
    const el = box.current
    if (!el) return
    const ro = new ResizeObserver(() => relayout(n => n + 1))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  const bar = useRef<HTMLDivElement>(null)
  const [playing, setPlaying] = useState(false)
  const [t, setT] = useState(0)
  const [dur, setDur] = useState(m.duration_min * 60)
  const [speed, setSpeed] = useState(1)
  const [muted, setMuted] = useState(false)
  const [volume, setVolume] = useState(1)
  const [full, setFull] = useState(false)
  const [idle, setIdle] = useState(false)
  const [hover, setHover] = useState<{ x: number; t: number } | null>(null)
  const [tagging, setTagging] = useState(false)
  const [promptId, setPromptId] = useState<number | null>(null)
  const [asking, setAsking] = useState(() => localStorage.getItem('askShots') !== 'off')
  const [hidden, setHidden] = useState<string[]>(() => JSON.parse(localStorage.getItem('hiddenEvents') ?? '[]'))   // kinds left off the progress line
  const later = useRef(new Set<number>())   // shots put off with 'Later' during this visit
  const timer = useRef<number | undefined>(undefined)

  const toggle = useCallback(() => { const el = video.current; if (el) (el.paused ? el.play() : el.pause()) }, [video])
  const seek = useCallback((to: number) => { const el = video.current; if (el) el.currentTime = Math.max(0, Math.min(to, el.duration || to)) }, [video])
  const step = useCallback((d: number) => { const el = video.current; if (el) seek(el.currentTime + d) }, [video, seek])
  const frame = useCallback((d: number) => { const el = video.current; if (el) { el.pause(); seek(el.currentTime + d * FRAME_S) } }, [video, seek])
  const [fillWindow, setFillWindow] = useState(false)   // fallback where the browser refuses real full screen
  const fullscreen = useCallback(() => {
    if (document.fullscreenElement) { document.exitFullscreen(); return }
    if (fillWindow) { setFillWindow(false); return }
    const el = box.current
    if (!el?.requestFullscreen) { setFillWindow(true); return }
    el.requestFullscreen().catch(() => setFillWindow(true))
    window.setTimeout(() => { if (!document.fullscreenElement) setFillWindow(true) }, 600)   // some embedded browsers never answer
  }, [fillWindow])
  useEffect(() => {
    if (!fillWindow) return
    const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') setFillWindow(false) }
    window.addEventListener('keydown', esc)
    return () => window.removeEventListener('keydown', esc)
  }, [fillWindow])

  const wake = useCallback(() => {
    setIdle(false)
    window.clearTimeout(timer.current)
    timer.current = window.setTimeout(() => setIdle(true), IDLE_MS)
  }, [])
  useEffect(() => () => window.clearTimeout(timer.current), [])
  useEffect(() => {
    const on = () => setFull(document.fullscreenElement === box.current)
    document.addEventListener('fullscreenchange', on)
    return () => document.removeEventListener('fullscreenchange', on)
  }, [])
  useEffect(() => { const el = video.current; if (el) { el.playbackRate = speed } }, [speed, media, video])
  useEffect(() => { const el = video.current; if (el) { el.muted = muted; el.volume = volume } }, [muted, volume, media, video])

  // player shortcuts (S / G / Esc for tagging live in VideoTagger)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey || isTyping(e.target)) return
      const k = e.key
      if (k === ' ' || k === 'k') { if (e.target instanceof HTMLButtonElement && k === ' ') return; e.preventDefault(); toggle() }
      else if (k === 'ArrowLeft' || k === 'j') { e.preventDefault(); step(-5) }
      else if (k === 'ArrowRight' || k === 'l') { e.preventDefault(); step(5) }
      else if (k === ',') frame(-1)
      else if (k === '.') frame(1)
      else if (k === 'f') fullscreen()
      else if (k === 'm') setMuted(x => !x)
      else return
      wake()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [toggle, step, frame, fullscreen, wake])

  const at = (clientX: number) => {
    const r = bar.current!.getBoundingClientRect()
    const x = Math.max(0, Math.min(clientX - r.left, r.width))
    return { x, t: (x / r.width) * dur }
  }
  const drag = (e: React.PointerEvent) => {
    bar.current!.setPointerCapture(e.pointerId)
    seek(at(e.clientX).t)
  }
  const shots = m.shots.filter(s => s.review !== 'rejected')
  const pct = (x: number) => `${Math.min(100, (100 * x) / Math.max(dur, 1))}%`
  const showControls = !playing || !idle || tagging || hover !== null || promptId !== null
  const prompted = m.shots.find(s => s.id === promptId && s.review === null)
  const checkPrompt = (now: number) => {
    if (!asking || promptId !== null || tagging) return
    const s = m.shots.find(x => x.review === null && !later.current.has(x.id)
      && now >= x.t + PROMPT_AFTER_S && now < x.t + PROMPT_AFTER_S + PROMPT_WINDOW_S)
    if (s) { video.current?.pause(); setPromptId(s.id) }
  }
  const resume = () => { setPromptId(null); video.current?.play() }
  // the video on the tactical board, and the board over the video: drag to move, corner to resize (px in the player box)
  const pip = useFloat('pipBox', box, 16 / 9, (bw, bh, w, h) => ({ x: bw - w - 14, y: bh - h - 84 }), () => switchTo(source))
  const brd = useFloat('boardBox', box, (L + 4) / (W + 4), (_bw, bh, _w, h) => ({ x: 14, y: bh - h - 84 }))
  const setAsk = (on: boolean) => { setAsking(on); localStorage.setItem('askShots', on ? 'on' : 'off') }
  const showKind = (k: string, on: boolean) => {
    const h = on ? hidden.filter(x => x !== k) : [...hidden, k]
    setHidden(h); localStorage.setItem('hiddenEvents', JSON.stringify(h))
  }
  const kinds = Object.keys(EVENT_KINDS).filter(k => events.some(e => e.kind === k))
  const shownKinds = kinds.filter(k => !hidden.includes(k))
  const shotName = (o: string) => o === 'goal' ? 'Goal' : o === 'saved' ? 'Shot, saved' : 'Shot'

  return (
    <div ref={box} className={`player ${tactical ? 'tactical-mode' : ''} ${full || fillWindow ? 'is-full' : ''} ${fillWindow ? 'fill-window' : ''} ${showControls ? '' : 'idle'}`} onMouseMove={wake}
         onMouseLeave={() => setHover(null)}>
      {tactical && <TacticalView match={m} video={video} options={opts} onPick={onPick} drawing={drawing} draw={draw} />}
      {follow && <div className="follow-space" aria-hidden />}
      <video ref={video} key={source} src={api.video(m.id, source)} preload="metadata" playsInline
             className={tactical ? (pipOn ? 'pip' : 'pip hidden') : follow ? (straightOn ? 'follow under' : 'follow') : undefined}
             style={tactical ? { left: pip.x, top: pip.y, width: pip.w, height: pip.h, right: 'auto', bottom: 'auto' } : undefined}
             onClick={tactical ? undefined : toggle} onDoubleClick={tactical ? undefined : fullscreen}
             onPointerDown={tactical ? pip.start('move') : undefined} onPointerMove={tactical ? pip.move : undefined}
             onPointerUp={tactical ? pip.end : undefined}
             title={tactical ? 'Drag to move · corner to resize · click to go back to the video' : undefined}
             onPlay={() => { setPlaying(true); wake() }} onPause={() => setPlaying(false)}
             onTimeUpdate={e => { setT(e.currentTarget.currentTime); checkPrompt(e.currentTarget.currentTime) }}
             onLoadedMetadata={e => {
               const el = e.currentTarget
               setDur(el.duration || dur); el.playbackRate = speed
               if (carry.current) { el.currentTime = carry.current.t; if (carry.current.play) el.play(); carry.current = null }
             }} />
      {follow && straightOn && <canvas ref={straight} className="follow-straight" aria-hidden />}

      {tactical && pipOn && (
        <span className="pip-resize" style={{ left: pip.x + pip.w - 18, top: pip.y + pip.h - 18 }} title="Drag to resize"
              onPointerDown={pip.start('size')} onPointerMove={pip.move} onPointerUp={pip.end} aria-hidden />
      )}

      {showBoard && (
        <div className="board-overlay" style={{ left: brd.x, top: brd.y, width: brd.w }}
             onPointerDown={brd.start('move')} onPointerMove={brd.move} onPointerUp={brd.end}
             title="Drag to move · corner to resize · Board off at the top to hide">
          <TacticalView match={m} video={video} options={opts} onPick={onPick} drawing={drawing} />
          <span className="pip-resize" style={{ right: 0, bottom: 0 }} title="Drag to resize"
                onPointerDown={brd.start('size')} onPointerMove={brd.move} onPointerUp={brd.end} aria-hidden />
        </div>
      )}

      {tactical && (
        <div className="tac-options" role="group" aria-label="Tactical view options">
          <div className="seg dark" role="group" aria-label="View">
            {(['players', 'tracker'] as const).map(k => (
              <button key={k} aria-pressed={opts.mode === k} onClick={() => setOpts(o => ({ ...o, mode: k }))}>{k === 'players' ? 'Players' : 'Match tracker'}</button>
            ))}
          </div>
          {opts.mode === 'players' && <>
          <div className="seg dark" role="group" aria-label="Labels">
            {(['numbers', 'names', 'none'] as const).map(k => (
              <button key={k} aria-pressed={opts.labels === k} onClick={() => setOpts(o => ({ ...o, labels: k }))}>{k === 'none' ? 'No labels' : k[0].toUpperCase() + k.slice(1)}</button>
            ))}
          </div>
          <div className="seg dark" role="group" aria-label="Teams">
            {(['both', 0, 1] as const).map(k => (
              <button key={k} aria-pressed={opts.team === k} onClick={() => setOpts(o => ({ ...o, team: k }))}>{k === 'both' ? 'Both' : m.teams[k].name}</button>
            ))}
          </div>
          {([['ballTrail', 'Ball trail'], ['trails', 'Player trails'], ['shape', 'Team shape'], ['lines', 'Lines'], ['refs', 'Referees']] as const).map(([k, label]) => (
            <button key={k} className="chip" aria-pressed={opts[k]} onClick={() => setOpts(o => ({ ...o, [k]: !o[k] }))}>{label}</button>
          ))}
          </>}
          <button className="chip" aria-pressed={pipOn} onClick={() => setPipOn(x => !x)}>Video</button>
          <button className="chip draw-chip" aria-pressed={draw} onClick={() => setDraw(x => !x)} title="Draw on the board to explain a moment">✎ Draw</button>
          <button className="chip" aria-pressed={drawing.show} onClick={() => drawing.setShow(!drawing.show)}
                  title="Show saved drawings when the video reaches them">Drawings {drawing.show ? 'on' : 'off'}{drawing.scenes.length ? ` · ${drawing.scenes.length}` : ''}</button>
        </div>
      )}

      {!playing && !tagging && !tactical && !prompted && (
        <button className="big-play" onClick={toggle} aria-label="Play"><svg width="22" height="24" viewBox="0 0 20 22" aria-hidden><path d="M3 1.5l15 9.5-15 9.5z" fill="#fff" /></svg></button>
      )}

      <div className="player-top">
        <div className="seg dark" role="tablist" aria-label="Video version">
          {m.media.map(k => <button key={k} role="tab" aria-selected={media === k} onClick={() => switchTo(k)}>{k[0].toUpperCase() + k.slice(1)}</button>)}
        </div>
        {canBoard && !tactical && (
          <button className="chip board-chip" aria-pressed={board} onClick={() => setBoardOn(!board)}
                  title="Show the tactical board over the video">Board {board ? 'on' : 'off'}</button>
        )}
        {canFollow && (
          <button className="chip board-chip" aria-pressed={follow} onClick={() => setFollow(!follow)}
                  title="Zoom in on the play and follow it, like a camera operator">Follow {follow ? 'on' : 'off'}</button>
        )}
      </div>

      {!SHARE && <VideoTagger match={m} video={video} onChanged={onChanged} onOpen={setTagging} />}

      {prompted && !SHARE && (
        <ShotPrompt match={m} shot={prompted}
                    onDone={() => { onChanged(); resume() }}
                    onRewatch={() => { setPromptId(null); seek(prompted.t - 5); video.current?.play() }}
                    onLater={() => { later.current.add(prompted.id); resume() }}
                    onStopAsking={() => { setAsk(false); resume() }} />
      )}

      <div className="controls">
        <div className="scrub" ref={bar} role="slider" tabIndex={0} aria-label="Seek" aria-valuemin={0} aria-valuemax={Math.round(dur)}
             aria-valuenow={Math.round(t)} aria-valuetext={clock(t)}
             onPointerDown={drag} onPointerMove={e => { setHover(at(e.clientX)); if (e.buttons & 1) seek(at(e.clientX).t) }}
             onPointerLeave={() => setHover(null)}
             onKeyDown={e => { if (e.key === 'ArrowLeft') { e.preventDefault(); e.stopPropagation(); step(-5) } if (e.key === 'ArrowRight') { e.preventDefault(); e.stopPropagation(); step(5) } }}>
          <div className="track"><i className="played" style={{ width: pct(t) }} /></div>
          {events.filter(e => !hidden.includes(e.kind)).map(e => {   // out of the tab order: hundreds of them; the Events tab lists them
            const name = `${EVENT_KINDS[e.kind] ?? e.kind} · ${m.teams[e.side]?.name ?? ''} · ${clock(e.t)}`
            return <button key={`e${e.id}`} tabIndex={-1} className={`marker event ev-${e.kind.replace(' ', '-')}`}
                           style={{ left: pct(e.t), background: `var(--team-${e.side})` }}
                           onPointerDown={ev => ev.stopPropagation()} onClick={() => seek(e.t - 2)} aria-label={name} title={name} />
          })}
          {shots.map(s => (
            <button key={s.id} className={`marker ${s.outcome === 'goal' ? 'goal' : ''}`} style={{ left: pct(s.t), background: `var(--team-${s.side})` }}
                    onPointerDown={e => e.stopPropagation()} onClick={() => seek(s.t - 5)}
                    aria-label={`${shotName(s.outcome)} ${m.teams[s.side].name} at ${clock(s.t)}`}
                    title={`${shotName(s.outcome)} · ${m.teams[s.side].name} · ${clock(s.t)}`} />
          ))}
          {tactical && drawing.show && drawing.scenes.filter(s => s.visible).map(s => (
            <button key={`d${s.id}`} className="marker drawing" style={{ left: pct(s.t) }} onPointerDown={e => e.stopPropagation()}
                    onClick={() => { video.current?.pause(); seek(s.t) }} aria-label={`Drawing at ${clock(s.t)}`} title={`Drawing · ${clock(s.t)}`} />
          ))}
          <i className="thumb" style={{ left: pct(t) }} />
          {hover && <span className="hover-time" style={{ left: hover.x }}>{clock(hover.t)}</span>}
        </div>

        <div className="control-row">
          <button className="pc" onClick={toggle} aria-label={playing ? 'Pause' : 'Play'} title="Play / pause (Space)"><Ico d={playing ? I.pause : I.play} fill /></button>
          <button className="pc" onClick={() => step(-5)} aria-label="Back 5 seconds" title="Back 5 s (←)"><Ico d={I.back} />5</button>
          <button className="pc" onClick={() => step(5)} aria-label="Forward 5 seconds" title="Forward 5 s (→)">5<Ico d={I.fwd} /></button>
          <button className="pc frame" onClick={() => frame(-1)} aria-label="Previous frame" title="Previous frame (,)"><Ico d={I.prev} /></button>
          <button className="pc frame" onClick={() => frame(1)} aria-label="Next frame" title="Next frame (.)"><Ico d={I.next} /></button>
          <span className="pc-time num">{clock(t)} <span className="dim">/ {clock(dur)}</span></span>
          <span className="spacer" />
          {kinds.length > 0 && <details className="ev-pick">
            <summary className="pc ask" title="Choose which events are marked on the progress line">
              Events {shownKinds.length === kinds.length ? 'all' : shownKinds.length ? shownKinds.length : 'off'}</summary>
            <div role="group" aria-label="Events on the progress line">
              {kinds.map(k => (
                <label key={k}><input type="checkbox" checked={!hidden.includes(k)} onChange={e => showKind(k, e.target.checked)} />
                  {EVENT_KINDS[k]} <span className="dim">{events.filter(e => e.kind === k).length}</span></label>
              ))}
              <span className="ev-all">
                <button onClick={() => { setHidden([]); localStorage.setItem('hiddenEvents', '[]') }}>All</button>
                <button onClick={() => { setHidden(kinds); localStorage.setItem('hiddenEvents', JSON.stringify(kinds)) }}>None</button>
              </span>
            </div>
          </details>}
          {!SHARE && <button className="pc ask" aria-pressed={asking} onClick={() => setAsk(!asking)}
                  title="Ask me to confirm unreviewed shots and goals while I watch">
            Review {asking ? 'on' : 'off'}{asking && m.shots.some(s => s.review === null) ? ` · ${m.shots.filter(s => s.review === null).length}` : ''}
          </button>}
          <button className="pc mute" onClick={() => setMuted(x => !x)} aria-label={muted ? 'Unmute' : 'Mute'} title="Mute (M)"><Ico d={muted || volume === 0 ? I.mute : I.vol} /></button>
          <input className="vol" type="range" min={0} max={1} step={0.05} value={muted ? 0 : volume} aria-label="Volume"
                 onChange={e => { setVolume(Number(e.target.value)); setMuted(false) }} />
          <div className="speed" role="group" aria-label="Playback speed">
            {SPEEDS.map(s => <button key={s} className="pc" aria-pressed={speed === s} onClick={() => setSpeed(s)}>{s}×</button>)}
          </div>
          <button className="pc" onClick={fullscreen} aria-label={full || fillWindow ? 'Exit full screen' : 'Full screen'} title="Full screen (F)"><Ico d={full || fillWindow ? I.exit : I.full} /></button>
        </div>
      </div>
    </div>
  )
}
