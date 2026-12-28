export type TeamSummary = { side: number; name: string; color: string; goals: number }
export type MatchSummary = { id: number; title: string; played_on: string | null; duration_min: number; to_review: number; teams: TeamSummary[] }
export type PlayerStats = {
  passes: number; passes_attempted: number; received: number; lost: number; pass_completion_pct: number | null
  touches: number; shots: number; goals: number; xg: number | null; distance_km: number; top_speed_kmh: number | null
  minutes_on_camera: number
}
export type Player = {
  id: number; side: number; role: number; position: string; name: string | null; number: number | null
  x: number; y: number; stats: PlayerStats
}
export type Review = 'confirmed' | 'rejected' | null
export type Shot = {
  id: number; t: number; side: number; role: number; outcome: string; x: number | null; y: number | null; xg: number | null
  source: 'detector' | 'human'; review: Review; edited: boolean
}
export const OUTCOMES = ['goal', 'saved', 'blocked', 'off target', 'on target / unclear'] as const
export type Team = { side: number; name: string; color: string; stats: Record<string, unknown> }
export type Match = {
  id: number; title: string; played_on: string | null; duration_min: number; media: string[]
  pitch: [number, number]; teams: Team[]; players: Player[]; shots: Shot[]
  camera: { height: number; behind: number; level: 'good' | 'limited' | 'low' } | null   // from the stitched-view pitch fit
  fixed_camera?: boolean   // a panorama / camera that never moves: the Follow view can zoom in on the play
}
export type PlayerDetail = Player & { match_id: number; shots: Shot[] }
export type MatchEvent = {
  id: number; t: number; kind: string; side: number; from_role: number; to_role: number
  x0: number | null; y0: number | null; x1: number | null; y1: number | null
}
// event kinds as the API stores them -> what the app calls them (pass, turnover, contested are found; the rest set by a person)
export const EVENT_KINDS: Record<string, string> = {
  pass: 'Pass', 'through ball': 'Through ball', cross: 'Cross', tackle: 'Tackle', interception: 'Interception',
  turnover: 'Lost ball', clearance: 'Clearance', save: 'Save', foul: 'Foul',
}   // 'contested' (touch noise: hundreds a half) is left out, so it isn't shown
export const PASS_KINDS = ['pass', 'through ball', 'cross']
export const TURNOVER_KINDS = ['turnover', 'tackle', 'interception']
export type Heat = { nx: number; ny: number; cells: number[][] }
export type CalibFrame = { t: number; points: [number, number, number, number][] }   // pitch x, y (m), image u, v (px)
export type Calibration = {
  status: 'ok' | 'poor' | 'missing' | 'running'; lost_share: number; pitch: [number, number]
  job: { state: string; step: string; lost_share?: number } | null
  landmarks: { pitch: string; frames: CalibFrame[] } | null; suggested: number[]; has_video: boolean
  auto_report: { reason?: string } | null
}
export type PitchMap = {
  rig?: { L: number; W: number }   // two lenses on a fixed mast: one pitch map for the whole match (gegen.rig)
  job: { state: string; step: string } | null; ready: boolean
  width?: number; height?: number; lines?: [number, number][][]; handles?: { name: string; label: string; u: number; v: number }[]; anchors?: { name: string; u: number; v: number }[]; tri?: [number, number, number][]
  rows?: [number[], number[]]   // display stretch: picture y knots, shown y knots (panofit Fitter.rows)
  pins?: { name: string; u: number; v: number }[]; pitch?: [number, number]
  camera?: { height: number; behind_touchline: number }; player_size?: number | null
}
// the pitch and its dots drawn into one video frame (frame pixels): gegen/panofit.py Fitter.frame_view
export type FrameView = { t: number; width: number; height: number; lines: [number, number][][]; handles: { name: string; label: string; x: number; y: number }[] }
export type PitchPoints = Record<string, [number, number] | null>
export type PitchLabel = { name: string; points: PitchPoints; shown: PitchPoints; user: string[]; bad: boolean; confirmed: boolean; source?: string; lines: [number, number][][]; err: Record<string, number> }
export type BallItem = { key: number; match: number | string; frame: number; t: number; guess: number[] | null; label: number[] | 'none' | null; image?: string }
export type FrameItem = { key: string; pitch: string; t: number; status: 'good' | 'skip' | null; pick?: boolean }
export type FrameDetail = FrameItem & { H: number[][]; share: number | null; parts: Record<string, number[][]>; kp: number[][]; label: { status: string; H: number[][] | null; M?: Record<string, number[][]> | null; Mw?: Record<string, number[][]> | null } | null }
export type JobStage = { key: string; label: string; detail: string; state: 'pending' | 'running' | 'done' | 'skipped' | 'failed'; progress: number; started?: number; finished?: number }
export type Job = {
  id: string; kind?: 'rig' | 'pano' | null; state: 'uploading' | 'queued' | 'running' | 'needs_pitch' | 'done' | 'failed' | 'cancelled'; created: number; started?: number; finished?: number
  filename: string; title: string; size?: number; stages: JobStage[]; stage: string | null; progress: number; eta_s: number | null
  message: string; error: string | null; warnings: string[]; match_id: number | null; log: string[]
  video_info?: { width: number; height: number; fps: number; duration_s: number }
}
export type PanoPoints = { pitch: 'auto' | [number, number]; points: [string, number, number][] }
export type Tool = 'pen' | 'arrow' | 'line' | 'ellipse' | 'rect' | 'circle'   // circle: older centre-and-radius drawings
export type Shape = { tool: Tool; color: string; pts: [number, number][] }
export type DrawingRec = { id: number; t: number; shapes: Shape[]; visible: boolean; duration: number }

// share build (VITE_SHARE=1): a read-only copy served as static files made by `python -m gegen.share`; drawings stay in the browser
export const SHARE = import.meta.env.VITE_SHARE === '1'
/** The URL of an API resource: in the share build, its static file (query folded into the name, JSON gets .json). */
export function src(url: string): string {
  if (!SHARE) return url
  const [path, q] = url.split('?')
  const f = '/data' + path.slice(4) + (q ? '@' + q : '')
  return /\.\w+$/.test(path) ? f : /\/video\/\w+$/.test(path) ? f + '.mp4' : f + '.json'
}

async function get<T>(url: string): Promise<T> {
  const r = await fetch(src(url))
  if (!r.ok) throw new Error(`${r.status} ${url}`)
  return r.json()
}

async function send<T>(url: string, method: string, body?: unknown): Promise<T> {
  const r = await fetch(url, {
    method, headers: body === undefined ? {} : { 'content-type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  if (!r.ok) throw new Error((await r.json().catch(() => null))?.detail ?? `${method} failed: ${r.status}`)
  return r.json()
}

/** Stream a video to the server (raw body, so the browser reports upload progress). */
export function uploadVideo(file: File, meta: { title?: string; played_on?: string; kind?: 'pano' }, onProgress: (f: number) => void): { done: Promise<Job>; abort: () => void } {
  const xhr = new XMLHttpRequest()
  const q = new URLSearchParams({ filename: file.name, ...(meta.title ? { title: meta.title } : {}), ...(meta.played_on ? { played_on: meta.played_on } : {}), ...(meta.kind ? { kind: meta.kind } : {}) })
  const done = new Promise<Job>((ok, bad) => {
    xhr.upload.onprogress = e => e.lengthComputable && onProgress(e.loaded / e.total)
    xhr.onload = () => xhr.status < 300 ? ok(JSON.parse(xhr.responseText)) : bad(new Error(JSON.parse(xhr.responseText || '{}').detail ?? `upload failed: ${xhr.status}`))
    xhr.onerror = () => bad(new Error('upload failed: the connection dropped'))
    xhr.onabort = () => bad(new Error('upload cancelled'))
  })
  xhr.open('PUT', `/api/uploads?${q}`)
  xhr.send(file)
  return { done, abort: () => xhr.abort() }
}

/** One lens file of a two-lens match into its slot (raw body, as uploadVideo). */
export function uploadLensFile(jobId: string, lens: 'left' | 'right', index: number, file: File, onProgress: (f: number) => void): { done: Promise<Job>; abort: () => void } {
  const xhr = new XMLHttpRequest()
  const done = new Promise<Job>((ok, bad) => {
    xhr.upload.onprogress = e => e.lengthComputable && onProgress(e.loaded / e.total)
    xhr.onload = () => xhr.status < 300 ? ok(JSON.parse(xhr.responseText)) : bad(new Error(JSON.parse(xhr.responseText || '{}').detail ?? `upload failed: ${xhr.status}`))
    xhr.onerror = () => bad(new Error('upload failed: the connection dropped'))
    xhr.onabort = () => bad(new Error('upload cancelled'))
  })
  xhr.open('PUT', `/api/uploads/${jobId}/${lens}/${index}`)
  xhr.send(file)
  return { done, abort: () => xhr.abort() }
}

/** Send a .gegen match file (gegen/archive.py) as the raw body; resolves to the new match's id. */
export function importMatch(file: File, onProgress: (f: number) => void): { done: Promise<number>; abort: () => void } {
  const xhr = new XMLHttpRequest()
  const done = new Promise<number>((ok, bad) => {
    xhr.upload.onprogress = e => e.lengthComputable && onProgress(e.loaded / e.total)
    xhr.onload = () => xhr.status < 300 ? ok(JSON.parse(xhr.responseText).id) : bad(new Error(JSON.parse(xhr.responseText || '{}').detail ?? `import failed: ${xhr.status}`))
    xhr.onerror = () => bad(new Error('import failed: the connection dropped'))
    xhr.onabort = () => bad(new Error('import cancelled'))
  })
  xhr.open('PUT', '/api/matches/import')
  xhr.send(file)
  return { done, abort: () => xhr.abort() }
}

type Stored = DrawingRec & { match: number }
const KEY = 'gegen-drawings'
const local = (): Stored[] => JSON.parse(localStorage.getItem(KEY) ?? '[]')
const keep = (all: Stored[]) => localStorage.setItem(KEY, JSON.stringify(all))
const browserDrawings = {
  drawings: async (matchId: number): Promise<DrawingRec[]> => local().filter(d => d.match === matchId).sort((a, b) => a.t - b.t),
  addDrawing: async (matchId: number, d: { t: number; shapes: Shape[] }): Promise<DrawingRec> => {
    const all = local(), rec = { id: Math.max(0, ...all.map(x => x.id)) + 1, t: d.t, shapes: d.shapes, visible: true, duration: 20, match: matchId }
    keep([...all, rec])
    return rec
  },
  editDrawing: async (id: number, d: { shapes?: Shape[]; visible?: boolean; duration?: number }): Promise<DrawingRec> => {
    const all = local(), i = all.findIndex(x => x.id === id)
    if (i < 0) throw new Error('drawing not found')
    all[i] = { ...all[i], ...d }
    keep(all)
    return all[i]
  },
  deleteDrawing: async (id: number) => { keep(local().filter(x => x.id !== id)); return { deleted: id } },
}

export const api = {
  jobs: () => get<Job[]>('/api/jobs'),
  newRigUpload: (b: { left: string[]; right: string[]; title?: string; played_on?: string }) => send<Job>('/api/uploads/rig', 'POST', b),
  startRigUpload: (id: string) => send<Job>(`/api/uploads/${id}/start`, 'POST'),
  cancelJob: (id: string) => send<Job>(`/api/jobs/${id}/cancel`, 'POST'),
  retryJob: (id: string) => send<Job>(`/api/jobs/${id}/retry`, 'POST'),
  dismissJob: (id: string) => send<{ dismissed: string }>(`/api/jobs/${id}`, 'DELETE'),
  jobFrame: (id: string) => `/api/jobs/${id}/frame.jpg`,
  focus: (matchId: number) => get<{ step: number; points: [number, number, number][]; pano?: { across: number; down: number; top: number } | null }>(`/api/matches/${matchId}/focus`),
  pitchPreview: (id: string, b: PanoPoints) => send<{ lines: number[][][]; errors: number[]; L: number; W: number }>(`/api/jobs/${id}/pitchfit`, 'POST', b),
  setJobPitch: (id: string, b: PanoPoints) => send<Job>(`/api/jobs/${id}/pitch`, 'POST', b),
  matches: () => get<MatchSummary[]>('/api/matches'),
  match: (id: number) => get<Match>(`/api/matches/${id}`),
  player: (id: number) => get<PlayerDetail>(`/api/players/${id}`),
  heat: (id: number, nx = 21, ny = 14) => get<Heat>(`/api/players/${id}/heat?nx=${nx}&ny=${ny}`),
  events: (matchId: number) => get<MatchEvent[]>(`/api/matches/${matchId}/events`),
  addEvent: (matchId: number, e: { t: number; kind: string; side: number }) => send<MatchEvent>(`/api/matches/${matchId}/events`, 'POST', e),
  editEvent: (id: number, fields: { t?: number; kind?: string; side?: number }) => send<MatchEvent>(`/api/events/${id}`, 'PATCH', fields),
  deleteEvent: (id: number) => send<{ deleted: number }>(`/api/events/${id}`, 'DELETE'),
  savePlayer: async (id: number, name: string, number: number | null) => {
    const r = await fetch(`/api/players/${id}`, {
      method: 'PATCH', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ name, number }),
    })
    if (!r.ok) throw new Error(`save failed: ${r.status}`)
    return (await r.json()) as Player
  },
  reviewShot: (id: number, review: Review) => send<Shot>(`/api/shots/${id}`, 'PATCH', { review }),
  editShot: (id: number, fields: { t?: number; side?: number; role?: number; outcome?: string; reset?: boolean }) =>
    send<Shot>(`/api/shots/${id}`, 'PATCH', fields),
  addShot: (matchId: number, shot: { t: number; side: number; role: number; outcome: string }) =>
    send<Shot>(`/api/matches/${matchId}/shots`, 'POST', shot),
  deleteShot: (id: number) => send<{ deleted: number }>(`/api/shots/${id}`, 'DELETE'),
  calibration: (matchId: number) => get<Calibration>(`/api/matches/${matchId}/calibration`),
  setCalibration: (matchId: number, body: { pitch: [number, number] | 'auto'; frames: CalibFrame[] }) =>
    send<Calibration>(`/api/matches/${matchId}/calibration`, 'POST', body),
  pitchmap: (matchId: number) => get<PitchMap>(`/api/matches/${matchId}/pitchmap`),
  rigCheck: (matchId: number, t?: number) => src(`/api/matches/${matchId}/rigcheck.jpg${t == null ? '' : `?t=${t.toFixed(1)}`}`),
  pitchmapImage: (matchId: number) => `/api/matches/${matchId}/pitchmap.jpg?stretch=1`,
  buildPitchmap: (matchId: number) => send<PitchMap>(`/api/matches/${matchId}/pitchmap/build`, 'POST', {}),
  pitchmapFrame: (matchId: number, t: number, pins: { name: string; u: number; v: number }[]) =>
    send<FrameView>(`/api/matches/${matchId}/pitchmap/frame`, 'POST', { t, pins }),
  pitchmapToPicture: (matchId: number, t: number, x: number, y: number) =>
    send<{ u: number; v: number }>(`/api/matches/${matchId}/pitchmap/to-picture`, 'POST', { t, x, y }),
  savePitchmap: (matchId: number, pins: { name: string; u: number; v: number }[]) => send<PitchMap>(`/api/matches/${matchId}/pitchmap/save`, 'POST', { pins }),
  ballLabels: () => get<{ items: BallItem[]; done: number }>('/api/label/ball'),
  ballImage: (i: BallItem) => i.image ? `/api/label/ball/${i.key}/image.jpg` : api.frame(i.match as number, i.t),
  setBallLabel: (key: number, label: BallItem['label']) => send<BallItem>(`/api/label/ball/${key}`, 'PUT', { label }),
  frameLabels: () => get<{ items: FrameItem[]; done: number }>('/api/label/frames'),
  frameLabel: (key: string) => get<FrameDetail>(`/api/label/frames/${key}`),
  frameLabelImage: (key: string) => `/api/label/frames/${key}/image.jpg`,
  setFrameLabel: (key: string, status: 'good' | 'skip' | null, H?: number[][], kp?: number[][], Mw?: Record<string, number[][]>) =>
    send<{ key: string; status: string | null }>(`/api/label/frames/${key}`, 'PUT', { status, H, kp, Mw }),
  pitchLabels: () => get<{ items: { name: string; bad: boolean; confirmed: boolean }[]; order: string[] }>('/api/label/pitches'),
  pitchLabel: (name: string) => get<PitchLabel>(`/api/label/pitches/${name}`),
  setPitchLabel: (name: string, points: PitchPoints, bad: boolean, confirmed = false, moved?: string[]) => send<PitchLabel>(`/api/label/pitches/${name}`, 'PUT', { points, bad, confirmed, moved }),
  pitchLabelImage: (name: string) => `/api/label/pitches/${name}/image.jpg`,
  frame: (matchId: number, t: number) => `/api/matches/${matchId}/frame?t=${t.toFixed(2)}`,
  drawings: (matchId: number) => get<DrawingRec[]>(`/api/matches/${matchId}/drawings`),
  addDrawing: (matchId: number, d: { t: number; shapes: Shape[] }) => send<DrawingRec>(`/api/matches/${matchId}/drawings`, 'POST', d),
  editDrawing: (id: number, d: { shapes?: Shape[]; visible?: boolean; duration?: number }) => send<DrawingRec>(`/api/drawings/${id}`, 'PATCH', d),
  deleteDrawing: (id: number) => send<{ deleted: number }>(`/api/drawings/${id}`, 'DELETE'),
  video: (id: number, which: string) => src(`/api/matches/${id}/video/${which}`),
  map: (playerId: number, kind: 'heat' | 'passes' | 'shots') => src(`/api/players/${playerId}/map/${kind}.png`),
  report: (matchId: number, kind: 'pdf' | 'xlsx') => src(`/api/matches/${matchId}/report.${kind}`),
  exportMatch: (matchId: number, video: boolean) => src(`/api/matches/${matchId}/export${video ? '' : '?video=false'}`),
  ...(SHARE ? browserDrawings : {}),
}

export const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`
