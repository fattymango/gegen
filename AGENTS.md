# AGENTS.md: start here

Briefing for anyone (person or AI agent) picking up work on Gegen: what it is for, the rules agreed with the
maintainer, how to run things, what works, and what is left. The README has the user-facing overview.

## What Gegen is

Free, local match analysis for amateur football. The first users are **Veo Go owners**: Veo Go records and
follows the match but has no analytics. Gegen takes the downloaded **follow-cam video** and produces what a paid
analytics package would: possession, shots and goals, passes, heat and pass maps, player stats, a review video
and a moving tactical board. Everything runs on the user's own computer; footage never leaves it.

## Product rules (agreed; don't re-argue them)

- **Fully automatic.** Upload a video and get a match. Every stage must work with no user input at all.
  Optional hints are fine (team colours, final score, dragging pitch dots on the stitched view); required clicks
  on the pitch are not.
- **Supported footage only:** a fixed wide shot, a panorama, or a follow cam from **one fixed spot that pans
  sideways and zooms**, with no cuts or replays (Veo footage; Veo's tactical mode is best). Handheld, TV-style
  operated cameras, multi-camera edits and replays are out of scope: warn, don't engineer around them. Fields
  with several pitches painted on them are also out of scope.
- **Find the pitch once per match** from the whole match (a stitched view where players average out and faint
  lines build up), not frame by frame. Any pitch size and format (5v5 to 11v11) without the user typing a size.
- **Identity must not rely on shirt numbers.** Most amateur teams don't wear them. Numbers may only be used as
  an evaluation key.
- **Judge by the worst frames, not averages.** Every frame where a line is visible must be right. Report the
  share of frames that pass, look at the worst ones, never quote a median alone.
- **Test matches:** the Sunday league match and the Rangers match (11v11). Shots in both were reviewed by hand
  and are the ground truth; score shot-detection changes against them.

## Repository layout

| Path | What |
|---|---|
| `gegen/run.py` | End to end for one video: detect → track → find the pitch → events → `stats.json` |
| `gegen/process.py` | Upload jobs: a queue run by a background worker, with per-stage progress for the app |
| `gegen/api.py` | FastAPI backend; serves the built web app from `web/dist` |
| `gegen/db.py` | SQLite match database (`data/gegen.db`); `python -m gegen.db import RUN` |
| `gegen/archive.py` | Export / import a processed match as one compressed `.gegen` file (also in the app) |
| `gegen/people.py`, `offcam.py` | Who is who across the match; the dots on the tactical board |
| `gegen/review.py` | The Review video (what Gegen saw, drawn on the footage) |
| `gegen/panofit.py`, `paint_fit.py`, `autofit.py`, `steady.py`, `cam_clean.py` | Whole-match pitch map and camera following |
| `gegen/kp_*.py`, `train_ball.py` | Training and evaluating the pitch-keypoint and ball models |
| `gegen/iterate.py`, `sweep.py`, `benchmark.py` | Fast re-scoring and parameter sweeps from cached tracks |
| `web/` | React + Vite + TypeScript app |
| `launcher/` | Rust installer, updater and launcher (`gegen-setup.exe`), built by `.github/workflows/release.yml` |
| `tests/` | Assert-based self-checks; each prints `ok` |
| `docs/agents/`, `tools/` | Step-by-step guides and scripts for fixing a match by hand with an agent (pitch, goals, re-runs, share site) |

Not in the repository: videos (`data/raw/`), analysed runs (`runs/`), the database, and model weights
(`models/`). The detector is a fine-tuned RF-DETR; the pitch-keypoint model is a fine-tuned PnLCalib HRNet.

## Running things

- Setup: `./install.sh` (Windows: `install.ps1`) installs the pinned packages (`requirements.lock`), builds the web
  app and downloads the detector (`fattymango/gegen-detector`), PnLCalib at a pinned commit and the pitch model
  (`fattymango/gegen-pitch`). `gegen.run` and `autocalib` pick these weights up automatically.
- Releases: bump `launcher/Cargo.toml`'s version, then push the matching tag (`v0.2.0`). The workflow builds the
  web app into `gegen-app.zip` and the launcher into `gegen-setup.exe` and attaches both to the release. Installed
  launchers update themselves and the app from the latest release on start; updates never touch `data/`, `runs/`,
  `models/` or `.venv`. Test a build without releasing: `GEGEN_HOME=dir GEGEN_APP_ZIP=gegen-app.zip gegen.exe`.
- Python lives in `.venv` (`uv`); use `.venv/bin/python`. Imports need `PYTHONPATH=.` from the repo root.
- Tests: `PYTHONPATH=. .venv/bin/python tests/test_process.py` (and the other files in `tests/`). pytest is
  not required.
- App: `.venv/bin/python -m gegen.api` → http://127.0.0.1:8000. After front-end changes: `cd web && npm run build`.
  Live front-end development: `npm run dev` in `web/` (proxies `/api` to port 8000).
- Uploading a video in the app queues a job; `python -m gegen.process work` is started by the API and runs
  `gegen.run` → `gegen.people` → `gegen.review` → import, writing progress to `data/jobs/ID.json`.
- Detection needs a CUDA GPU to be practical (a 15-minute match is hours on CPU). `GEGEN_REMOTE=<ssh host>`
  makes re-calibration run on a remote GPU machine (`gegen/recalibrate.py`).

## Working rules

- **Memory.** Assume a laptop with ~14 GB RAM where the desktop already uses half. Run one heavy job at a time
  (detection, pitch fitting, recordings). On this kind of machine `/tmp` may be RAM-backed: stage large files
  under `.scratch/`, not `/tmp`. Cap heavy local runs, e.g.
  `systemd-run --user --scope -q -p MemoryMax=2500M -p MemorySwapMax=0 .venv/bin/python ...`.
- **Processes.** Kill by exact PID (list with `ps`, then `kill` the numbers). Never `pkill -f` or `pgrep -f` a
  pattern that also appears in your own command line: it kills your own shell.
- **Data safety.** Don't re-process, re-import or re-save matches whose shots a person has reviewed without
  asking; work on copies. Back up `data/gegen.db` before migrations.
- **Downloads.** Ask before downloading videos or models. Check frames from across a whole video against the
  footage rules before using it as a test match (a good thumbnail isn't enough).
- **Footage and weights.** Never commit match footage or frames from it. Don't add weights trained on data whose
  terms forbid commercial use (see CONTRIBUTING.md).
- **Style.** Short messages, show pictures of results, and judge ideas honestly.

## State (December 2026)

**Works:**
- Detection, tracking, team split, keepers and referees; possession, passes, shots and goals; per-player stats
  and maps; shot review in the app (confirm, edit, add).
- The app: match list, uploads with live progress, match page (Overview, Stats, Lineups, Shot review), Original,
  Review and Tactical video views, player cards with heat, pass and shot maps, calibration and pitch-check dialogs.
- The tactical board: one solid dot per player the camera sees; a dashed dot for a player off camera only when it
  is safe (seen within 10 s, fully out of the picture, no clash with a solid dot, plausible speed).
- Automatic processing end to end (tested on a 20-second clip on CPU).

**Known gaps and what is left, roughly in priority order:**
1. **Automatic pitch mapping isn't fully in automatic processing yet.** `gegen.run`'s finder works after the install
   script on a CUDA GPU; without one the match lands unmapped and asks for 4 pitch points. The
   whole-match stitched method (`autofit` → `steady` → `cam_clean` → `paint_fit`) gives the best maps but is
   run by hand. Wire it into `process.py` as the "Mapping the pitch" stage.
2. **Identity: names swap between players.** The biggest quality problem; it also weakens the dashed
   (off-camera) dots, which start from the last named sighting.
3. A goalkeeper whose kit matches neither team gets no dot (team -1); give them to the team whose goal they stay
   near. Referees or people in black occasionally take a player's dot.
4. Pitch lines: a real line more than ~16 px from where it's drawn has no pull on the fit, which hurts near the
   camera. Next idea: per-frame line snapping (detect lines, label them from the rough camera, solve each frame,
   smooth over time).
5. Pitch anchors beyond paint: a goal-post detector (goals are on every pitch) plus player heights for tilt.
6. Upload checks and an in-app recording guide (cuts, replays, camera moving instead of only turning).
7. Full-length matches through automatic processing haven't been timed or tested on a GPU machine yet.
8. The name "Gegen" hasn't been checked against trademark registers.
