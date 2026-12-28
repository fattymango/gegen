"""Automatic processing of uploaded matches: a queue of jobs, run one at a time by a background worker.

A job is data/jobs/ID.json; its video is in data/uploads/ID/ and its results in runs/up_ID/. Stages run as
subprocesses (the existing pipeline commands); progress comes from their progress counters, from the files each
stage writes when it's done, and from time estimates where neither exists.

Usage: python -m gegen.process work   (started by the API when a job is queued; exits when the queue is empty)
"""
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

from . import db

JOBS = db.ROOT / "data" / "jobs"
UPLOADS = db.ROOT / "data" / "uploads"
WORKER_PID = JOBS / "worker.pid"
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}

# key, label, what's happening (shown under the bar), share of the total time on a typical match
STAGES = [
    ("check", "Checking the video", "Reading the file: length, resolution and frame rate.", 0.01),
    ("detect", "Finding players and the ball", "Looking at every other frame for players and the ball. This is the longest step.", 0.46),
    ("track", "Following each player", "Linking detections from frame to frame so each player keeps one track.", 0.14),
    ("pitch", "Mapping the pitch", "Finding the pitch lines and following the camera, so positions can be measured in metres.", 0.16),
    ("stats", "Working out the match", "Teams, possession, passes, shots and goals.", 0.05),
    ("people", "Placing players on the tactical board", "Recognising the same player across the match and placing them on the board.", 0.1),
    ("review", "Drawing the review video", "Drawing what Gegen saw onto the video so you can check it.", 0.07),
    ("import", "Adding the match to your library", "Saving the stats, players and shots.", 0.01),
]
# two lenses on one mast (gegen.rig): the pitch is found first, then one GPU pass stitches, detects and runs the
# background pass (gegen.onepass)
RIG_STAGES = [
    ("check", "Checking the videos", "Reading both lenses' files: length, resolution and frame rate.", 0.01),
    ("sync", "Lining up the two lenses", "Matching the two cameras by their sound, to the frame.", 0.01),
    ("pitch", "Mapping the pitch", "Fitting the pitch lines on both lenses. The cameras never move, so this is done once.", 0.03),
    ("detect", "Finding players and the ball", "Joining both lenses into one view and finding players and the ball in it. This is the longest step.", 0.58),
    ("zoom", "Looking closer at the goals", "Going over both goal areas again, enlarged, so the ball (and shots) near the far goal are not missed.", 0.14),
    ("stats", "Working out the match", "Following each player, teams, possession, passes, shots and goals.", 0.07),
    ("people", "Placing players on the tactical board", "Recognising the same player across the match and placing them on the board.", 0.08),
    ("review", "Drawing the review video", "Drawing what Gegen saw onto the video so you can check it.", 0.07),
    ("import", "Adding the match to your library", "Saving the stats, players and shots.", 0.01),
]
# a panorama or other camera that never moves: the user marks a few pitch spots once (gegen.panocal), then the same
# fixed-map route as two lenses (tiled detection, background ball pass, tracking in metres)
PANO_STAGES = [
    ("check", "Checking the video", "Reading the file: length, resolution and frame rate.", 0.01),
    ("pitch", "Mapping the pitch", "Waiting for you to mark a few pitch spots. The camera never moves, so this is done once.", 0.01),
    ("detect", "Finding players and the ball", "Looking at every other frame for players and the ball. This is the longest step.", 0.56),
    ("zoom", "Looking closer at the goals", "Going over both goal areas again, enlarged, so the ball (and shots) near the far goal are not missed.", 0.14),
    ("stats", "Working out the match", "Following each player, teams, possession, passes, shots and goals.", 0.12),
    ("people", "Placing players on the tactical board", "Recognising the same player across the match and placing them on the board.", 0.08),
    ("review", "Drawing the review video", "Drawing what Gegen saw onto the video so you can check it.", 0.07),
    ("import", "Adding the match to your library", "Saving the stats, players and shots.", 0.01),
]
STAGE_KEYS = [s[0] for s in STAGES]
LENSES = ("left", "right")
RIGS = db.ROOT / "data" / "rigs"      # grounds seen before (gegen.rigauto starts from these)
RIG_WARM_S = 22.0                     # the GPU pass starts this far into the overlap: its background pass warms up before
RIG_STAGE_LIST = {k: (l, d, w) for k, l, d, w in RIG_STAGES}
# seconds of work per second of video, for stages that report nothing themselves (rough, CPU laptop)
EST_PER_VIDEO_S = {"pitch": 1.2, "stats": 0.15, "people": 0.5, "review": 0.4, "import": 0.02}


# ---------- job files ----------

def _path(job_id):
    if not re.fullmatch(r"[0-9a-f]{12}", job_id):
        raise ValueError("bad job id")
    return JOBS / f"{job_id}.json"


def load(job_id):
    p = _path(job_id)
    return json.loads(p.read_text()) if p.exists() else None


def save(job):
    job["updated"] = time.time()
    p = _path(job["id"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(job))
    for wait in (0.05, 0.1, 0.2, 0.5, 1, 2, 0):
        try:
            tmp.replace(p)   # readers never see half a file
            return
        except PermissionError:   # Windows: the API is reading the file right now
            if not wait:
                raise
            time.sleep(wait)


def cancel_flag(job_id):
    return _path(job_id).with_suffix(".cancel")


def alive(pid):
    try:
        pid = int(pid)
    except (ValueError, TypeError):
        return False
    if os.name == "nt":   # on Windows os.kill(pid, 0) sends Ctrl+C (which stopped the whole app), it tests nothing
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259   # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def all_jobs():
    JOBS.mkdir(parents=True, exist_ok=True)
    out = []
    for p in sorted(JOBS.glob("*.json")):
        try:
            job = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if job.get("state") == "running" and not alive(job.get("worker_pid")):   # the worker died (reboot, crash)
            job.update(state="failed", error="Processing stopped unexpectedly. Retry to start again.")
            save(job)
        elif job.get("state") == "uploading" and time.time() - job.get("updated", job["created"]) > (6 if job.get("kind") == "rig" else 1) * 3600:
            # the browser went away mid-upload (two lenses: tens of GB, so a single file may take a while)
            job.update(state="failed", error="The upload didn't finish. Upload the video again.")
            save(job)
        out.append(job)
    return sorted(out, key=lambda j: j["created"], reverse=True)


def stages_of(job):
    return {"rig": RIG_STAGES, "pano": PANO_STAGES}.get(job.get("kind"), STAGES)


def new_job(filename, title=None, played_on=None, kind=None):
    job_id = uuid.uuid4().hex[:12]
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name)[:80] or "match.mp4"
    if Path(safe).suffix.lower() not in VIDEO_EXT:
        raise ValueError(f"not a video file: {filename}")
    (UPLOADS / job_id).mkdir(parents=True, exist_ok=True)
    JOBS.mkdir(parents=True, exist_ok=True)
    job = dict(id=job_id, kind=kind, state="uploading", created=time.time(), filename=Path(filename).name,
               title=(title or Path(filename).stem.replace("_", " ").strip())[:120], played_on=played_on,
               video=str((UPLOADS / job_id / safe).relative_to(db.ROOT)), run=f"runs/up_{job_id}",
               stages=[dict(key=k, label=l, detail=d, state="pending", progress=0.0) for k, l, d, _ in stages_of(dict(kind=kind))],
               stage=None, progress=0.0, eta_s=None, message="Uploading…", error=None, warnings=[], match_id=None, log=[])
    save(job)
    return job


def new_rig_job(files, title=None, played_on=None):
    """A two-lens match: files = {"left": [names in recording order], "right": [...]}. Each file is then uploaded into
    its slot (rig_slot), and start() queues the job once all have arrived."""
    if set(files) != set(LENSES) or not all(files[k] for k in LENSES):
        raise ValueError("a two-lens match needs at least one file for each lens")
    job_id = uuid.uuid4().hex[:12]
    (UPLOADS / job_id).mkdir(parents=True, exist_ok=True)
    JOBS.mkdir(parents=True, exist_ok=True)
    slots = {}
    for lens in LENSES:
        slots[lens] = []
        for i, name in enumerate(files[lens]):
            safe = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name)[:80] or "lens.mp4"
            if Path(safe).suffix.lower() not in VIDEO_EXT:
                raise ValueError(f"not a video file: {name}")
            slots[lens].append(dict(name=Path(name).name, path=str((UPLOADS / job_id / f"{lens}_{i:02d}_{safe}").relative_to(db.ROOT)),
                                    size=0, done=False))
    first = files["left"][0]
    job = dict(id=job_id, kind="rig", state="uploading", created=time.time(),
               filename=f"{len(files['left'])} left + {len(files['right'])} right lens file(s)",
               title=(title or Path(first).stem.replace("_", " ").strip())[:120], played_on=played_on,
               lenses=slots, video=f"runs/up_{job_id}/pano.mp4", run=f"runs/up_{job_id}",
               stages=[dict(key=k, label=l, detail=d, state="pending", progress=0.0) for k, l, d, _ in RIG_STAGES],
               stage=None, progress=0.0, eta_s=None, message="Uploading…", error=None, warnings=[], match_id=None, log=[])
    save(job)
    return job


def overall(job):
    w = {k: wt for k, _, _, wt in stages_of(job)}
    done = sum(w[s["key"]] * (1.0 if s["state"] in ("done", "skipped") else s["progress"]) for s in job["stages"])
    return round(min(1.0, done / sum(w.values())), 4)


# ---------- progress parsing ----------

TQDM = re.compile(r"(\d+)/(\d+) \[")


def tqdm_fraction(text):
    """Last 'n/total [' counter in a chunk of tqdm output, as a fraction, or None."""
    m = TQDM.findall(text)
    if not m:
        return None
    n, total = (int(x) for x in m[-1])
    return min(1.0, n / total) if total else None


def estimate(elapsed, expected):
    """Progress for a stage with no counter: rises steadily, never claims to be done."""
    return min(0.95, elapsed / expected * 0.9) if expected > 0 else 0.5


# ---------- the worker ----------

def kill(proc):
    """End a pipeline subprocess and everything it started."""
    if os.name == "nt":
        # no process groups on Windows: /T also ends the pitch finder's pool workers, which kill() orphaned
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True,
                       creationflags=0x0800_0000)   # CREATE_NO_WINDOW
    else:
        os.killpg(proc.pid, signal.SIGTERM)


def gpu_ok():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def onepass_ok():
    """The single GPU pass needs GPU video decoding (torchcodec) and TensorRT besides an NVIDIA card."""
    from importlib.util import find_spec
    return gpu_ok() and all(find_spec(m) for m in ("torchcodec", "tensorrt"))


class Cancelled(Exception):
    pass


class NeedsPitch(Exception):   # the job waits for the user's pitch spots (POST /api/jobs/ID/pitch), then is queued again
    pass


class Runner:
    def __init__(self, job):
        self.job, self.proc = job, None
        self.root = db.ROOT
        self.run_dir = self.root / job["run"]
        self.video = self.root / job["video"]
        self.duration = 0.0
        self.t_start = time.time()

    # bookkeeping
    def stage(self, key, state, progress=None, message=None):
        for s in self.job["stages"]:
            if s["key"] == key:
                s["state"] = state
                if progress is not None:
                    s["progress"] = round(progress, 4)
                if state == "running" and "started" not in s:
                    s["started"] = time.time()
                if state == "done":
                    s["progress"], s["finished"] = 1.0, time.time()
                if state == "skipped":
                    s["progress"] = 0.0
                    s.pop("finished", None)
        if state == "running":
            self.job["stage"] = key
            self.job["message"] = next(l for k, l, _, _ in stages_of(self.job) if k == key)
        if message:
            self.job["message"] = message
        self.job["progress"] = overall(self.job)
        el = time.time() - self.t_start
        p = self.job["progress"]
        self.job["eta_s"] = round(el * (1 - p) / p) if p > 0.03 else None
        self.check_cancel()
        save(self.job)

    def log(self, line):
        line = line.strip()
        if line:
            self.job["log"] = (self.job["log"] + [line[:300]])[-40:]

    def check_cancel(self):
        if cancel_flag(self.job["id"]).exists():   # a separate file: the API never writes the job file while it runs
            if self.proc and self.proc.poll() is None:
                kill(self.proc)
            raise Cancelled()

    def sub(self, args, on_tick, env=None):
        """Run a pipeline command; call on_tick(output_chunk, elapsed) about once a second."""
        logf = open(self.run_dir / "process.log", "a", encoding="utf-8")   # not the Windows code page: progress bars are block characters
        logf.write(f"\n$ {' '.join(map(str, args))}\n")
        logf.flush()
        self.proc = subprocess.Popen([sys.executable, *map(str, args)], cwd=self.root, env={**os.environ, "PYTHONUTF8": "1", **(env or {})},
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
        self.job["child_pid"] = self.proc.pid
        os.set_blocking(self.proc.stdout.fileno(), False)
        t0, buf = time.time(), ""
        while True:
            done = self.proc.poll() is not None
            chunk = (self.proc.stdout.read() or b"").decode("utf-8", "replace")
            if chunk:
                logf.write(chunk)
                logf.flush()
                buf = (buf + chunk)[-4000:]
                for line in re.split(r"[\r\n]", chunk):
                    if line.strip() and not TQDM.search(line):
                        self.log(line)
            on_tick(buf, time.time() - t0)
            if done:
                break
            time.sleep(1)
        logf.close()
        if self.proc.returncode != 0:
            self.check_cancel()
            raise RuntimeError(f"{args[1] if len(args) > 1 else args[0]} stopped with exit code {self.proc.returncode}")

    # stages
    def check(self):
        self.stage("check", "running")
        import cv2   # bundled with the Python packages, so users don't need a system ffmpeg
        cap = cv2.VideoCapture(str(self.video))
        w_, h_, fps, n = (cap.get(k) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS,
                                                cv2.CAP_PROP_FRAME_COUNT))
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if not ok or not fps or n <= 0:
            raise RuntimeError("This file has no readable video. Is it an MP4 or MOV from your camera?")
        st, self.duration = dict(width=int(w_), height=int(h_)), n / fps
        self.job["video_info"] = dict(width=st["width"], height=st["height"], fps=round(fps, 2), duration_s=round(self.duration, 1))
        w = self.job["warnings"]
        if self.duration < 60:
            w.append("The video is under a minute long, so the stats will be thin.")
        if st["height"] < 720:
            w.append(f"The video is low resolution ({st['width']}×{st['height']}); players far from the camera may be missed.")
        self.stage("check", "done")

    def gegen_run(self):
        """detect -> track -> pitch -> stats in one process; the stage is whichever output file is still missing."""
        state = {"key": None, "since": time.time(), "tqdm_from": 0, "warned": False}

        def current():
            have = lambda f: (self.run_dir / f).exists()
            if not have("detections.parquet"):
                return "detect"
            if not have("players_tracked.parquet"):
                return "track"
            if not (have("camera.parquet") or have("tracks.parquet")):   # tracks.parquet: past the pitch step, mapped or not
                return "pitch"
            return "stats"

        def tick(buf, _):
            key = current()
            if key != state["key"]:
                for k in STAGE_KEYS[STAGE_KEYS.index("detect"):STAGE_KEYS.index(key)]:
                    self.stage(k, "done")
                state.update(key=key, since=time.time(), tqdm_from=len(buf))
            if "pitch not mapped automatically" in buf and not state["warned"]:
                state["warned"] = True
                self.job["warnings"].append("The pitch couldn't be found automatically, so maps, distances and the tactical "
                                            "board are missing. You can set pitch points from the match page.")
            if key in ("detect", "track"):
                f = tqdm_fraction(buf[state["tqdm_from"]:] if key == "track" else buf)
                self.stage(key, "running", f)
            else:
                self.stage(key, "running", estimate(time.time() - state["since"], EST_PER_VIDEO_S[key] * max(self.duration, 60)))

        self.sub(["-m", "gegen.run", self.job["video"], "--out", self.job["run"], "--no-video", "--fast"], tick)
        for k in ("detect", "track", "pitch", "stats"):
            self.stage(k, "skipped" if k == "pitch" and not (self.run_dir / "camera.parquet").exists() else "done")
        if not (self.run_dir / "stats.json").exists():
            raise RuntimeError("The analysis finished without results.")

    def timed(self, key, args):
        self.stage(key, "running")
        self.sub(args, lambda _b, el: self.stage(key, "running", estimate(el, EST_PER_VIDEO_S[key] * max(self.duration, 60))))
        self.stage(key, "done")

    # two lenses on one mast (gegen.rig)
    def lens_files(self):
        return {k: [self.root / f["path"] for f in self.job["lenses"][k]] for k in LENSES}

    def rig_check(self):
        self.stage("check", "running")
        import cv2
        if not gpu_ok():
            raise RuntimeError("Two-lens matches need an NVIDIA graphics card (none was found on this computer).")
        info = {}
        for lens, paths in self.lens_files().items():
            total, sizes = 0.0, set()
            for path in paths:
                cap = cv2.VideoCapture(str(path))
                w_, h_, fps, n = (cap.get(k) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS,
                                                        cv2.CAP_PROP_FRAME_COUNT))
                ok = cap.isOpened() and cap.read()[0]
                cap.release()
                if not ok or not fps or n <= 0:
                    raise RuntimeError(f"{path.name} has no readable video.")
                total += n / fps
                sizes.add((int(w_), int(h_), round(fps, 2)))
            if len(sizes) > 1:
                raise RuntimeError(f"The {lens} lens's files differ in size or frame rate: are they from one camera?")
            (w_, h_, fps), = sizes
            info[lens] = dict(width=w_, height=h_, fps=fps, duration_s=round(total, 1))
        if info["left"]["fps"] != info["right"]["fps"]:
            raise RuntimeError("The two lenses were recorded at different frame rates; set both cameras the same.")
        self.duration = min(i["duration_s"] for i in info.values())
        self.job["lens_info"] = info
        self.job["video_info"] = dict(width=info["left"]["width"], height=info["left"]["height"], fps=info["left"]["fps"],
                                      duration_s=self.duration)
        self.stage("check", "done")

    def rig_sync(self):
        """How many seconds the right lens's recording is behind the left one, from the sound of the first files."""
        if "offset" in self.job:   # retried: already measured
            self.stage("sync", "done")
            return
        self.stage("sync", "running")
        from . import rig as R
        files = self.lens_files()
        first = min(self.job["lens_info"][k]["duration_s"] for k in LENSES)
        span = min(300.0, 0.6 * first)
        off, peak = R.sync(files["left"][0], files["right"][0], start=min(60.0, 0.2 * first), dur=span)
        if peak < 4:
            self.job["warnings"].append("The two lenses' sound didn't match well, so they may be out of step by a frame or two.")
        self.job["offset"] = float(off)
        self.stage("sync", "done")

    def rig_pitch(self):
        self.stage("pitch", "running")
        from . import rig as R
        from . import rigauto as RA
        if (self.run_dir / "rig.json").exists():   # retried: already found
            rig = json.loads((self.run_dir / "rig.json").read_text())
            self.scale = min(1.0, (R.NVENC_MAX_W - 16) / R.pano_for(rig).w)
            R.camera_files(rig, self.run_dir, self.duration, self.scale)
            self.stage("pitch", "done")
            return
        bgs = {}
        for i, (lens, paths) in enumerate(self.lens_files().items()):
            longest = max(paths, key=lambda p: p.stat().st_size)
            bgs[lens] = RA.background(longest)
            self.stage("pitch", "running", 0.15 * (i + 1))
        rig, share = RA.find(bgs, RIGS, log=self.log)
        if rig is None or share < RA.GOOD:
            raise RuntimeError("The pitch couldn't be found automatically for this ground. Mark pitch points for two-lens "
                               "grounds isn't in the app yet; send the footage to the Gegen team to add the ground.")
        self.job["pitch_fit"] = round(share, 3)
        (self.run_dir / "rig.json").write_text(json.dumps(rig, indent=1))
        self.scale = min(1.0, (R.NVENC_MAX_W - 16) / R.pano_for(rig).w)
        R.camera_files(rig, self.run_dir, self.duration, self.scale)
        self.stage("pitch", "done")

    def rig_pass(self):
        """The whole recording through one GPU pass (gegen.onepass)."""
        done = ("detections.parquet", "ball_motion.parquet", "shirts_motion.parquet", "people_motion.parquet", "meta.json")
        if all((self.run_dir / f).exists() for f in done) and (self.root / self.job["video"]).exists():   # retried
            self.stage("detect", "done")
            return
        off = self.job["offset"]
        info = self.job["lens_info"]
        start = max(0.0, -off) + RIG_WARM_S
        end = min(info["left"]["duration_s"], info["right"]["duration_s"] - off) - 1.0
        if end - start < 30:
            raise RuntimeError("The two lenses' recordings overlap by less than a minute.")
        files = self.lens_files()
        weights = self.root / "models" / "football" / "gegen-detector.pth"
        args = ["-m", "gegen.onepass", self.run_dir / "rig.json", self.job["run"], "--left", *files["left"], "--right", *files["right"],
                "--pano", self.job["video"], "--start", f"{start:.3f}", "--dur", f"{end - start:.3f}", "--offset", f"{off:.5f}",
                "--scale", f"{self.scale:.9f}", "--trt-dir", self.root / "models" / "trt"]
        if weights.exists():
            args += ["--weights", weights]
        self.stage("detect", "running")
        self.sub(args, lambda buf, _: self.stage("detect", "running", tqdm_fraction(buf)))
        self.stage("detect", "done")

    # a panorama or fixed camera (gegen.panocal)
    def pano_pitch(self):
        fit = self.run_dir / "pano_fit.json"
        if not fit.exists():
            self.stage("pitch", "running", message="Mark the pitch to continue")
            raise NeedsPitch()
        from . import panocal
        panocal.write(json.loads(fit.read_text()), self.run_dir, self.duration)
        self.stage("pitch", "done")

    def pano_run(self):
        """One GPU pass (gegen.onepass: each frame read once, TensorRT detector, ball and missed-player pass beside it),
        then tracking in metres and events. Without an NVIDIA card: gegen.run's own detection (slower)."""
        info = self.job["video_info"]
        # panoramas (2:1 and wider): side-by-side tiles about the detector's input size each; 16:9 cameras: one
        tiles = str(max(1, round(info["width"] / 1344))) if info["width"] >= 2 * info["height"] else "1"
        if onepass_ok() and not (self.run_dir / "detections.parquet").exists():
            weights = self.root / "models" / "football" / "gegen-detector.pth"
            args = ["-m", "gegen.onepass", self.run_dir / "pano_fit.json", self.job["run"], "--pano-in", self.job["video"],
                    "--dur", f"{info['duration_s'] - 0.5:.3f}", "--fps", f"{info['fps']:g}", "--tiles", tiles,
                    "--trt-dir", self.root / "models" / "trt"]
            if weights.exists():
                args += ["--weights", weights]
            self.stage("detect", "running")
            self.sub(args, lambda buf, _: self.stage("detect", "running", tqdm_fraction(buf)))
        if (self.run_dir / "detections.parquet").exists():   # the one pass ran (gegen.run's own detection: no zoom)
            self.stage("detect", "done")
            self.goal_zoom()
        else:
            self.stage("zoom", "skipped")
        state = {"since": None}

        def tick(buf, _):
            if not (self.run_dir / "detections.parquet").exists():
                self.stage("detect", "running", tqdm_fraction(buf))
                return
            if state["since"] is None:
                state["since"] = time.time()
                if not self.done("detect"):
                    self.stage("detect", "done")
            self.stage("stats", "running", estimate(time.time() - state["since"], 0.6 * max(self.duration, 60)))

        self.sub(["-m", "gegen.run", self.job["video"], "--out", self.job["run"], "--no-video", "--fast", "--tiles", tiles], tick)
        for k in ("detect", "stats"):
            if not self.done(k):
                self.stage(k, "done")
        if not (self.run_dir / "stats.json").exists():
            raise RuntimeError("The analysis finished without results.")

    def done(self, key):
        return next(s for s in self.job["stages"] if s["key"] == key)["state"] == "done"

    def board_and_review(self):
        """The tactical board and the review video side by side: neither needs the other's output."""
        self.stage("review", "running")
        logf = open(self.run_dir / "review.log", "w", encoding="utf-8")
        rv = subprocess.Popen([sys.executable, "-m", "gegen.review", self.job["run"]], cwd=self.root, stdout=logf,
                              stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUTF8": "1"}, start_new_session=True)
        t0 = time.time()
        try:
            self.people()
            while rv.poll() is None:
                self.stage("review", "running", estimate(time.time() - t0, EST_PER_VIDEO_S["review"] * max(self.duration, 60)))
                time.sleep(1)
        finally:
            if rv.poll() is None:   # cancelled or the board failed
                kill(rv)
            logf.close()
        if rv.returncode != 0:
            raise RuntimeError(f"gegen.review stopped with exit code {rv.returncode}")
        self.stage("review", "done")

    def goal_zoom(self):
        """gegen.goalzoom: the goal areas again, enlarged (the ball there is 3-4 px in the main pass)."""
        if (self.run_dir / "ball_zoom.parquet").exists():   # retried
            self.stage("zoom", "done")
            return
        if not gpu_ok():
            self.stage("zoom", "skipped")
            return
        args = ["-m", "gegen.goalzoom", self.job["video"], self.job["run"]]
        weights = self.root / "models" / "football" / "gegen-detector.pth"
        if weights.exists():
            args += ["--weights", weights]
        self.stage("zoom", "running")
        self.sub(args, lambda buf, _: self.stage("zoom", "running", tqdm_fraction(buf)))
        self.stage("zoom", "done")

    def rig_stats(self):
        self.timed("stats", ["-m", "gegen.run", self.job["video"], "--out", self.job["run"], "--no-video", "--fast", "--tiles", "3"])
        if not (self.run_dir / "stats.json").exists():
            raise RuntimeError("The analysis finished without results.")

    def people(self):
        if not (self.run_dir / "camera.parquet").exists():   # no pitch: the board can't be drawn
            self.stage("people", "skipped")
            return
        self.timed("people", ["-m", "gegen.people", self.job["run"], self.job["video"]])

    def import_(self):
        self.stage("import", "running")
        from .recalibrate import light_dark
        stats = json.loads((self.run_dir / "stats.json").read_text())
        light, dark = light_dark(stats) if stats.get("team_colors") else ("Team B", "Team A")
        self.job["match_id"] = db.import_run(self.run_dir, self.job["title"], light, dark, self.job.get("played_on"))
        self.stage("import", "done")

    def go(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.job.update(state="running", worker_pid=os.getpid(), started=time.time(), error=None)
        save(self.job)
        try:
            steps = {"rig": (self.rig_check, self.rig_sync, self.rig_pitch, self.rig_pass, self.goal_zoom, self.rig_stats, self.board_and_review, self.import_),
                     "pano": (self.check, self.pano_pitch, self.pano_run, self.board_and_review, self.import_)
                     }.get(self.job.get("kind"), (self.check, self.gegen_run, self.board_and_review, self.import_))
            for step in steps:
                step()
            self.job.update(state="done", progress=1.0, eta_s=0, message="Ready", finished=time.time())
        except Cancelled:
            self.job.update(state="cancelled", message="Cancelled", eta_s=None)
        except NeedsPitch:
            self.job.update(state="needs_pitch", message="Mark the pitch to continue", eta_s=None)
        except Exception as e:   # one failed match must not stop the queue
            for s in self.job["stages"]:
                if s["state"] == "running":
                    s["state"] = "failed"
            self.job.update(state="failed", error=str(e), eta_s=None, message="Stopped")
        self.job.pop("child_pid", None)
        cancel_flag(self.job["id"]).unlink(missing_ok=True)
        save(self.job)


def work():
    """Run queued jobs, oldest first, until none are left. Only one worker runs at a time."""
    JOBS.mkdir(parents=True, exist_ok=True)
    if WORKER_PID.exists() and alive(WORKER_PID.read_text().strip()) and WORKER_PID.read_text().strip() != str(os.getpid()):
        return
    WORKER_PID.write_text(str(os.getpid()))
    try:
        while True:
            queued = [j for j in all_jobs() if j["state"] == "queued"]
            if not queued:
                return
            Runner(min(queued, key=lambda j: j["created"])).go()
    finally:
        WORKER_PID.unlink(missing_ok=True)


def ensure_worker():
    """Start the background worker unless one is already running."""
    if WORKER_PID.exists() and alive(WORKER_PID.read_text().strip()):
        return
    log = open(JOBS / "worker.log", "a")   # a worker crash leaves its traceback here
    # UTF-8 mode, as the launcher sets: started by a plain `python -m gegen.api` on Windows, the worker and the pipeline
    # would otherwise write logs in the code page, which can't hold progress-bar characters, and stop at about 1%.
    subprocess.Popen([sys.executable, "-m", "gegen.process", "work"], cwd=db.ROOT, start_new_session=True,
                     stdout=log, stderr=log, env=dict(os.environ, PYTHONUTF8="1"))


if __name__ == "__main__":
    if sys.argv[1:] == ["work"]:
        work()
    else:
        print(__doc__)
