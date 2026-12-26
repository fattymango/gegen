"""Review video of a processed match: what gegen saw, to judge what needs work. Reads the run's saved results only
(no re-processing). Drawn on each analysed frame:
  yellow lines   the pitch as gegen has it (through that frame's camera, with the user's pitch-check dots)
  team ellipses  tracked players (team colours from stats.json), track id under each
  cyan ring      the ball gegen chose
  top-left       clock, and warnings: CAMERA LOST (no pitch for this moment), NO BALL
Writes RUN/review.mp4 (h264, 960 px wide); the dashboard lists it as "review".

Usage: python -m gegen.review RUN [RUN ...]
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import pitch as P
from .render import hex_bgr

WIDTH = 960


def lines_metres():
    """Pitch markings, densely sampled (straight in metres, curved in the picture)."""
    out = []
    for pl in P.model_lines():
        out.append(np.concatenate([np.linspace(a, b, max(2, int(np.hypot(*(b - a)) / 0.5))) for a, b in zip(pl[:-1], pl[1:])]))
    return out


def project(prm, cam, ground):
    """Ground points (metres, through the camera) -> image px; NaN behind the camera."""
    if not hasattr(cam, "H"):   # panorama (gegen.rig)
        uv, ok = cam.project(prm, ground)
        return np.where(ok[:, None], uv, np.nan)
    q = np.c_[ground, np.ones(len(ground))] @ cam.H(prm).T
    ok = q[:, 2] > 1e-6
    return np.where(ok[:, None], q[:, :2] / np.where(ok, q[:, 2], 1)[:, None], np.nan)


def review(run, out=None, t1=None):
    from .panofit import unbend_for
    run = Path(run).resolve()
    meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
    from . import db
    from sqlalchemy.orm import Session
    with Session(db.engine) as s:
        m = s.query(db.Match).filter(db.Match.run_dir == str(run)).first()
        video = m.video if m else meta.get("video")
    df = pd.read_parquet(run / "tracks.parquet", columns=["frame", "kind", "x0", "y0", "x1", "y1", "id", "team", "t"])
    if t1:   # quick look at the start only
        df = df[df.t <= t1]
    stats = json.loads((run / "stats.json").read_text())
    colors = stats.get("team_colors", ["#3b82f6", "#ef4444"])
    team_bgr = {0: hex_bgr(colors[0]), 1: hex_bgr(colors[1]), -1: (200, 200, 200)}

    cam_df = C = lines = None
    if (run / "camera.parquet").exists():
        cam_df, C = pd.read_parquet(run / "camera.parquet"), np.load(run / "camera_C.npy")
        if (run / "pitch.json").exists():
            pz = json.loads((run / "pitch.json").read_text())
            P.set_pitch(pz["L"], pz["W"], pz.get("marks"))
        un = unbend_for(run)   # the user's dots and the pitch measured on the paint, if any
        lines = [un(l) if un else l for l in lines_metres()]

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    Wv, Hv = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = WIDTH / Wv
    frames = sorted(df.frame.unique())
    step = int(np.median(np.diff(frames))) if len(frames) > 1 else 1
    import imageio_ffmpeg
    out = Path(out or run / "review.mp4")
    size = (WIDTH, int(Hv * s) // 2 * 2)   # H.264 4:2:0 needs even sizes
    # frames straight into the H.264 encoder (no mp4v file encoded a second time)
    enc = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                            "-s", f"{size[0]}x{size[1]}", "-r", f"{fps / step:g}", "-i", "-", "-c:v", "libx264", "-preset", "fast",
                            "-crf", "26", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    by_frame = dict(tuple(df.groupby("frame")))
    todo = range(frames[0], frames[-1] + 1, step)
    if lines is not None:   # same camera the positions use (short losses bridged), for every frame at once
        cam, prms, losts = P.cam_at(np.array(todo) / fps, cam_df, C)

    def read():   # decoded and shrunk in a thread while the previous frame is drawn
        cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
        for fr in todo:
            ok, f = cap.read()
            for _ in range(step - 1):
                cap.grab()
            if not ok:
                return
            yield fr, cv2.resize(f, size)

    from .track import prefetch
    for n, (fr, f) in enumerate(prefetch(read(), 8)):
        t = fr / fps
        warn = []
        if lines is not None:
            if losts[n]:
                warn.append("CAMERA LOST")
            else:
                prm = prms[n]
                for l in lines:
                    px = project(prm, cam, l) * s
                    good = np.isfinite(px).all(1) & (np.abs(px) < 4 * WIDTH).all(1)
                    for seg in np.split(px, np.flatnonzero(~good)):   # break where a point is behind the camera
                        seg = seg[np.isfinite(seg).all(1)]
                        if len(seg) > 1:
                            cv2.polylines(f, [np.round(seg).astype(np.int32)], False, (0, 230, 255), 1, cv2.LINE_AA)
        rows = by_frame.get(fr)
        ball = False
        if rows is not None:
            for r in rows.itertuples():
                if r.kind == "ball":
                    ball = True
                    c = (int((r.x0 + r.x1) / 2 * s), int((r.y0 + r.y1) / 2 * s))
                    cv2.circle(f, c, max(8, int((r.x1 - r.x0) * s)), (255, 255, 0), 2, cv2.LINE_AA)
                    continue
                c = team_bgr.get(int(r.team) if r.team == r.team else -1, (200, 200, 200))
                cx, cy, w = int((r.x0 + r.x1) / 2 * s), int(r.y1 * s), int((r.x1 - r.x0) * s)
                cv2.ellipse(f, (cx, cy), (max(w // 2, 6), 4), 0, -45, 235, c, 2)
                cv2.putText(f, str(int(r.id)), (cx - 8, cy + 14), cv2.FONT_HERSHEY_SIMPLEX, .35, c, 1)
        if not ball:
            warn.append("NO BALL")
        label = f"{int(t // 60):02d}:{int(t % 60):02d}  " + "  ".join(warn)
        cv2.putText(f, label, (11, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 3)
        cv2.putText(f, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255) if not warn else (80, 80, 255), 1)
        enc.stdin.write(f.tobytes())
    cap.release()
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError(f"encoding the review video failed (exit code {enc.returncode})")
    return out


if __name__ == "__main__":
    for r in sys.argv[1:]:
        print(review(r), flush=True)
