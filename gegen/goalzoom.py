"""A zoomed ball pass on the two goal areas of a fixed camera (panorama, two lenses).

The main pass detects in side-by-side tiles as tall as the picture, so at the far goals the ball is 3-4 px and the
detector rarely sees it in flight: shots there went unseen. The goal area alone (a wide, low strip) sent through the
same detector is enlarged about 2.5x top to bottom. Vole half, windows around Veo's shots: a moving ball in 61% of
frames vs 25% in the main pass (cutting the same area from the original 4K lens: 66%, so the zoom is what helps).
Rows are ball candidates in panorama pixels (source "zoom"), merged with the main pass's in gegen.run.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

AREA_M = 30.0     # from the goal line this far up the pitch...
SIDE_M = 26.0     # ...and this far either side of the goal's middle
HIGH_M = 4.0      # ...up to this high (a ball in the air)
MIN_TALL = 0.38   # strips at least this tall for their width (tested: 1376 x 528 px)


def regions(pano, L, W):
    """Pixel boxes (x0, y0, x1, y1) of the two goal areas, left goal first."""
    out = []
    for x0, x1 in ((-3.0, AREA_M), (L - AREA_M, L + 3.0)):
        xs, ys = np.meshgrid(np.linspace(x0, x1, 25), np.linspace(W / 2 - SIDE_M, W / 2 + SIDE_M, 25))
        pts = []
        for z in (0.0, -HIGH_M):
            uv, ok = pano.project(None, np.c_[xs.ravel(), ys.ravel()], z)
            pts.append(uv[ok])
        uv = np.vstack(pts)
        a = np.clip(np.floor(uv.min(0)), 0, None).astype(int)
        b = np.minimum(np.ceil(uv.max(0)), [pano.w, pano.h]).astype(int)
        grow = max(0, int(MIN_TALL * (b[0] - a[0])) - (b[1] - a[1]))   # the model is squeezed into a square: not too flat
        y0 = max(0, a[1] - grow // 2)
        y1 = min(pano.h, y0 + max(b[1] - a[1], int(MIN_TALL * (b[0] - a[0]))))
        out.append((int(a[0]), int(y0), int(b[0]), int(y1)))
    return out


def detect(video, boxes, fps, stride=2, weights=None, resolution=1344, batch=4, ball_min=0.1, max_balls=3, dur=None, log=print):
    """Ball candidates on the boxes of every stride-th frame -> rows (frame, kind, conf, x0..y1 in picture px, t, source)."""
    import cv2
    from tqdm import tqdm
    from .track import detector
    infer, (ball_id, _) = detector(batch, ball_min=ball_min, resolution=resolution, weights=weights, fast=True)
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if dur:
        n = min(n, int(dur * fps))
    rows, buf = [], []

    def flush():
        dets = infer([c for _, _, c in buf])
        for (i, (x0, y0, _, _), _), d in zip(buf, dets):
            b = d[d.class_id == ball_id]
            for k in np.argsort(-b.confidence)[:max_balls]:
                a = b.xyxy[k]
                rows.append(dict(frame=i, kind="ball_cand", conf=float(b.confidence[k]), x0=a[0] + x0, y0=a[1] + y0,
                                 x1=a[2] + x0, y1=a[3] + y0))
        buf.clear()
    for i in tqdm(range(n), unit="f", mininterval=10):
        if i % stride:
            if not cap.grab():
                break
            continue
        ok, f = cap.read()
        if not ok:
            break
        for bx in boxes:
            buf.append((i, bx, f[bx[1]:bx[3], bx[0]:bx[2]].copy()))
        if len(buf) >= batch * 4:
            flush()
    if buf:
        flush()
    df = pd.DataFrame(rows, columns=["frame", "kind", "conf", "x0", "y0", "x1", "y1"])
    log(f"goal zoom: {len(df)} ball candidates on {n // stride} frames")
    return df.assign(t=df.frame / fps, source="zoom")


def main():
    ap = argparse.ArgumentParser(description="zoomed ball pass on the goal areas of a fixed-camera run")
    ap.add_argument("video", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("--weights", type=Path, default=None)
    ap.add_argument("--dur", type=float, default=None)
    a = ap.parse_args()
    from .rig import Pano
    C = np.load(a.run / "camera_C.npy")
    pz = json.loads((a.run / "pitch.json").read_text())
    meta = json.loads((a.run / "meta.json").read_text())
    boxes = regions(Pano(C), pz["L"], pz["W"])
    print("goal areas (px):", boxes)
    detect(a.video, boxes, meta["fps"], meta.get("stride", 2), a.weights, dur=a.dur).to_parquet(a.run / "ball_zoom.parquet")


if __name__ == "__main__":
    main()
