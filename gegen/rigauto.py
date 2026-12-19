"""Find a two-lens rig's pitch map from the footage itself (gegen.rig): no marked points.

Each lens's background (the median of frames spread over the match: players average out, the paint stays) gives a
mask of white paint on the green. A rig (mast spot, each lens's direction, pitch size; the lens shapes are those of
the camera model and stay fixed) is good when the pitch lines it projects land on that paint. refine() moves a
starting rig until they do; find() tries the grounds seen before (data/rigs/*.json) and keeps the best that fits.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from . import rig as R

HALF = 2                # work at half the lens resolution (enough for paint ~6 px wide at 4K)
CAP = 20.0              # px (half res): a line point this far from paint counts as missing, however far it is
NEAR = 3.0              # px (half res): a line point this close to paint is on it
GOOD = 0.55             # share of a rig's visible line points on paint for the map to be trusted
STEP_M = 0.5            # metres between line points
BG_FRAMES = 15


def background(path, n=BG_FRAMES, t0=None, t1=None):
    """Median of n frames of one lens video, at half resolution (BGR)."""
    cap = cv2.VideoCapture(str(path))
    fps, total = cap.get(cv2.CAP_PROP_FPS) or 25, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    a, b = int((t0 or 0) * fps), int(t1 * fps) if t1 else total
    a, b = max(0, a), min(total, b) if b > a else total
    frames = []
    for i in np.linspace(a + 0.05 * (b - a), a + 0.95 * (b - a), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            frames.append(cv2.resize(f, (f.shape[1] // HALF, f.shape[0] // HALF), interpolation=cv2.INTER_AREA))
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames could be read from {path}")
    return np.median(np.stack(frames), 0).astype(np.uint8)


def paint(bg):
    """White paint on the pitch: thin bright unsaturated strokes, inside the green area."""
    g = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
    strokes = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 25
    green = cv2.inRange(hsv, (30, 30, 30), (95, 255, 255))
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) > 0
    return strokes & (hsv[..., 1] < 90) & green


COARSE = (80.0, 40.0)   # px caps of the first passes: far-off lines still feel the paint, then CAP for the final fit


def distances(bgs, cap=CAP):
    """Per lens: distance (half-res px) of every pixel to the nearest paint, capped."""
    return {k: np.minimum(cv2.distanceTransform((~paint(b)).astype(np.uint8), cv2.DIST_L2, 3), cap).astype(np.float32)
            for k, b in bgs.items()}


def _pack(rig):
    return np.r_[rig["C"], rig["L"], rig["W"], *[rig["lenses"][k]["rvec"] for k in sorted(rig["lenses"])]]


def _unpack(x, rig):
    out = json.loads(json.dumps(rig))
    out["C"], out["L"], out["W"] = list(x[:3]), float(x[3]), float(x[4])
    for i, k in enumerate(sorted(rig["lenses"])):
        out["lenses"][k]["rvec"] = list(x[5 + 3 * i:8 + 3 * i])
    return out


def _points(L, W):
    pts = np.vstack([v[::max(1, int(round(STEP_M / 0.25)))] for v in R.lines(L, W).values()])
    return np.c_[pts, np.zeros(len(pts))]


LIMITS = dict(h=(3.0, 25.0), back=(-5.0, 40.0), L=(40.0, 120.0), W=(25.0, 90.0), ratio=(0.5, 0.8))   # mast height,
# mast distance behind the near touchline, pitch length / width and width / length: anything else is not a rig
# (unbounded, the fit can lower the mast to the ground and lay every line onto one stripe of paint)


def _bounds(rig):
    """Penalty for leaving the plausible ranges."""
    h, back, L, W = -rig["C"][2], rig["C"][1] - rig["W"], rig["L"], rig["W"]
    pen = 0.0
    for v, (lo, hi) in ((h, LIMITS["h"]), (back, LIMITS["back"]), (L, LIMITS["L"]), (W, LIMITS["W"]), (W / max(L, 1), LIMITS["ratio"])):
        pen += max(0.0, lo - v) + max(0.0, v - hi)
    return 100.0 * pen


def cost(rig, dist):
    """(mean capped distance of the projected line points to paint, plus leaving the plausible ranges; share of
    visible line points on paint)."""
    cap = float(next(iter(dist.values())).max())
    pts = _points(rig["L"], rig["W"])
    tot, on, vis = 0.0, 0, 0
    for k, lens in R.lenses_of(rig).items():
        uv, ok = lens.project(pts)
        uv = uv[ok] / HALF
        dd = cv2.remap(dist[k], uv[:, 0:1].astype(np.float32), uv[:, 1:2].astype(np.float32), cv2.INTER_LINEAR,
                       borderValue=cap).ravel() if len(uv) else np.zeros(0)
        tot += dd.sum() + cap * (~ok).sum()   # a line point no lens shows costs the most: no running off the picture
        on += int((dd <= NEAR).sum())
        vis += len(dd)
    return tot / (len(pts) * len(dist)) + _bounds(rig), on / max(vis, 1)


def refine(rig, bgs, log=print):
    """Move the mast, the lens directions and the pitch size until the projected lines sit on the paint: coarse
    passes first (distances capped far out, so lines tens of px off still feel the paint), then the fine one."""
    from scipy.optimize import minimize
    out = rig
    for cap in (*COARSE, CAP):
        dist = distances(bgs, cap)
        x0 = _pack(out)
        scale = np.r_[2.0, 2.0, 0.5, 3.0, 2.0, [0.02] * (len(x0) - 5)]   # metres / radians a step of 1 means
        f = lambda z: cost(_unpack(x0 + z * scale, out), dist)[0]
        best = minimize(f, np.zeros_like(x0), method="Powell", options=dict(maxiter=6000, xtol=1e-3, ftol=1e-5))
        out = _unpack(x0 + best.x * scale, out)
    c, share = cost(out, dist)
    log(f"rig refined: pitch {out['L']:.1f} x {out['W']:.1f} m, mast {-out['C'][2]:.1f} m up; {share:.0%} of line points on paint")
    out["pano"] = R.pano_for(out).params.tolist()
    return out, share


def known(folder):
    return [json.loads(p.read_text()) for p in sorted(Path(folder).glob("*.json"))] if Path(folder).exists() else []


def find(bgs, folder, log=print):
    """Best rig for these lens backgrounds from the grounds seen before, refined: (rig, share on paint) or (None, 0)."""
    dist = distances(bgs)
    tries = []
    for rig in known(folder):
        if set(rig["lenses"]) != set(bgs):
            continue
        sizes_ok = all(tuple(rig["lenses"][k]["size"]) == (b.shape[1] * HALF, b.shape[0] * HALF) for k, b in bgs.items())
        if sizes_ok:
            tries.append((cost(rig, dist)[0], rig))
    if not tries:
        return None, 0.0
    start = min(tries, key=lambda t: t[0])[1]
    return refine(start, bgs, log)
