"""Automatic pitch mapping for any pitch size and format (5v5 ... 11v11), no hand-marked points.

1. PnLCalib's keypoint model names pitch points in frames every PROBE_S seconds (posts, box corners, centre-circle
   points, halfway / touchline crossings). It was trained on 11-a-side, but on small pitches the points it finds are
   still the right *kind* of point (a 9v9 penalty box is reported as the six-yard box, which is fine here).
2. One fixed camera (Veo / tripod: it only pans, tilts and zooms) and one pitch template whose sizes are all unknown
   (length, width, goal width, both boxes, centre-circle radius) are fitted to all those frames together. Lines that
   are never in view (the near touchline under the camera) simply follow from the solved camera.
3. A single frame can't tell a big pitch far away from a small one close by: the scale comes from the players
   (median detection-box height of adults, BOX_H_M).
4. The best-fitting frames become anchor frames (landmarks) for the usual camera-following calibration.

Status (2026-12-01): NOT reliable yet. On Eltham (9-a-side night 3G) the numbers looked plausible (camera 5.3 m on a
5.2 m tripod, goals 4.6 m) but the overlay on the video is wrong: the keypoint model reported centre-circle points
where there is no circle, and the fit followed them. Needs a check of the fitted template against the white lines
in the image (and fitting to those lines) before it can be trusted. run.py only uses it as a fallback.
"""
import os

import cv2
import numpy as np
from scipy.optimize import least_squares

from . import pitch as P

PROBE_S = 2.0
KP_THRESHOLD = float(os.environ.get("GEGEN_KP_THRESHOLD", 0.3434))   # PnLCalib's default; the fine-tuned model is less confident
MIN_KP = 4
MAX_FRAMES = 60        # frames in the joint fit (the fit is ~4 numbers per frame)
INIT_ERR_PX = 25       # per-frame start camera must reproject its points this well to join the fit
BOX_H_M = 1.86         # median detection-box height of an adult amateur player (1.915 m for pros, Spain v France)
MIN_BOX_OBS = 15       # keypoint sightings needed before a box's size counts as measured
MAX_ERR_PX = 6.0       # joint-fit median reprojection error above this = no reliable mapping

# template params q: L, W, g (goal width), d1, w1 (inner box), d2, w2 (outer box), r (centre circle)
STD = np.array([105, 68, 7.32, 5.5, 18.32, 16.5, 40.32, 9.15])
_XS = {0: lambda q: 0, 5.5: lambda q: q[3], 16.5: lambda q: q[5], 52.5: lambda q: q[0] / 2,
       88.5: lambda q: q[0] - q[5], 99.5: lambda q: q[0] - q[3], 105: lambda q: q[0]}
_YS = {0: lambda q: 0, 13.84: lambda q: q[1] / 2 - q[6] / 2, 24.84: lambda q: q[1] / 2 - q[4] / 2,
       30.34: lambda q: q[1] / 2 - q[2] / 2, 37.66: lambda q: q[1] / 2 + q[2] / 2, 43.16: lambda q: q[1] / 2 + q[4] / 2,
       54.16: lambda q: q[1] / 2 + q[6] / 2, 68: lambda q: q[1], 34: lambda q: q[1] / 2}
# PnLCalib's 57 keypoints on its 105 x 68 template (utils_calib.keypoint_world_coords_2D)
_KP = [[0, 0], [52.5, 0], [105, 0], [0, 13.84], [16.5, 13.84], [88.5, 13.84], [105, 13.84], [0, 24.84], [5.5, 24.84],
       [99.5, 24.84], [105, 24.84], [0, 30.34], [0, 30.34], [105, 30.34], [105, 30.34], [0, 37.66], [0, 37.66],
       [105, 37.66], [105, 37.66], [0, 43.16], [5.5, 43.16], [99.5, 43.16], [105, 43.16], [0, 54.16], [16.5, 54.16],
       [88.5, 54.16], [105, 54.16], [0, 68], [52.5, 68], [105, 68], [16.5, 26.68], [52.5, 24.85], [88.5, 26.68],
       [16.5, 41.31], [52.5, 43.15], [88.5, 41.31], [19.99, 32.29], [43.68, 31.53], [61.31, 31.53], [85, 32.29],
       [19.99, 35.7], [43.68, 36.46], [61.31, 36.46], [85, 35.7], [11, 34], [16.5, 34], [20.15, 34], [46.03, 27.53],
       [58.97, 27.53], [43.35, 34], [52.5, 34], [61.5, 34], [46.03, 40.47], [58.97, 40.47], [84.85, 34], [88.5, 34], [94, 34]]
_OFF_PLANE = {12, 15, 16, 19}   # post tops (crossbar height)
_CIRCLE = {32: (0, -1), 35: (0, 1), 48: (-.7071, -.7071), 49: (.7071, -.7071), 50: (-1, 0), 51: (0, 0), 52: (1, 0),
           53: (-.7071, .7071), 54: (.7071, .7071)}
_OUTER = {4, 5, 6, 7, 24, 25, 26, 27, 46, 56}    # penalty-box points
_INNER = {8, 9, 10, 11, 20, 21, 22, 23}          # six-yard-box points


def world_fn(k):
    """Keypoint id -> f(q) -> (x, y) metres on the template, or None if not usable."""
    if k in _OFF_PLANE or k > 57:
        return None
    if k in _CIRCLE:
        c = _CIRCLE[k]
        return lambda q: (q[0] / 2 + q[7] * c[0], q[1] / 2 + q[7] * c[1])
    x, y = _KP[k - 1]
    fx, fy = _XS.get(round(x, 2)), _YS.get(round(y, 2))
    return None if fx is None or fy is None else (lambda q: (fx(q), fy(q)))


def probe(video, step=PROBE_S, device="cuda:0", log=print):
    """Named keypoints per sampled frame: [(t, {id: (u, v) full-res px})]."""
    import torch
    import torchvision.transforms.functional as F
    from .autocalib import _models
    I, m, _, _ = _models(device)
    from utils.utils_heatmap import coords_to_dict, get_keypoints_from_heatmap_batch_maxpool
    cap = cv2.VideoCapture(str(video))
    fps, n, w = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(3)
    out = []
    for t in np.arange(step / 2, n / fps, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, fr = cap.read()
        if not ok:
            break
        # shrink like the training images were made (cv2 INTER_AREA): the fine-tuned model is sensitive to the extra
        # smoothing of torchvision's antialiased Resize (finds 1 point instead of 4 on the same frame)
        small = cv2.resize(fr, (960, 540), interpolation=cv2.INTER_AREA)
        x = F.to_tensor(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)).float().unsqueeze(0).to(device)
        with torch.no_grad():
            kp = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool(m(x)[:, :-1]), threshold=KP_THRESHOLD)[0]
        s = w / 960.0
        out.append((float(t), {k: (v["x"] * s, v["y"] * s) for k, v in kp.items()}))
    cap.release()
    log(f"any-size: probed {len(out)} frames")
    return out


def _obs(kps):
    return [(world_fn(k), np.array(uv), k) for k, uv in kps.items() if world_fn(k)]


def _pts(obs, q):
    return np.array([f(q) for f, _, _ in obs], float), np.array([u for _, u, _ in obs], float)


def _init(frames, q, size):
    """Per frame: planar PnP from the template at q, trying a few focal lengths."""
    w, h = size
    out = []
    for t, obs in frames:
        X, U = _pts(obs, q)
        if len(np.unique(X, axis=0)) < 4:
            continue
        X3 = np.c_[X, np.zeros(len(X))]
        best = None
        for f in (700, 1000, 1400, 2000, 2800):
            K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
            ok, rv, tv = cv2.solvePnP(X3, U, K, None, flags=cv2.SOLVEPNP_IPPE)
            if not ok:
                continue
            e = float(np.median(np.linalg.norm(cv2.projectPoints(X3, rv, tv, K, None)[0].reshape(-1, 2) - U, axis=1)))
            if best is None or e < best[0]:
                R = cv2.Rodrigues(rv)[0]
                best = (e, (-R.T @ tv).ravel(), np.r_[rv.ravel(), f])
        if best and best[0] < INIT_ERR_PX:
            out.append(dict(t=t, obs=obs, C=best[1], p=best[2], err=best[0]))
    return out


def fit(frames, q0, size=(1920, 1080), fixed_marks=False, players=None, player_w=0.5):
    """Joint fit: camera centre (x, y; height held at the start median: it sets the unknown scale), per-frame
    rotation + focal, template params. fixed_marks: keep q0[2:] (goal, boxes, circle) as given, fit only L, W.
    players: detection boxes (DataFrame with t, x0, y0, x1, y1): every standing player's head must sit one common
    height above his feet. Far-side pitch points alone leave the camera height vs pitch shape weak (Sunday: 8.0 m
    fitted, 6.5 m true); people at different depths pin it. The common height (template units) is fitted too."""
    fr = _init(frames, q0, size)
    if len(fr) < 3:
        return None
    if len(fr) > MAX_FRAMES:
        fr = [fr[i] for i in np.linspace(0, len(fr) - 1, MAX_FRAMES).astype(int)]
    C0 = np.median([f["C"] for f in fr], axis=0)
    nq = 2 if fixed_marks else len(q0)
    heads = []
    if players is not None:
        w, h = size
        pl = players[(players.conf > 0.6) & (players.y0 > 5) & (players.y1 < h - 5) & (players.x0 > 5) & (players.x1 < w - 5)]
        for f in fr:
            g = pl[(pl.t - f["t"]).abs() < 0.05].head(25)
            heads.append(np.c_[(g.x0 + g.x1).values / 2, g.y1.values, g.y0.values])
    use_pl = sum(len(x) for x in heads) >= 30

    def unpack(z):
        q = np.r_[z[2:4], q0[2:]] if fixed_marks else z[2:2 + nq]
        n = 2 + nq + 4 * len(fr)
        return q, np.r_[z[:2], C0[2]], z[2 + nq:n].reshape(-1, 4), (z[n] if use_pl else None)

    def res(z):
        q, C, ps, hp = unpack(z)
        cam, out = P.Camera(C, size), []
        for i, (f, p) in enumerate(zip(fr, ps)):
            X, U = _pts(f["obs"], q)
            uv, ok = cam.project(p, X)
            out.append(np.where(ok[:, None], uv - U, 300).ravel())
            if use_pl and len(heads[i]):
                g = heads[i]
                gp = np.c_[g[:, :2], np.ones(len(g))] @ np.linalg.inv(cam.H(p)).T
                R = cv2.Rodrigues(p[:3])[0]
                X3 = np.c_[gp[:, :2] / gp[:, 2:], np.full(len(g), -hp)]
                c = (X3 - C) @ R.T
                v = c[:, 1] / np.maximum(c[:, 2], 1e-6) * p[3] + cam.pp[1]
                out.append(player_w * (v - g[:, 2]))
        return np.concatenate(out)

    z0 = np.r_[C0[:2], q0[:nq], np.concatenate([f["p"] for f in fr])]
    if use_pl:
        z0 = np.r_[z0, 0.27 * abs(C0[2])]   # a person is roughly a quarter of a Veo mast's height
    lb, ub = np.full(len(z0), -np.inf), np.full(len(z0), np.inf)
    lb[2:2 + nq], ub[2:2 + nq] = 0.3, 400
    r = least_squares(res, z0, loss="soft_l1", f_scale=8.0, max_nfev=300, bounds=(lb, ub))
    q, C, ps, hp = unpack(r.x)
    if use_pl:
        return dict(q=q, C=C, ps=ps, frames=fr, med_err=float(np.median(np.abs(r.fun))), person_h=float(hp))
    return dict(q=q, C=C, ps=ps, frames=fr, med_err=float(np.median(np.abs(r.fun))))


def heights(r, players, size=(1920, 1080), tol=0.04):
    """Standing heights (template units) of players in the fitted frames: foot -> ground point, head row -> height."""
    w, h = size
    cam, hs = P.Camera(r["C"], size), []
    pl = players[(players.kind == "player") & (players.conf > 0.6) & (players.y0 > 5) & (players.y1 < h - 5)
                 & (players.x0 > 5) & (players.x1 < w - 5)]
    for f, p in zip(r["frames"], r["ps"]):
        g = pl[(pl.t - f["t"]).abs() < tol]
        if g.empty:
            continue
        R = cv2.Rodrigues(p[:3])[0]
        Pm, H = cam.K(p[3]) @ np.c_[R, -R @ cam.C], cam.H(p)
        gp = np.c_[(g.x0 + g.x1).values / 2, g.y1.values, np.ones(len(g))] @ np.linalg.inv(H).T
        X = np.c_[gp[:, :2] / gp[:, 2:], np.zeros(len(g)), np.ones(len(g))]
        vh = g.y0.values
        hs.extend(np.abs((vh * (X @ Pm[2]) - X @ Pm[1]) / (Pm[1, 2] - vh * Pm[2, 2])))
    hs = np.asarray(hs)
    return hs[np.isfinite(hs)]


def _marks(q, frames):
    """Template params (metres) -> pitch.MARK. The model calls a small-sided pitch's penalty box the six-yard box,
    so a box counts only if its points were actually seen; with one box seen, that is the penalty box."""
    seen = lambda ids: sum(k in ids for f in frames for _, _, k in f["obs"])
    L, W, g, d1, w1, d2, w2, r = q
    inner, outer = seen(_INNER) >= MIN_BOX_OBS, seen(_OUTER) >= MIN_BOX_OBS
    if outer and inner:
        box, gbox = (d2, w2), (d1, w1)
    elif outer or inner:
        box, gbox = ((d2, w2) if outer else (d1, w1)), (0.0, 0.0)
    else:
        box, gbox = (P.STANDARD_MARKS["box_d"] * L / 105, P.STANDARD_MARKS["box_w"] * W / 68), (0.0, 0.0)
    return dict(box_d=float(box[0]), box_w=float(box[1]), gbox_d=float(gbox[0]), gbox_w=float(gbox[1]),
                circle_r=float(r), spot=float(box[0] * 11 / 16.5), goal_w=float(g))


def landmarks_from(r, s, size=(1920, 1080), n_frames=8):
    """Anchor frames for pitch.calibrate_video: each fitted frame's visible template points, in metres."""
    q, cam = r["q"] * s, P.Camera(r["C"] * s, size)
    pts_m = np.array([world_fn(k)(q) for k in range(1, 58) if world_fn(k)])
    pts_m = pts_m[(pts_m[:, 0] >= 0) & (pts_m[:, 0] <= q[0]) & (pts_m[:, 1] >= 0) & (pts_m[:, 1] <= q[1])]
    best = sorted(zip(r["frames"], r["ps"]), key=lambda fp: np.median(np.linalg.norm(
        cam.project(fp[1], _pts(fp[0]["obs"], q)[0])[0] - _pts(fp[0]["obs"], q)[1], axis=1)))
    frames = []
    for f, p in sorted(best[:n_frames], key=lambda fp: fp[0]["t"]):
        uv, ok = cam.project(p, pts_m)
        ok &= (uv[:, 0] > 0.03 * size[0]) & (uv[:, 0] < 0.97 * size[0]) & (uv[:, 1] > 0.03 * size[1]) & (uv[:, 1] < 0.97 * size[1])
        if ok.sum() >= 4:
            frames.append(dict(t=f["t"], points=np.c_[pts_m[ok], uv[ok]].round(2).tolist()))
    return frames


def auto_landmarks(video, players, log=print, device="cuda:0"):
    """Returns (landmarks dict with pitch size + markings, or None; report)."""
    from .autocalib import available
    if not available():
        return None, dict(reason="keypoint model not installed")
    cap = cv2.VideoCapture(str(video))
    size = (int(cap.get(3)), int(cap.get(4)))
    cap.release()
    probes = probe(video, device=device, log=log)
    frames = [(t, o) for t, kps in probes if len(o := _obs(kps)) >= MIN_KP]
    best = None
    for scale in (1.0, 0.7):   # start from an 11-a-side and a small-sided template
        q0 = STD * scale
        q0[2:] = STD[2:] * max(scale, 0.6)
        r = fit(frames, q0, size)
        if r and (best is None or r["med_err"] < best["med_err"]):
            best = r
    report = dict(method="any-size", probed=len(probes), usable=len(frames))
    if best is None or best["med_err"] > MAX_ERR_PX:
        report["reason"] = "the pitch markings couldn't be matched reliably" + (f" (error {best['med_err']:.1f} px)" if best else "")
        return None, report
    hs = heights(best, players, size)
    if len(hs) < 30:
        report["reason"] = "too few players seen to measure the pitch size"
        return None, report
    s = BOX_H_M / float(np.median(hs))
    q = best["q"] * s
    marks = _marks(q, best["frames"])
    report.update(fit_frames=len(best["frames"]), error_px=round(best["med_err"], 1), players=int(len(hs)),
                  pitch=[round(float(q[0]), 1), round(float(q[1]), 1)], camera_height_m=round(abs(best["C"][2]) * s, 1),
                  marks={k: round(v, 2) for k, v in marks.items()})
    log(f"any-size: {report}")
    if not plausible(q[0], q[1]):   # a wrong scale: following the camera on it took ~2.5x real time for nothing
        report["reason"] = f"the measured pitch ({q[0]:.0f} x {q[1]:.0f} m) is not a real pitch size"
        return None, report
    lm = landmarks_from(best, s, size)
    if not lm:
        report["reason"] = "no frame showed enough of the pitch"
        return None, report
    return dict(pitch=f"{q[0]:.1f}x{q[1]:.1f}", marks=marks, auto="any-size", frames=lm), report


def plausible(L, W):
    """Any real pitch, 5-a-side to the largest 11-a-side (120 x 90 m), with some slack for measuring error."""
    return 20 <= L <= 125 and 12 <= W <= 95 and W <= L


def _prior_marks(L, W):
    """Markings nobody clicked: typical sizes for a pitch of this length (11v11 / 9v9 / 7v7 / 5v5)."""
    if L >= 85:
        return dict(box_d=16.5, box_w=40.32, gbox_d=5.5, gbox_w=18.32, circle_r=9.15, spot=11.0, goal_w=7.32)
    if L >= 60:
        return dict(box_d=13.0, box_w=min(32.0, W - 6), gbox_d=0.0, gbox_w=0.0, circle_r=7.0, spot=9.0, goal_w=4.88)
    if L >= 42:
        return dict(box_d=9.0, box_w=min(18.0, W - 6), gbox_d=0.0, gbox_w=0.0, circle_r=6.0, spot=8.0, goal_w=3.66)
    return dict(box_d=6.0, box_w=min(12.0, W - 4), gbox_d=0.0, gbox_w=0.0, circle_r=4.0, spot=5.0, goal_w=3.66)


def from_clicks(landmarks, players, size=(1920, 1080), log=print):
    """Hand-marked points with no pitch size given ("pitch": "auto"): each clicked point is named by its position on
    the standard 105 x 68 diagram; the camera and every pitch size are fitted to them and scaled by player heights.
    Returns landmarks in the fitted pitch's own metres, with "pitch" and "marks" set."""
    frames = []
    for fr in landmarks["frames"]:
        obs = []
        for x, y, u, v in fr["points"]:
            k = next((i + 1 for i, p in enumerate(_KP) if abs(p[0] - x) < 0.05 and abs(p[1] - y) < 0.05 and world_fn(i + 1)), None)
            if k:
                obs.append((world_fn(k), np.array([u, v], float), k))
        if len(obs) >= MIN_KP:
            frames.append((fr["t"], obs))
    best = None
    for scale in (1.0, 0.7):
        q0 = STD * scale
        q0[2:] = STD[2:] * max(scale, 0.6)
        r = fit(frames, q0, size)
        if r and (best is None or r["med_err"] < best["med_err"]):
            best = r
    if best is None:
        raise ValueError("couldn't fit the pitch to these points: mark 4+ named spots per frame, spread out")
    hs = heights(best, players, size, tol=0.05)
    if len(hs) < 20:
        raise ValueError("too few players in the marked frames to measure the pitch size")
    s = BOX_H_M / float(np.median(hs))
    q = best["q"] * s
    seen = {k for f in best["frames"] for _, _, k in f["obs"]}
    marks = _prior_marks(q[0], q[1])
    if seen & _OUTER:
        marks.update(box_d=float(q[5]), box_w=float(q[6]), spot=float(q[5]) * 11 / 16.5)
    if seen & _INNER:
        marks.update(gbox_d=float(q[3]), gbox_w=float(q[4]))
    if seen & set(_CIRCLE):
        marks.update(circle_r=float(q[7]))
    if seen & {13, 14, 17, 18}:
        marks.update(goal_w=float(q[2]))
    # place every point with the markings that get drawn: a marking the fit didn't see (e.g. the circle, when its
    # frame dropped out) is left unmeasured in q and could be anything (a 50 m circle put clicks 400 m off the pitch)
    q = q.copy()
    q[2:8] = [marks["goal_w"], marks["gbox_d"], marks["gbox_w"], marks["box_d"], marks["box_w"], marks["circle_r"]]
    log(f"pitch from your points: {q[0]:.1f} x {q[1]:.1f} m, camera {abs(best['C'][2]) * s:.1f} m up, "
        f"fit error {best['med_err']:.1f} px, {len(hs)} players")
    # fitted frames: points spread over the whole pitch from the one shared camera. Clicks on a zoomed-in camera sit
    # in a thin strip on the far side, and a homography from those alone throws the near side into the sky.
    cam, fitted, out = P.Camera(best["C"], size), {}, []
    gx, gy = np.meshgrid(np.linspace(0, best["q"][0], 5), np.linspace(0, best["q"][1], 5))
    for f, p in zip(best["frames"], best["ps"]):
        uvw = np.c_[gx.ravel(), gy.ravel(), np.ones(gx.size)] @ cam.H(p).T
        ok = uvw[:, 2] > 1e-9   # in front of the camera
        uv = uvw[ok, :2] / uvw[ok, 2:]
        fitted[f["t"]] = [[round(float(x * s), 2), round(float(y * s), 2), float(u), float(v)]
                          for x, y, (u, v) in zip(gx.ravel()[ok], gy.ravel()[ok], uv)]
    for fr in landmarks["frames"]:
        if len(fitted.get(fr["t"], [])) >= 4:
            out.append(dict(t=fr["t"], points=fitted[fr["t"]]))
            continue
        pts = []
        for x, y, u, v in fr["points"]:
            k = next((i + 1 for i, p in enumerate(_KP) if abs(p[0] - x) < 0.05 and abs(p[1] - y) < 0.05 and world_fn(i + 1)), None)
            if k:
                px, py = world_fn(k)(q)
                pts.append([round(float(px), 2), round(float(py), 2), u, v])
        if len(pts) >= 4:
            out.append(dict(t=fr["t"], points=pts))
    return dict(pitch=f"{q[0]:.1f}x{q[1]:.1f}", marks=marks, auto="clicks", frames=out)
