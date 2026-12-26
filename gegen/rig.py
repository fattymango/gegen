"""Two fixed lenses side by side on one mast (reco.cam-style DJI rigs): one panorama and one pitch map per match.

python -m gegen.rig sync LEFT RIGHT                     how many seconds the right video is behind the left (audio)
python -m gegen.rig fit POINTS.json RIG.json            both lens models, the mast position and the pitch size
python -m gegen.rig render RIG.json LEFT RIGHT OUT.mp4 --start S --dur D [--offset O]   the panorama video
python -m gegen.rig camera RIG.json RUN_DIR             the fixed pitch map of a run (camera.parquet, pitch.json)
python -m gegen.rig still VIDEO T OUT.jpg               a frame to mark pitch points on
python -m gegen.rig check RIG.json LEFT RIGHT T DIR     the fitted pitch drawn on both lenses and the panorama

The panorama is spherical about a vertical axis through the mast: u = azimuth, v = angle below the horizon, both
at f px per radian. Verticals stay vertical, every player is in the picture all match, and since the mast never
moves the pitch map is one fit for the whole match (no camera following).

World: pitch metres x (left goal line 0..L), y (far touchline 0..W near), z down (ground 0, lenses at z = -h).
Lens: OpenCV fisheye model (k1, k2), its own rotation, focal length and centre; both lenses share the mast spot.

POINTS.json: {"size": {"left": [w, h], "right": [w, h]}, "pitch": "auto" | "100x64",
              "points": {"left": [[name, u, v], ...], "right": [...]}}
name is a landmark (corner_far_left, half_near, centre, box_left_near_front, ...: LANDMARKS) or a line the pixel
lies anywhere on (touch_far, halfway, circle, box_right_front, ...: LINES). With "pitch": "auto" at least two
points must be on fixed-size markings (boxes, goal areas, circle, spots): those set the scale.
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

M = dict(box_d=16.5, box_w=40.32, gbox_d=5.5, gbox_w=18.32, circle_r=9.15, spot=11.0, goal_w=7.32)
LENSES = ("left", "right")


def landmarks(L, W, m=M):
    """Named pitch points in metres."""
    hw, r = W / 2, m["circle_r"]
    d = dict(corner_far_left=(0, 0), corner_far_right=(L, 0), corner_near_left=(0, W), corner_near_right=(L, W),
             half_far=(L / 2, 0), half_near=(L / 2, W), centre=(L / 2, hw), circle_far=(L / 2, hw - r),
             circle_near=(L / 2, hw + r), spot_left=(m["spot"], hw), spot_right=(L - m["spot"], hw))
    for side, x0, s in (("left", 0, 1), ("right", L, -1)):
        for box in ("box", "gbox"):
            dd, ww = m[box + "_d"], m[box + "_w"]
            d[f"{box}_{side}_far_line"], d[f"{box}_{side}_near_line"] = (x0, hw - ww / 2), (x0, hw + ww / 2)
            d[f"{box}_{side}_far_front"], d[f"{box}_{side}_near_front"] = (x0 + s * dd, hw - ww / 2), (x0 + s * dd, hw + ww / 2)
        d[f"post_{side}_far"], d[f"post_{side}_near"] = (x0, hw - m["goal_w"] / 2), (x0, hw + m["goal_w"] / 2)
    return {k: np.array(v, float) for k, v in d.items()}


def lines(L, W, m=M):
    """Named pitch lines as polylines in metres."""
    hw, r = W / 2, m["circle_r"]
    a = np.linspace(0, 2 * np.pi, 97)
    out = dict(touch_far=[(0, 0), (L, 0)], touch_near=[(0, W), (L, W)], goal_left=[(0, 0), (0, W)],
               goal_right=[(L, 0), (L, W)], halfway=[(L / 2, 0), (L / 2, W)],
               circle=np.c_[L / 2 + r * np.cos(a), hw + r * np.sin(a)])
    for side, x0, s in (("left", 0, 1), ("right", L, -1)):
        for box in ("box", "gbox"):
            dd, ww = m[box + "_d"], m[box + "_w"]
            out[f"{box}_{side}_front"] = [(x0 + s * dd, hw - ww / 2), (x0 + s * dd, hw + ww / 2)]
            out[f"{box}_{side}_far_side"] = [(x0, hw - ww / 2), (x0 + s * dd, hw - ww / 2)]
            out[f"{box}_{side}_near_side"] = [(x0, hw + ww / 2), (x0 + s * dd, hw + ww / 2)]
        k = np.arccos((m["box_d"] - m["spot"]) / r)
        b = np.linspace(-k, k, 25) + (0 if s == 1 else np.pi)
        out[f"arc_{side}"] = np.c_[x0 + s * m["spot"] + r * np.cos(b), hw + r * np.sin(b)]
    return {k: _dense(np.asarray(v, float)) for k, v in out.items()}


def _dense(pl, step=0.25):
    seg = [a + (b - a) * np.linspace(0, 1, max(2, int(np.hypot(*(b - a)) / step)), endpoint=False)[:, None] for a, b in zip(pl[:-1], pl[1:])]
    return np.vstack(seg + [pl[-1:]])


FIXED_SIZE = ("box", "gbox", "post", "spot", "circle", "arc", "centre")   # names on markings of a set size


class Lens:
    """One fisheye lens on the mast: world (x, y, z down) -> picture pixels."""

    def __init__(self, rvec, K, D, size, C):
        self.rvec, self.K, self.D = np.asarray(rvec, float), np.asarray(K, float), np.asarray(D, float)
        self.size, self.C = tuple(size), np.asarray(C, float)
        self.R = cv2.Rodrigues(self.rvec)[0]

    def project_dirs(self, d):
        """Directions from the mast (N, 3) -> (pixels (N, 2), in front of the lens and inside the picture)."""
        c = d @ self.R.T
        ok = c[:, 2] > 1e-6
        uv = cv2.fisheye.projectPoints(c.reshape(-1, 1, 3).astype(np.float64), np.zeros(3), np.zeros(3), self.K, self.D)[0].reshape(-1, 2)
        th = np.arctan2(np.hypot(c[:, 0], c[:, 1]), c[:, 2])
        ok &= th < np.radians(95)   # the fisheye model folds back past ~100 degrees
        w, h = self.size
        ok &= (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
        return uv, ok

    def project(self, X):
        return self.project_dirs(np.asarray(X, float) - self.C)


class Pano:
    """The panorama: u = (azimuth - phi0) * f, v = (angle below the horizon - el0) * f, mast at C = (x, y, -h).
    Same interface the rest of Gegen uses for a camera (w, h, project, to_pitch), for every frame."""

    def __init__(self, C):
        C = np.asarray(C, float)
        self.C, self.f, self.phi0, self.el0 = C[:3], C[3], C[4], C[5]
        self.w, self.h = int(C[6]), int(C[7])
        self.mid = C[8] if len(C) > 8 else self.phi0 + self.w / self.f / 2

    @property
    def params(self):
        return np.r_[self.C, self.f, self.phi0, self.el0, self.w, self.h, self.mid]

    def _az(self, dx, dy):
        return self.mid + np.angle(np.exp(1j * (np.arctan2(dy, dx) - self.mid)))   # unwrapped around the view centre

    def project(self, p, xy, z=0.0):
        """Pitch points (N, 2) [at height -z above the ground] -> (pixels, ok). p is ignored: the mast never moves."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        dx, dy = xy[:, 0] - self.C[0], xy[:, 1] - self.C[1]
        el = np.arctan2(z - self.C[2], np.hypot(dx, dy))
        uv = np.c_[(self._az(dx, dy) - self.phi0) * self.f, (el - self.el0) * self.f]
        return uv, np.isfinite(uv).all(1)

    def to_pitch(self, u, v):
        """Pixels -> ground point in metres; NaN above the horizon."""
        phi, el = self.phi0 + np.asarray(u, float) / self.f, self.el0 + np.asarray(v, float) / self.f
        r = np.where(el > 1e-3, -self.C[2] / np.tan(np.clip(el, 1e-3, None)), np.nan)
        return np.c_[self.C[0] + r * np.cos(phi), self.C[1] + r * np.sin(phi)]

    def dirs(self):
        """Unit direction from the mast of every pixel centre (h, w, 3)."""
        phi = self.phi0 + (np.arange(self.w) + 0.5) / self.f
        el = self.el0 + (np.arange(self.h) + 0.5) / self.f
        P, E = np.meshgrid(phi, el)
        return np.dstack([np.cos(P) * np.cos(E), np.sin(P) * np.cos(E), np.sin(E)])


# ---------------------------------------------------------------- fitting the rig from marked pitch points

def _unpack(x, sizes, pitch):
    C, i = x[:3], 3
    if pitch is None:
        L, W, i = x[3], x[4], 5
    else:
        L, W = pitch
    lenses = {}
    for name in sizes:
        rv, f, cx, cy, k1, k2 = x[i:i + 3], x[i + 3], x[i + 4], x[i + 5], x[i + 6], x[i + 7]
        lenses[name] = Lens(rv, [[f, 0, cx], [0, f, cy], [0, 0, 1]], [k1, k2, 0, 0], sizes[name], C)
        i += 8
    return C, L, W, lenses


def _seg_dist(p, poly):
    """Distance from each pixel p (N, 2) to a pixel polyline (M, 2)."""
    a, b = poly[:-1], poly[1:]
    ab = b - a
    t = np.clip(((p[:, None] - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-9), 0, 1)
    return np.linalg.norm(p[:, None] - (a + t[..., None] * ab), axis=-1).min(1)


OFF = 3000.0   # px: a marked point the lens model puts outside its picture (worse than any real miss)


def _residuals(x, obs, sizes, pitch):
    C, L, W, lenses = _unpack(x, sizes, pitch)
    LM, LN = landmarks(L, W), lines(L, W)
    out = []
    for name, pts in obs.items():
        lens = lenses[name]
        for key, u, v in pts:
            if key in LM:
                uv, ok = lens.project_dirs(np.r_[LM[key], 0.0][None] - C)
                out += list(uv[0] - (u, v)) if ok[0] else [OFF, OFF]
            else:
                uv, ok = lens.project_dirs(np.c_[LN[key], np.zeros(len(LN[key]))] - C)
                out += [_seg_dist(np.array([[u, v]]), uv[ok])[0] if ok.sum() >= 2 else OFF, 0.0]
    return np.array(out)


def _look(C, target):
    """Rotation vector of a lens at C looking at target (world, z down), picture upright."""
    fwd = np.asarray(target, float) - C
    fwd /= np.linalg.norm(fwd)
    right = np.cross([0, 0, 1.0], fwd)   # z is down: down x forward = picture right (+x seen from the near side)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    return cv2.Rodrigues(np.array([right, down, fwd]))[0].ravel()


def fit(spec, log=print):
    """POINTS spec -> rig dict (lenses, mast, pitch size, panorama) and per-point residuals in pixels."""
    from scipy.optimize import least_squares
    sizes = {k: tuple(v) for k, v in spec["size"].items()}
    obs = {k: [(p[0], float(p[1]), float(p[2])) for p in v] for k, v in spec["points"].items()}
    known = set(landmarks(100, 64)) | set(lines(100, 64))
    bad = [p[0] for v in obs.values() for p in v if p[0] not in known]
    assert not bad, f"unknown point names: {bad}"
    pitch = None if str(spec.get("pitch", "auto")).lower() == "auto" else tuple(float(v) for v in str(spec["pitch"]).lower().split("x"))
    if pitch is None:
        fixed = sum(p[0].startswith(FIXED_SIZE) for v in obs.values() for p in v)
        assert fixed >= 2, "pitch size unknown: mark at least two points on boxes / goal areas / circle, or give the size"
    L0, W0 = pitch or (100.0, 64.0)
    best = None
    for h0 in (6.0, 10.0, 15.0):   # mast height and set-back: start from a few guesses, keep the best fit
        for back in (3.0, 10.0):
            C0 = np.array([L0 / 2, W0 + back, -h0])
            x0 = list(C0) + ([L0, W0] if pitch is None else [])
            for name in sizes:
                w, h = sizes[name]
                tgt = (L0 / 4 if name == "left" else 3 * L0 / 4, W0 / 2, 0.0)
                x0 += list(_look(C0, tgt)) + [w / 2.6, w / 2, h / 2, 0.0, 0.0]
            x0 = np.array(x0)
            # plausible ranges keep the solver off far-away nonsense (a mast 700 m back, a pitch -600 m wide)
            lo = [-30, 0, -40] + ([20, 12] if pitch is None else [])
            hi = [L0 + 30 if pitch else 150, 200, -1.5] + ([125, 95] if pitch is None else [])
            for name in sizes:
                w, h = sizes[name]
                lo += [-np.inf] * 3 + [w / 8, 0.35 * w, 0.35 * h, -1.5, -1.5]
                hi += [np.inf] * 3 + [w, 0.65 * w, 0.65 * h, 1.5, 1.5]
            x0 = np.clip(x0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
            # plain least squares from the rough start, then robust to the odd mis-marked point
            r = least_squares(_residuals, x0, args=(obs, sizes, pitch), x_scale="jac", bounds=(lo, hi), max_nfev=4000)
            r = least_squares(_residuals, r.x, args=(obs, sizes, pitch), loss="soft_l1", f_scale=8.0, x_scale="jac",
                              bounds=(lo, hi), max_nfev=4000)
            if best is None or r.cost < best.cost:
                best = r
    C, L, W, lenses = _unpack(best.x, sizes, pitch)
    res = _residuals(best.x, obs, sizes, pitch).reshape(-1, 2)
    per = [dict(lens=k, name=p[0], err=float(np.hypot(*res[i]))) for i, (k, p) in enumerate((k, p) for k, v in obs.items() for p in v)]
    rig = dict(C=C.tolist(), L=float(L), W=float(W),
               lenses={k: dict(size=list(v.size), rvec=v.rvec.tolist(), K=v.K.tolist(), D=v.D.tolist()) for k, v in lenses.items()})
    rig["pano"] = pano_for(rig).params.tolist()
    errs = np.array([p["err"] for p in per])
    log(f"rig fit: pitch {L:.1f} x {W:.1f} m, mast at x {C[0]:.1f} y {C[1]:.1f} m, {-C[2]:.1f} m up; "
        f"point error median {np.median(errs):.1f} px, worst {errs.max():.1f} px ({per[int(errs.argmax())]['name']})")
    return rig, per


def lenses_of(rig):
    return {k: Lens(v["rvec"], v["K"], v["D"], v["size"], rig["C"]) for k, v in rig["lenses"].items()}


def pano_for(rig, scale=1.0, margin_deg=3.0, head_m=2.2):
    """The panorama that just holds the pitch (and the heads of players on the far touchline), at the lenses'
    own resolution (fisheye focal length = px per radian) times scale."""
    C, L, W = np.asarray(rig["C"], float), rig["L"], rig["W"]
    side_deg = rig.get("margin_deg", margin_deg)   # wider sideways for a rough fit, so the pitch ends aren't cut off
    f = scale * np.mean([v["K"][0][0] for v in rig["lenses"].values()])
    edge = np.vstack([_dense(np.array(pl, float), 1.0) for pl in ([(0, 0), (L, 0)], [(L, 0), (L, W)], [(L, W), (0, W)], [(0, W), (0, 0)])])
    mid = np.arctan2(W / 2 - C[1], L / 2 - C[0])
    tmp = Pano(np.r_[C, f, 0.0, 0.0, 1, 1, mid])
    az = tmp._az(edge[:, 0] - C[0], edge[:, 1] - C[1])
    r = np.hypot(edge[:, 0] - C[0], edge[:, 1] - C[1])
    m = np.radians(margin_deg)
    el_top = np.arctan2(-C[2] - head_m, r).min() - m
    el_bot = min(np.arctan2(-C[2], r).max() + m, np.radians(85))
    phi0, phi1 = az.min() - np.radians(side_deg), az.max() + np.radians(side_deg)   # (top and bottom stay tight: sky and
    # the ground under the mast are pixels every later step pays for)
    return Pano(np.r_[C, f, phi0, el_top, round((phi1 - phi0) * f / 16) * 16, round((el_bot - el_top) * f / 16) * 16, mid])


# ---------------------------------------------------------------- the panorama video

SEAM_PX = 30   # panorama px over which the picture passes from one lens to the other


def maps(rig, pano, feather_px=150, seam_px=SEAM_PX):
    """Per lens: remap tables pano -> lens picture, and blend weights. Where the lenses overlap, each spot comes from
    the lens that sees it nearer its own centre (sharpest, least stretched), passing to the other over a narrow seam
    (seam_px): mixing them evenly across the whole overlap, as before, doubled anything the two lens models put a few
    px apart and smeared the grass with both lenses' stretched edges (1080p rig: the overlap was ~45% of the width)."""
    D = pano.dirs().reshape(-1, 3)
    out, ang = {}, {}
    for k, lens in lenses_of(rig).items():
        uv, ok = lens.project_dirs(D)
        w, h = lens.size
        edge = np.minimum.reduce([uv[:, 0], w - 1 - uv[:, 0], uv[:, 1], h - 1 - uv[:, 1]])
        wt = np.where(ok, np.clip(edge / feather_px, 0, 1), 0.0)
        c = D @ lens.R.T
        ang[k] = np.where(ok, np.arctan2(np.hypot(c[:, 0], c[:, 1]), c[:, 2]), np.inf)   # angle off the lens's axis
        uv = np.where(ok[:, None], uv, -1)
        out[k] = (uv, wt)
    if len(out) == 2:   # the nearer-to-centre lens wins; a short ramp (seam_px of panorama) around where they are equal
        (a, (uva, wa)), (b, (uvb, wb)) = out.items()
        k_ = np.clip((ang[b] - ang[a]) * pano.f / max(seam_px, 1), -30, 30)
        sa = np.where(np.isfinite(ang[a]) & np.isfinite(ang[b]), 1 / (1 + np.exp(-k_ * 4)), 1.0)
        out = {a: (uva, wa * sa), b: (uvb, wb * (1 - np.where(np.isfinite(ang[a]) & np.isfinite(ang[b]), sa, 0.0)))}
    tot = sum(v[1] for v in out.values())
    res = {}
    for k, (uv, wt) in out.items():
        wt = np.where(tot > 0, wt / np.maximum(tot, 1e-6), 0)
        res[k] = (uv[:, 0].reshape(pano.h, pano.w).astype(np.float32), uv[:, 1].reshape(pano.h, pano.w).astype(np.float32),
                  wt.reshape(pano.h, pano.w)[..., None].astype(np.float32))
    return res


def fast(tables):
    """maps() tables in OpenCV's fixed-point form: remapping a 4K lens into the panorama 16x faster."""
    return {k: (*cv2.convertMaps(mx, my, cv2.CV_16SC2), np.ascontiguousarray(wt[..., 0])) for k, (mx, my, wt) in tables.items()}


def blend(frames, tables, gains=None):
    """Lens frames {name: BGR} -> one panorama frame. tables: fast(maps(...)). ~30 ms for two 4K lenses."""
    ims, ws = [], []
    for k, (m1, m2, wt) in tables.items():
        im = cv2.remap(frames[k], m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        g = (gains or {}).get(k, 1.0)
        ims.append(im if g == 1.0 else cv2.convertScaleAbs(im, alpha=g))
        ws.append(wt)
    if len(ims) == 2:
        return cv2.blendLinear(ims[0], ims[1], ws[0], ws[1])
    acc = sum(im.astype(np.float32) * w[..., None] for im, w in zip(ims, ws))
    return np.clip(acc, 0, 255).astype(np.uint8)


def gains_for(frames, tables):
    """Per-lens brightness gain so the overlap matches (the two lenses expose on their own)."""
    both = np.ones(next(iter(tables.values()))[2].shape[:2], bool)
    ims = {}
    for k, (mx, my, wt) in tables.items():
        both &= wt[..., 0] > 0.05
        ims[k] = cv2.remap(frames[k], mx, my, cv2.INTER_LINEAR).astype(np.float32)
    if both.sum() < 1000:
        return {k: 1.0 for k in tables}
    means = {k: max(im[both].mean(), 1.0) for k, im in ims.items()}
    avg = np.mean(list(means.values()))
    return {k: float(avg / m) for k, m in means.items()}


def _reader(path, start, dur, fps, size, hw=False):
    from imageio_ffmpeg import get_ffmpeg_exe
    w, h = size
    cmd = [get_ffmpeg_exe(), "-loglevel", "error", *(["-hwaccel", "cuda"] if hw else []),   # GPU decode: 4K HEVC 1.7x faster
           "-ss", f"{max(start, 0):.3f}", "-i", str(path), "-t", f"{dur:.3f}",
           "-r", str(fps), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 3 * 2)
    n = w * h * 3
    while len(b := p.stdout.read(n)) == n:
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    p.wait()


NVENC_MAX_W = 4096   # widest picture the GPU's H.264 encoder takes
_NVENC = []


def h264(quality=21, width=0):
    """ffmpeg encoder args: the GPU's H.264 encoder (NVENC: this ffmpeg needs NVIDIA driver 610+; at most NVENC_MAX_W
    wide), else x264 on the CPU."""
    if not _NVENC:
        from imageio_ffmpeg import get_ffmpeg_exe
        r = subprocess.run([get_ffmpeg_exe(), "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=256x256:rate=25", "-t", "0.2",
                            "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True)
        _NVENC.append(r.returncode == 0)
    return (["-c:v", "h264_nvenc", "-preset", "p4", "-cq", str(quality + 3)] if _NVENC[0] and width <= NVENC_MAX_W
            else ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(quality)])


def render(rig, left, right, out, start=0.0, dur=600.0, offset=0.0, fps=25, scale=1.0, crf=20, hw=False, log=print):
    """Both lenses -> the panorama video. offset: seconds the right video is behind the left (sync).
    hw: decode and encode on an NVIDIA GPU (scale the panorama to at most NVENC_MAX_W wide for that)."""
    from imageio_ffmpeg import get_ffmpeg_exe
    from tqdm import tqdm
    pano = pano_for(rig, scale)
    tables = maps(rig, pano)
    ftab = fast(tables)
    log(f"panorama {pano.w} x {pano.h} px, {fps} fps, {dur:.0f} s from {start:.1f} s (right lens {offset:+.3f} s)")
    sz = {k: tuple(v["size"]) for k, v in rig["lenses"].items()}
    rd = dict(left=_reader(left, start, dur, fps, sz["left"], hw), right=_reader(right, start + offset, dur, fps, sz["right"], hw))
    codec = (["-c:v", "h264_nvenc", "-preset", "p4", "-cq", str(crf + 3)] if hw and pano.w <= NVENC_MAX_W
             else ["-c:v", "libx264", "-preset", "fast", "-crf", str(crf)])
    enc = subprocess.Popen([get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                            "-s", f"{pano.w}x{pano.h}", "-r", str(fps), "-i", "-", *codec, "-pix_fmt", "yuv420p", str(out)],
                           stdin=subprocess.PIPE)
    gains = None
    for fl, fr in tqdm(zip(rd["left"], rd["right"]), total=int(dur * fps), unit="f", mininterval=10):
        frames = dict(left=fl, right=fr)
        gains = gains or gains_for(frames, tables)   # fixed for the clip: no flicker
        enc.stdin.write(blend(frames, ftab, gains).tobytes())
    enc.stdin.close()
    enc.wait()
    return pano


def stitcher(rig, videos, scale=None, offsets=None, log=print, crops=None):
    """GPU stitching for render_gpu and gegen.onepass: torchcodec decodes each lens straight into GPU memory (4K HEVC
    ~140 fps on an RTX 3060 Ti vs ~15 through an ffmpeg pipe), warping and blending run there too.
    Returns (pano, stitch): stitch(times in seconds on the first lens's clock) -> GPU frames (B, 3, H, W) RGB 0..255
    half. videos / offsets: {lens name: path, or the paths of one recording split in files / seconds behind the first
    lens}. scale: default fits NVENC's 4096 px. crops: {lens: (x0, x1)} when the lenses come side by side in one
    video (each lens is its columns x0..x1 of the frame)."""
    import os
    import torch
    import torch.nn.functional as F
    if os.name == "nt" and os.environ.get("GEGEN_FFMPEG_DLLS"):   # torchcodec needs FFmpeg's shared libraries on Windows
        os.add_dll_directory(os.environ["GEGEN_FFMPEG_DLLS"])
    from torchcodec.decoders import VideoDecoder
    if scale is None:
        scale = min(1.0, (NVENC_MAX_W - 16) / pano_for(rig).w)
    pano = pano_for(rig, scale)
    tables, offsets = maps(rig, pano), offsets or {}
    log(f"panorama {pano.w} x {pano.h} px (scale {scale:.3f}) on the GPU")
    grids, wts, decs = {}, {}, {}
    for k, (mx, my, wt) in tables.items():
        w, h = rig["lenses"][k]["size"]
        g = np.dstack([mx / (w - 1) * 2 - 1, my / (h - 1) * 2 - 1]).astype(np.float32)   # off-lens pixels: -1 - 2/(w-1), outside: zero
        grids[k] = torch.from_numpy(g)[None].cuda().half()
        wts[k] = torch.from_numpy(wt[..., 0])[None, None].cuda()
        paths = videos[k] if isinstance(videos[k], (list, tuple)) else [videos[k]]   # a lens may be several files in a row
        decs[k] = [VideoDecoder(str(p), device="cuda", seek_mode="approximate") for p in paths]
    gains = {}

    def frames_at(parts, idx):
        """Frames idx (counted over the files one after another) of one lens."""
        ends = np.cumsum([d.metadata.num_frames for d in parts])
        idx = np.clip(idx, 0, ends[-1] - 1)
        which = np.searchsorted(ends, idx, side="right")
        out = [None] * len(idx)
        for f in np.unique(which):
            sel = np.flatnonzero(which == f)
            local = idx[sel] - (ends[f - 1] if f else 0)
            got = parts[f].get_frames_at(local.tolist()).data
            for j, x in zip(sel, got):
                out[j] = x
        return torch.stack(out)

    def stitch(t):
        t = np.asarray(t, float)
        acc, ims = 0, {}
        for k, parts in decs.items():
            fps = parts[0].metadata.average_fps
            idx = np.round((t + offsets.get(k, 0.0)) * fps).astype(int)
            x = frames_at(parts, idx)   # B, 3 (RGB), h, w
            if crops and k in crops:
                x = x[..., crops[k][0]:crops[k][1]]
            x = x.half()
            ims[k] = F.grid_sample(x, grids[k].expand(len(t), -1, -1, -1), mode="bilinear", align_corners=True)
        if not gains:   # once per clip, as gains_for: the two lenses expose on their own
            both = torch.ones_like(next(iter(wts.values())), dtype=torch.bool)
            for w_ in wts.values():
                both &= w_ > 0.05
            mean = {k: max(float(im[0:1].float().mean(1, keepdim=True)[both].mean()), 1.0) if both.sum() > 1000 else 1.0 for k, im in ims.items()}
            gains.update({k: float(np.mean(list(mean.values())) / v) for k, v in mean.items()})
            log(f"lens gains {gains}")
        for k, im in ims.items():
            acc = acc + im * (wts[k] * gains[k]).half()
        return acc
    return pano, stitch


def encoder(pano, out, fps):
    """The panorama video's encoder, fed raw yuv420p frames from a thread: put(GPU frames), close()."""
    import queue
    import threading
    from imageio_ffmpeg import get_ffmpeg_exe
    # frames arrive as YUV 4:2:0 made on the GPU: ffmpeg's own single-threaded colour conversion capped this at 34 fps
    enc = subprocess.Popen([get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                            "-s", f"{pano.w}x{pano.h}", "-r", str(fps), "-i", "-", *h264(width=pano.w), str(out)], stdin=subprocess.PIPE)
    q = queue.Queue(4)   # the pipe write runs beside the GPU work (it was a third of the time)

    def write():
        while (b := q.get()) is not None:
            enc.stdin.write(b.tobytes())
    writer = threading.Thread(target=write, daemon=True)
    writer.start()

    class Enc:
        def put(self, frames):
            q.put(yuv420(frames).cpu().numpy())

        def close(self):
            q.put(None)
            writer.join()
            enc.stdin.close()
            enc.wait()
    return Enc()


def render_gpu(rig, videos, out, start=0.0, dur=600.0, offsets=None, fps=25, scale=None, cq=23, batch=8, log=print):
    """render() with everything on an NVIDIA GPU (stitcher), encoded by the CPU beside it (encoder)."""
    from tqdm import tqdm
    pano, stitch = stitcher(rig, videos, scale, offsets, log)
    log(f"{fps} fps, {dur:.0f} s from {start:.1f} s")
    n_out = int(dur * fps)
    enc = encoder(pano, out, fps)
    for i0 in tqdm(range(0, n_out, batch), unit="batch", mininterval=10):
        enc.put(stitch(start + np.arange(i0, min(i0 + batch, n_out)) / fps))
    enc.close()
    return pano


def yuv420(rgb):
    """GPU RGB frames (B, 3, H, W, 0..255 float) -> raw yuv420p bytes per frame (B, H*W*3/2) uint8, BT.601 limited range
    (what decoders assume for untagged video)."""
    import torch
    import torch.nn.functional as F
    r, g, b = rgb.float().clamp(0, 255).unbind(1)
    y = 16 + (65.481 * r + 128.553 * g + 24.966 * b) / 255
    u = 128 + (-37.797 * r - 74.203 * g + 112.0 * b) / 255
    v = 128 + (112.0 * r - 93.786 * g - 18.214 * b) / 255
    uv = F.avg_pool2d(torch.stack([u, v], 1), 2)   # U plane, then V plane
    B = rgb.shape[0]
    return torch.cat([y.reshape(B, -1), uv.reshape(B, -1)], 1).round().clamp(0, 255).byte()


def camera_files(rig, run_dir, duration=None, scale=1.0):
    """A run's pitch map for the panorama: the same for every frame."""
    import pandas as pd
    run_dir = Path(run_dir)
    pano = pano_for(rig, scale)
    t = np.arange(0, (duration or 7200) + 1, 1.0)
    pd.DataFrame(dict(t=t, cost=0.0, rig=1.0)).to_parquet(run_dir / "camera.parquet")
    np.save(run_dir / "camera_C.npy", pano.params)
    marks = dict(M)
    (run_dir / "pitch.json").write_text(json.dumps(dict(L=rig["L"], W=rig["W"], marks=marks)))
    return pano


# ---------------------------------------------------------------- looking at it

def still(video, t, size=None):
    """One frame at t seconds (BGR)."""
    from imageio_ffmpeg import get_ffmpeg_exe
    cap = cv2.VideoCapture(str(video))
    w, h = size or (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    b = subprocess.run([get_ffmpeg_exe(), "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
                        "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(b, np.uint8).reshape(h, w, 3).copy()


def draw_lines(im, to_px, L, W, color=(0, 0, 255), width=2):
    """Pitch lines through to_px(points (N, 3) metres) -> (pixels, ok), drawn on im."""
    for pl in lines(L, W).values():
        uv, ok = to_px(np.c_[pl, np.zeros(len(pl))])
        for a, b, oa, ob in zip(uv[:-1], uv[1:], ok[:-1], ok[1:]):
            if oa and ob and np.hypot(*(b - a)) < im.shape[1] / 8:
                cv2.line(im, tuple(np.int32(a)), tuple(np.int32(b)), color, width, cv2.LINE_AA)
    return im


def check(rig, left, right, t, out_dir, offset=0.0, scale=0.5):
    """The fitted pitch drawn on both lenses and on the panorama at time t (left clock): left.jpg, right.jpg, pano.jpg."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ls = lenses_of(rig)
    frames = dict(left=still(left, t), right=still(right, t + offset))
    for k, im in frames.items():
        cv2.imwrite(str(out_dir / f"{k}.jpg"), draw_lines(im.copy(), ls[k].project, rig["L"], rig["W"], width=3))
    pano = pano_for(rig, scale)
    tab = maps(rig, pano)
    im = blend(frames, fast(tab), gains_for(frames, tab))
    im = draw_lines(im, lambda X: pano.project(None, X[:, :2]), rig["L"], rig["W"])
    cv2.imwrite(str(out_dir / "pano.jpg"), im)
    return out_dir


# ---------------------------------------------------------------- syncing the two lenses

def audio(path, start=0.0, dur=300.0, rate=4000):
    from imageio_ffmpeg import get_ffmpeg_exe
    b = subprocess.run([get_ffmpeg_exe(), "-loglevel", "error", "-ss", str(start), "-i", str(path), "-t", str(dur), "-vn",
                        "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(b, np.int16).astype(np.float32)


def sync(left, right, start=60.0, dur=300.0, rate=4000, max_s=120.0):
    """Seconds the right recording is behind the left one (right time = left time + offset), from the sound:
    cross-correlation of the loudness envelopes (whistles, shouts, kicks), then refined on the raw audio."""
    a, b = audio(left, start, dur, rate), audio(right, start, dur, rate)

    def env(x, hop=40):   # 100 Hz loudness envelope, high-passed
        e = np.sqrt(np.convolve(x * x, np.ones(hop) / hop, "same"))[::hop]
        e = np.log1p(e)
        return e - np.convolve(e, np.ones(51) / 51, "same")

    def xcorr(x, y, maxlag):
        n = 1 << int(np.ceil(np.log2(len(x) + len(y))))
        c = np.fft.irfft(np.fft.rfft(y, n) * np.conj(np.fft.rfft(x, n)), n)
        c = np.r_[c[-maxlag:], c[:maxlag + 1]]   # lags -maxlag..maxlag: y[t + lag] ~ x[t]
        return np.arange(-maxlag, maxlag + 1), c

    ea, eb = env(a), env(b)
    lags, c = xcorr(ea, eb, int(max_s * 100))
    coarse = lags[c.argmax()] / 100.0
    peak = c.max() / (np.sort(c)[-200:-100].mean() + 1e-9)
    lags2, c2 = xcorr(a, b, int(max_s * rate))   # raw audio, near the coarse lag
    keep = np.abs(lags2 / rate - coarse) < 0.05
    fine = lags2[keep][c2[keep].argmax()] / rate
    return fine, float(peak)   # right[t + lag] ~ left[t]: the moment at left time t is at right time t + lag


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sync"); s.add_argument("left"); s.add_argument("right"); s.add_argument("--start", type=float, default=60.0)
    s = sub.add_parser("fit"); s.add_argument("points", type=Path); s.add_argument("out", type=Path)
    s = sub.add_parser("render"); s.add_argument("rig", type=Path); s.add_argument("left"); s.add_argument("right"); s.add_argument("out")
    s.add_argument("--start", type=float, default=0.0); s.add_argument("--dur", type=float, default=600.0)
    s.add_argument("--offset", type=float, default=0.0); s.add_argument("--fps", type=float, default=25); s.add_argument("--scale", type=float, default=1.0)
    s.add_argument("--hw", action="store_true", help="NVIDIA GPU decode + encode")
    s.add_argument("--gpu", action="store_true", help="all on an NVIDIA GPU (needs torchcodec + FFmpeg shared libraries)")
    s = sub.add_parser("still"); s.add_argument("video"); s.add_argument("t", type=float); s.add_argument("out")
    s = sub.add_parser("check"); s.add_argument("rig", type=Path); s.add_argument("left"); s.add_argument("right"); s.add_argument("t", type=float)
    s.add_argument("out"); s.add_argument("--offset", type=float, default=0.0)
    s = sub.add_parser("camera"); s.add_argument("rig", type=Path); s.add_argument("run", type=Path); s.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    if a.cmd == "sync":
        off, peak = sync(a.left, a.right, a.start)
        print(json.dumps(dict(offset=off, peak=peak)))
    elif a.cmd == "fit":
        rig, per = fit(json.loads(a.points.read_text()))
        a.out.write_text(json.dumps(dict(rig, points=per), indent=1))
    elif a.cmd == "render":
        rig = json.loads(a.rig.read_text())
        if a.gpu:
            render_gpu(rig, dict(left=a.left, right=a.right), a.out, a.start, a.dur, dict(right=a.offset), a.fps,
                       None if a.scale == 1.0 else a.scale)
        else:
            render(rig, a.left, a.right, a.out, a.start, a.dur, a.offset, a.fps, a.scale, hw=a.hw)
    elif a.cmd == "still":
        cv2.imwrite(a.out, still(a.video, a.t))
    elif a.cmd == "check":
        check(json.loads(a.rig.read_text()), a.left, a.right, a.t, a.out, a.offset)
    elif a.cmd == "camera":
        camera_files(json.loads(a.rig.read_text()), a.run, scale=a.scale)


if __name__ == "__main__":
    main()
