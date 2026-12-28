"""The pitch map of an uploaded panorama (or other camera that never moves) from a few clicked pitch spots.

The panorama is taken to be spherical about a vertical axis through the camera (gegen.rig.Pano: u = azimuth,
v = angle below the horizon, f px per radian), which is what two-lens stitches and most panorama exports are.
One fit serves the whole match, so the rest of the pipeline runs as for a two-lens match (camera.parquet "rig").

python -m gegen.panocal fit POINTS.json RUN_DIR      POINTS: {"size": [w, h], "pitch": "auto" | "100x64",
                                                              "points": [[name, u, v], ...]}  (names: gegen.rig)
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .rig import FIXED_SIZE, M, OFF, Pano, _seg_dist, landmarks, lines


def _pano(x, size, pitch):
    C, f, phi0, el0 = x[:3], x[3], x[4], x[5]
    L, W = (x[6], x[7]) if pitch is None else pitch
    w, h = size
    return Pano(np.r_[C, f, phi0, el0, w, h, phi0 + w / f / 2]), L, W


def _residuals(x, obs, size, pitch):
    pano, L, W = _pano(x, size, pitch)
    LM, LN = landmarks(L, W), lines(L, W)
    out = []
    for key, u, v in obs:
        if key in LM:
            uv, ok = pano.project(None, LM[key][None])
            out += list(uv[0] - (u, v)) if ok[0] else [OFF, OFF]
        else:
            uv, ok = pano.project(None, LN[key])
            out += [_seg_dist(np.array([[u, v]]), uv[ok])[0] if ok.sum() >= 2 else OFF, 0.0]
    return np.array(out)


def fit(spec, log=print):
    """Spec -> (dict(C, L, W, pano params), per-point errors in px)."""
    from scipy.optimize import least_squares
    size = tuple(int(s) for s in spec["size"])
    obs = [(p[0], float(p[1]), float(p[2])) for p in spec["points"]]
    known = set(landmarks(100, 64)) | set(lines(100, 64))
    bad = [p[0] for p in obs if p[0] not in known]
    if bad:
        raise ValueError(f"unknown point names: {bad}")
    if sum(p[0] in landmarks(100, 64) for p in obs) < 4:
        raise ValueError("mark at least 4 named spots (corners, halfway ends, box corners)")
    pitch = None if str(spec.get("pitch", "auto")).lower() == "auto" else tuple(float(v) for v in str(spec["pitch"]).lower().split("x"))
    if pitch is None and sum(p[0].startswith(FIXED_SIZE) for p in obs) < 2:
        raise ValueError("pitch size unknown: mark at least two spots on the boxes, goal areas or centre circle, or give the size")
    L0, W0 = pitch or (100.0, 64.0)
    w, h = size
    lo = [-30, 0, -40, w / 8, -2 * np.pi, -0.6] + ([20, 12] if pitch is None else [])
    hi = [150, 200, -1.5, 4 * w, 2 * np.pi, 0.8] + ([125, 95] if pitch is None else [])
    best = None
    for h0 in (5.0, 10.0, 15.0):   # camera height, set-back and field of view: a few starts, keep the best fit
        for back in (3.0, 15.0):
            for fov in (np.pi * 0.6, np.pi * 0.9):
                C0 = np.array([L0 / 2, W0 + back, -h0])
                f0 = w / fov
                mid = np.arctan2(W0 / 2 - C0[1], L0 / 2 - C0[0])
                x0 = np.r_[C0, f0, mid - fov / 2, np.arctan2(h0 - 2, W0 + back) - 0.05, ([L0, W0] if pitch is None else [])]
                x0 = np.clip(x0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
                r = least_squares(_residuals, x0, args=(obs, size, pitch), x_scale="jac", bounds=(lo, hi), max_nfev=3000)
                r = least_squares(_residuals, r.x, args=(obs, size, pitch), loss="soft_l1", f_scale=8.0, x_scale="jac",
                                  bounds=(lo, hi), max_nfev=3000)
                if best is None or r.cost < best.cost:
                    best = r
    pano, L, W = _pano(best.x, size, pitch)
    res = _residuals(best.x, obs, size, pitch).reshape(-1, 2)
    errs = [float(np.hypot(*e)) for e in res]
    log(f"panorama fit: pitch {L:.1f} x {W:.1f} m, camera at x {pano.C[0]:.1f} y {pano.C[1]:.1f} m, {-pano.C[2]:.1f} m up; "
        f"point error median {np.median(errs):.1f} px, worst {max(errs):.1f} px ({obs[int(np.argmax(errs))][0]})")
    return dict(C=pano.C.tolist(), L=float(L), W=float(W), pano=pano.params.tolist()), errs


def overlay(fitted, step_px=4.0):
    """The fitted pitch lines as pixel polylines (for the app's live preview)."""
    pano = Pano(fitted["pano"])
    out = []
    for pl in lines(fitted["L"], fitted["W"]).values():
        uv, ok = pano.project(None, pl)
        uv = uv[ok]
        if len(uv) >= 2:
            keep = np.r_[True, np.hypot(*np.diff(uv, axis=0).T).cumsum() // step_px > 0]   # thin to ~step_px apart
            out.append(np.round(uv[keep], 1).tolist())
    return out


def write(fitted, run_dir, duration=None):
    """camera.parquet / camera_C.npy / pitch.json for a run: the same map for every frame (the two-lens route)."""
    import pandas as pd
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    t = np.arange(0, (duration or 7200) + 1, 1.0)
    pd.DataFrame(dict(t=t, cost=0.0, rig=1.0)).to_parquet(run_dir / "camera.parquet")
    np.save(run_dir / "camera_C.npy", np.asarray(fitted["pano"], float))
    (run_dir / "pitch.json").write_text(json.dumps(dict(L=fitted["L"], W=fitted["W"], marks=dict(M))))
    (run_dir / "pano_fit.json").write_text(json.dumps(fitted, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("points", type=Path)
    f.add_argument("run_dir", type=Path)
    a = ap.parse_args()
    fitted, _ = fit(json.loads(a.points.read_text()))
    write(fitted, a.run_dir)


if __name__ == "__main__":
    main()
