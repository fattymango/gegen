"""Two-lens rig (gegen.rig) on a made-up mast: fit, panorama map, remap tables, audio sync, tiled detection merge."""
import os
import tempfile
import wave

import numpy as np
import pandas as pd

from gegen import rig as R

rng = np.random.default_rng(0)
L, W, C = 96.0, 62.0, np.array([47.0, 67.0, -7.5])
size = (3840, 2160)
true = dict(C=C.tolist(), L=L, W=W, lenses={})
for name, tx in (("left", L / 4), ("right", 3 * L / 4)):
    rv = R._look(C, (tx, W / 2 + 4, 0.0)) + rng.normal(0, 0.03, 3)
    true["lenses"][name] = dict(size=size, rvec=rv.tolist(), K=[[1150, 0, 1925], [0, 1150, 1075], [0, 0, 1]], D=[0.03, -0.01, 0, 0])
lenses = R.lenses_of(true)
for lens in lenses.values():   # a real rotation (not a mirror), and seen from the near side the left goal is on the left
    assert abs(np.linalg.det(lens.R) - 1) < 1e-9
    uv, ok = lens.project(np.array([[L / 2 - 10, W / 2, 0], [L / 2 + 10, W / 2, 0]]))
    assert uv[0, 0] < uv[1, 0]

# what a person would mark: landmarks they can see, and a few points along lines
LM, LN = R.landmarks(L, W), R.lines(L, W)
spec = dict(size={k: list(size) for k in lenses}, pitch="auto", points={k: [] for k in lenses})
for k, lens in lenses.items():
    for key, xy in LM.items():
        uv, ok = lens.project(np.r_[xy, 0.0][None])
        if ok[0]:
            spec["points"][k].append([key, *(uv[0] + rng.normal(0, 0.7, 2))])
    for key in ("touch_far", "touch_near", "halfway", "circle", "goal_left", "goal_right", "box_left_front", "box_right_front"):
        pts = LN[key][rng.choice(len(LN[key]), 4, replace=False)]
        uv, ok = lens.project(np.c_[pts, np.zeros(len(pts))])
        spec["points"][k] += [[key, *(p + rng.normal(0, 0.7, 2))] for p in uv[ok]]
assert min(len(v) for v in spec["points"].values()) >= 12, {k: len(v) for k, v in spec["points"].items()}

rig, per = R.fit(spec, log=lambda *_: None)
assert abs(rig["L"] - L) < 0.6 and abs(rig["W"] - W) < 0.6, (rig["L"], rig["W"])
assert np.abs(np.array(rig["C"]) - C).max() < 0.6, rig["C"]
assert np.median([p["err"] for p in per]) < 2.0

# the panorama: pitch -> pixel -> pitch is exact, the whole pitch is inside it, and players' heads too
pano = R.pano_for(rig)
xy = np.c_[rng.uniform(0, rig["L"], 500), rng.uniform(0, rig["W"], 500)]
uv, ok = pano.project(None, xy)
assert ok.all() and np.abs(pano.to_pitch(uv[:, 0], uv[:, 1]) - xy).max() < 1e-6
head, _ = pano.project(None, xy, z=-1.9)
assert (uv[:, 0] >= 0).all() and (uv[:, 0] < pano.w).all() and (uv[:, 1] < pano.h).all() and (head[:, 1] >= 0).all()
assert (head[:, 1] < uv[:, 1]).all()   # heads above feet
assert 2000 < pano.w < 8000 and 600 < pano.h < 3000, (pano.w, pano.h)

# remap tables agree with the lens model: a pitch point's panorama pixel samples the lens pixel that shows it
small = R.pano_for(rig, scale=0.25)
tab = R.maps(rig, small)
xy = np.c_[rng.uniform(5, L - 5, 200), rng.uniform(3, W - 3, 200)]
uv, _ = small.project(None, xy)
for k, (mx, my, wt) in tab.items():
    want, ok = R.lenses_of(rig)[k].project(np.c_[xy, np.zeros(len(xy))])
    i, j = np.clip(uv[:, 1].astype(int), 0, small.h - 1), np.clip(uv[:, 0].astype(int), 0, small.w - 1)
    got = np.c_[mx[i, j], my[i, j]]
    sel = ok & (wt[i, j, 0] > 0)
    # one panorama pixel at scale 0.25 spans ~4 lens pixels: compare to that
    assert sel.sum() > 50 and np.median(np.linalg.norm(got[sel] - want[sel], axis=1)) < 4, k
tot = sum(t[2] for t in tab.values())[..., 0]
assert np.allclose(tot[tot > 0], 1, atol=1e-5)
frames = {k: np.full(size[::-1] + (3,), 100 if k == "left" else 140, np.uint8) for k in tab}
g = R.gains_for(frames, tab)
out = R.blend(frames, R.fast(tab), g)
assert abs(int(out[tot > 0.99].mean()) - 100 * g['left']) < 2   # overlap blended, gains applied
assert abs(g["left"] * 100 - g["right"] * 140) < 1 and out.shape == (small.h, small.w, 3)

# the rest of Gegen sees the panorama through camera.parquet / camera_C.npy
from gegen import pitch as P
with tempfile.TemporaryDirectory(dir=os.environ.get("GEGEN_TMP")) as d:
    R.camera_files(rig, d, duration=600)
    cam_df, Cv = pd.read_parquet(f"{d}/camera.parquet"), np.load(f"{d}/camera_C.npy")
    uv, _ = pano.project(None, xy)
    got = P.to_metres(np.full(len(xy), 12.3), uv[:, 0], uv[:, 1], cam_df, Cv)
    assert np.abs(got - xy).max() < 1e-6
    from gegen.offcam import _inside, _view
    cam, prm, bad = P.cam_at([1.0, 2.0], cam_df, Cv)
    assert not bad.any() and _inside(_view(cam, prm[0]), xy[None], cam.w, cam.h, 0.0).all()

# audio sync: clicks recorded by both lenses, the right one starting 1.234 s later in the match
rate, n = 16000, 16000 * 200
clicks = np.zeros(n + rate * 5, np.float32)
clicks[rng.choice(len(clicks), 400)] = 1.0
snd = np.convolve(clicks, np.hanning(200), "same") * 8000 + rng.normal(0, 200, len(clicks))
with tempfile.TemporaryDirectory(dir=os.environ.get("GEGEN_TMP")) as d:
    lag = int(1.234 * rate)
    for name, x in (("l.wav", snd[lag:lag + n]), ("r.wav", snd[:n])):   # right started earlier: the same moment is later in it
        with wave.open(f"{d}/{name}", "wb") as f:
            f.setnchannels(1); f.setsampwidth(2); f.setframerate(rate)
            f.writeframes(np.clip(x, -32000, 32000).astype(np.int16).tobytes())
    off, peak = R.sync(f"{d}/l.wav", f"{d}/r.wav", start=10, dur=120, max_s=10)
    assert abs(off - 1.234) < 0.002 and peak > 3, (off, peak)

# tiled detection: a player cut by a seam is taken whole from the next tile, once
import supervision as sv
from gegen.track import merge_regions, spans
sp = spans(4000, 2)
assert sp[0][0] == 0 and sp[-1][1] == 4000 and sp[0][1] > sp[1][0]
(a0, a1), (b0, b1) = sp
whole = [b0 + 40, 500, b0 + 70, 580]   # in both tiles' overlap
d0 = sv.Detections(xyxy=np.array([[whole[0], 500, whole[2], 580], [a1 - a0 - 20, 300, a1 - a0, 380]], float),
                   confidence=np.array([0.9, 0.8]), class_id=np.array([1, 1]))
d1 = sv.Detections(xyxy=np.array([[whole[0] - b0, 500, whole[2] - b0, 580], [a1 - b0 - 20, 300, a1 - b0 + 25, 380]], float),
                   confidence=np.array([0.85, 0.8]), class_id=np.array([1, 1]))
d0.metadata, d1.metadata = dict(source_image=np.zeros(3)), dict(source_image=np.ones(3))   # as rfdetr returns them
m = merge_regions([((a0, 0, a1, 1000), d0), ((b0, 0, b1, 1000), d1)], 4000, 1000)
assert len(m) == 2, m.xyxy
assert any(abs(r[2] - (a1 + 25)) < 1e-6 for r in m.xyxy)   # the seam player is the whole box from tile 1
# any rectangles: a box cut by a band's bottom edge (inside the picture) is dropped; at the picture's edge it is kept
top = sv.Detections(xyxy=np.array([[10., 60, 30, 100], [50., 20, 70, 60]]), confidence=np.array([.9, .9]), class_id=np.array([1, 1]))
low = sv.Detections(xyxy=np.array([[10., 20, 30, 60], [80., 60, 100, 80]]), confidence=np.array([.9, .9]), class_id=np.array([1, 1]))
m = merge_regions([((0, 0, 200, 100), top), ((0, 40, 200, 120), low)], 200, 120)
assert sorted(map(tuple, m.xyxy.tolist())) == [(10, 60, 30, 100), (50, 20, 70, 60), (80, 100, 100, 120)], m.xyxy
print("ok")
