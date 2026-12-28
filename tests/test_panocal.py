"""Clicks made from a known panorama camera (with a few px of hand error) give back its pitch map."""
import numpy as np

from gegen import panocal
from gegen.rig import Pano, landmarks

true = Pano([49.54, 77.10, -5.54, 1392.7, -3.0277, -0.0172, 4080, 912, -1.5048])
L, W = 104.7, 68.8
rng = np.random.default_rng(0)
names = ["corner_far_left", "corner_far_right", "corner_near_left", "corner_near_right", "half_far", "half_near",
         "box_left_far_front", "box_left_near_front", "box_right_far_front", "box_right_near_front"]
LM = landmarks(L, W)
pts = []
for n in names:
    uv, ok = true.project(None, LM[n][None])
    pts.append([n, *(uv[0] + rng.normal(0, 2, 2))])
for pitch in ("auto", f"{L}x{W}"):
    fitted, errs = panocal.fit(dict(size=[4080, 912], pitch=pitch, points=pts))
    got = Pano(fitted["pano"])
    grid = np.array([[x, y] for x in np.linspace(0, L, 8) for y in np.linspace(0, W, 6)])
    uv_t, _ = true.project(None, grid)
    back = got.to_pitch(*uv_t.T) * (L / fitted["L"])   # auto size: compare in the fitted pitch's own proportions
    err_m = np.hypot(*(back - grid).T)
    assert abs(fitted["L"] - L) < 3 and abs(fitted["W"] - W) < 2, fitted
    assert err_m.max() < 1.0, err_m.max()
    assert len(panocal.overlay(fitted)) > 8
print("ok")
