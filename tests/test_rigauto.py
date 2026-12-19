"""gegen.rigauto on a made-up ground: lens backgrounds with the pitch lines of a known rig painted on green; a rig
started off by a few metres and degrees is moved back onto the paint, and an implausible one is penalised."""
import json

import cv2
import numpy as np

from gegen import rig as R
from gegen import rigauto as A

L, W, C = 100.0, 64.0, np.array([50.0, 70.0, -7.0])
truth = dict(C=C.tolist(), L=L, W=W, lenses={k: dict(size=[1920, 1080], rvec=R._look(C, (tx, W / 2, 0)).tolist(),
                                                      K=[[620, 0, 960], [0, 620, 540], [0, 0, 1]], D=[0.03, -0.01, 0, 0])
                                             for k, tx in (("left", L / 4), ("right", 3 * L / 4))})


def backgrounds(rig):
    out = {}
    for k, lens in R.lenses_of(rig).items():
        img = np.zeros((1080 // A.HALF, 1920 // A.HALF, 3), np.uint8)
        img[:] = (40, 120, 50)   # grass
        for line in R.lines(L, W).values():
            uv, ok = lens.project(np.c_[line, np.zeros(len(line))])
            for a, b, oa, ob in zip(uv[:-1], uv[1:], ok[:-1], ok[1:]):
                if oa and ob:
                    cv2.line(img, tuple((a / A.HALF).astype(int)), tuple((b / A.HALF).astype(int)), (235, 235, 235), 2)
        out[k] = img
    return out


bgs = backgrounds(truth)
assert A.cost(truth, A.distances(bgs))[1] > 0.9   # the true rig's lines lie on its own paint
off = A._unpack(A._pack(truth) + 2.5 * np.r_[1.0, -1.0, 0.4, 2.0, -1.5, 0.015, -0.01, 0.01, -0.012, 0.01, 0.015], truth)
start = A.cost(off, A.distances(bgs))[1]
assert start < 0.55, start
fit, share = A.refine(off, bgs, log=lambda *a: None)
assert share > 0.8, share
uv_t = R.lenses_of(truth)["left"].project(np.array([[30.0, 30.0, 0.0]]))[0]
uv_f = R.lenses_of(fit)["left"].project(np.array([[30.0 * fit["L"] / L, 30.0 * fit["W"] / W, 0.0]]))[0]
assert np.hypot(*(uv_t - uv_f)[0]) < 8, (uv_t, uv_f)
# a mast on the ground is no rig
flat = json.loads(json.dumps(truth))
flat["C"][2] = -0.2
assert A._bounds(flat) > 100 and A._bounds(truth) == 0
print("ok")
