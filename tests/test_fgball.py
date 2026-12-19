"""Fixed-camera helpers (gegen.fgball) on a made-up rig: expected sizes, ball blobs (not heads), silhouettes the
detector missed (not shadows, not already-detected players), and the size rules for players and the ball."""
import numpy as np
import pandas as pd

from gegen import fgball as F
from gegen import rig as R

L, W, C = 96.0, 62.0, np.array([47.0, 67.0, -7.5])
rig = dict(C=C.tolist(), L=L, W=W, lenses={k: dict(size=[3840, 2160], rvec=R._look(C, (tx, W / 2, 0)).tolist(),
                                                     K=[[1150, 0, 1920], [0, 1150, 1080], [0, 0, 1]], D=[0.03, -0.01, 0, 0])
                                            for k, tx in (("left", L / 4), ("right", 3 * L / 4))})
pano = R.pano_for(rig, 0.5)
size, on, tall = F.expected(pano, L, W)
inside = F.expected(pano, L, W, margin=-0.3)[1]

def px(x, y, z=0.0):
    return pano.project(None, np.array([[x, y]]), z=z)[0][0]

# a player looks taller near the mast than far away, and the ball smaller than the player
far, near = px(48, 3), px(48, 58)
hf = F.at(tall, far[0], far[1]); hn = F.at(tall, near[0], near[1])
assert 0 < hf < hn and F.at(size, far[0], far[1]) < hf / 4, (hf, hn)
head = px(48, 30, z=-F.PLAYER_M)
assert abs(F.at(tall, *px(48, 30)) - (px(48, 30)[1] - head[1])) < 1.5

def scene(things):
    """Grey background; things drawn brighter: list of (x0, y0, x1, y1)."""
    bg = np.full((pano.h, pano.w), 90, np.uint8)
    g = bg.copy()
    for x0, y0, x1, y1 in things:
        g[int(y0):int(y1), int(x0):int(x1)] = 200
    return g, bg

def player_box(x, y):
    f, h = px(x, y), px(x, y, z=-F.PLAYER_M)
    tall_px = f[1] - h[1]
    return (f[0] - 0.18 * tall_px, h[1], f[0] + 0.18 * tall_px, f[1])

def ball_box(x, y):
    c = px(x, y, z=-0.11); s = F.at(size, c[0], c[1])
    return (c[0] - s / 2, c[1] - s / 2, c[0] + s / 2 + 1, c[1] + s / 2 + 1)

# ball blobs: a loose ball is one; a head on a body is not
b = ball_box(40, 20)
g, bg = scene([b])
got = F.blobs(g, bg, size, on)
assert len(got) == 1 and abs(got[0][0] - (b[0] + b[2]) / 2) < 2, got
p = player_box(60, 25)
g, bg = scene([p])
assert all(abs(u - (p[0] + p[2]) / 2) > 3 for u, v, w, h in F.blobs(g, bg, size, on))

# silhouettes: a player nobody detected is found; a flat wide shadow is not; a detected player is not added twice;
# feet off the pitch (a coach by the bench) are not a player
miss, det = player_box(30, 40), player_box(70, 40)
f0 = px(50, 50); shadow = (f0[0] - 60, f0[1] - 4, f0[0] + 60, f0[1])
coach = player_box(20, W + 3)
g, bg = scene([miss, det, shadow, coach])
found = F.people(g, bg, tall, on, np.array([det]), inside)
assert len(found) == 1 and abs(found[0][0] - miss[0]) < 3 and abs(found[0][3] - miss[3]) < 3, found
long_shadow = (det[0], det[1], det[2], det[3] + 0.4 * (det[3] - det[1]))   # same player plus his shadow below
g, bg = scene([long_shadow])
assert F.people(g, bg, tall, on, np.array([det]), inside) == []

# size rule for players: right height kept; half or double height dropped; far needs less confidence than near
rows = []
for (x, y), conf, k in [((48, 3), 0.25, 1.0), ((48, 58), 0.25, 1.0), ((48, 58), 0.5, 1.0), ((48, 30), 0.9, 2.2), ((48, 30), 0.9, 0.3)]:
    x0, y0, x1, y1 = player_box(x, y)
    h = (y1 - y0) * k
    rows.append(dict(x0=x0, y0=y1 - h, x1=x1, y1=y1, conf=conf))
ok = F.size_ok(pd.DataFrame(rows), tall).tolist()
assert ok == [True, False, True, False, False], ok

# size rule for the ball: wrong size dropped, right-sized far ball boosted, near one unchanged
bf, bn = ball_box(48, 3), ball_box(48, 58)
c = pd.DataFrame([dict(zip(("x0", "y0", "x1", "y1"), bf), conf=0.2), dict(zip(("x0", "y0", "x1", "y1"), bn), conf=0.2),
                  dict(x0=bn[0], y0=bn[1], x1=bn[0] + 8 * (bn[2] - bn[0]), y1=bn[1] + 8 * (bn[3] - bn[1]), conf=0.6)])
out = F.ball_sized(c, size)
assert len(out) == 2 and out.conf.iloc[0] > 0.2 and abs(out.conf.iloc[1] - 0.2) < 1e-9, out
print("ok")
