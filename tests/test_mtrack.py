"""Tracking in pitch metres (gegen.mtrack): two players crossing in depth with jittery feet stay two tracks, unswapped."""
import numpy as np
import pandas as pd

from gegen import mtrack as M

rng = np.random.default_rng(1)
# a made-up camera looking along +y: 1 px of height is 0.05 m near, 1.2 m far (y = 0 far side)
mpp = lambda v: 0.05 + 1.15 * np.clip(1 - v / 600, 0, 1)
def to_metres(t, u, v):
    u, v = np.asarray(u, float), np.asarray(v, float)
    y = np.cumsum(np.r_[0, mpp(np.arange(600))])[np.clip(v.astype(int), 0, 600)] + (v % 1) * mpp(v)
    return np.c_[u / 20.0, 70 - y]
def to_px(x, y):   # inverse, numerically
    v = np.interp(70 - y, np.cumsum(np.r_[0, mpp(np.arange(600))]), np.arange(601))
    return x * 20.0, v
rows, truth = [], []
for k in range(150):   # 12 s at 12.5 analysed fps
    t = k * 0.08
    for pid, (x, y, col) in enumerate([(30 + 4 * t, 8 + 0.3 * t, (60, 0, 0)), (30 + 4 * t, 14 - 0.3 * t, (180, 0, 0))]):
        u, v = to_px(x, y)
        v += rng.normal(0, 2.5)   # feet jitter a few px
        if rng.random() < 0.1:
            continue               # missed now and then
        rows.append(dict(frame=2 * k, t=t, x0=u - 6, x1=u + 6, y0=v - 35, y1=v, conf=0.8, L=col[0], A=col[1], B=col[2]))
        truth.append(pid)
d = pd.DataFrame(rows)
out = M.track_metres(d, to_metres, 25, 2)
got = out.id.values
assert len(out) == len(d)
assert out.groupby("id").size().size == 2, out.id.value_counts()
mix = pd.crosstab(np.array(truth), got)
assert (mix.max(1) == mix.sum(1)).all(), mix   # each true player is one track only
print("ok")
