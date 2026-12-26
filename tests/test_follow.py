"""The Follow view's camera: no jumping when the ball comes and goes, strays ignored, smooth."""
import numpy as np
import pandas as pd

from gegen import follow as F

rows = []
for k in range(400):   # 20 s at 20 fps: players around u=1000; the true ball at u=1500, seen every other second
    t = k / 20
    for j in range(10):
        rows.append(dict(t=t, kind="player", x0=995 + 10 * j, x1=1005 + 10 * j, y0=300, y1=340, px=40 + j, py=30))
    if int(t) % 2 == 0:
        rows.append(dict(t=t, kind="ball", x0=1495, x1=1505, y0=330, y1=340, px=49.5, py=30.5))
    if 10 <= t < 10.5:   # a stray "ball" far from everyone
        rows.append(dict(t=t + 0.01, kind="ball", x0=3995, x1=4005, y0=330, y1=340, px=100, py=60))
df = pd.DataFrame(rows)
P = np.array(F.track(df, 5000, 1600))
u = P[:, 1] * 5000
assert np.abs(u[4:-4] - 1500).max() < 60, np.abs(u - 1500).max()   # stays on the ball through 1 s gaps, ignores the stray
assert np.abs(np.diff(u)).max() < 60                                 # no jumps
# ball lost for good: holds, then drifts to the players without jumping
df2 = df[~((df.kind == "ball") & (df.t > 5))]
u2 = np.array(F.track(df2, 5000, 1600))[:, 1] * 5000
assert abs(u2[int(7 / 0.5)] - 1500) < 120 and abs(u2[-1] - 1045) < 60 and np.abs(np.diff(u2)).max() < 60
print("ok")
