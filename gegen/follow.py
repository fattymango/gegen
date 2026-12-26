"""Where a virtual camera operator would point, for the Follow view of a camera that never moves.

The ball is seen about half the time, and the players' middle is ~20 m from it on average: switching between the two
made the view jump back and forth. Instead: follow a ball near a player; when it's lost, stay where it was for a few
seconds' look ahead or back (favouring where it turns up next: a ball out of play or hidden comes back near there), and
only drift towards the players when it's gone longer; and move smoothly.
"""
import numpy as np
import pandas as pd

STEP_S = 0.5
BALL_NEAR_M = 15.0   # a "ball" further than this from every player is a stray (spare ball, white boot): not followed
LOOK_S = 5.0         # a lost ball: aim where it is found next, if within this many seconds (the view is made after the
                     # match, so it can look ahead), else where it was last seen this recently...
DRIFT_S = 4.0        # ...else drift from there to the players' middle with this time constant
SMOOTH_S = 1.0       # time constant of the camera's own movement (both ways in time: no lag)
MAX_PAN = 0.1        # share of the picture's width (and height) the view moves per second at most: it pans, never cuts


def _smooth(x, step, tau):
    """Zero-phase exponential smoothing (forward, then backward) of a 1-D series."""
    a = 1 - np.exp(-step / tau)
    y = x.copy()
    for i in range(1, len(y)):
        y[i] = y[i - 1] + a * (y[i] - y[i - 1])
    for i in range(len(y) - 2, -1, -1):
        y[i] = y[i + 1] + a * (y[i] - y[i + 1])
    return y


def _limit(x, step, vmax):
    """Cap the change per step at vmax * step (forward, then backward, so neither end lags)."""
    y = x.copy()
    d = vmax * step
    for i in range(1, len(y)):
        y[i] = y[i - 1] + np.clip(y[i] - y[i - 1], -d, d)
    for i in range(len(y) - 2, -1, -1):
        y[i] = y[i + 1] + np.clip(y[i] - y[i + 1], -d, d)
    return y


def track(df, w, h, step=STEP_S):
    """tracks.parquet rows (t, kind, x0..y1 in px, px, py in metres) -> [[t, x, y], ...] as shares of width / height."""
    df = df.assign(u=(df.x0 + df.x1) / 2, v=(df.y0 + df.y1) / 2)
    pl = df[df.kind == "player"]
    ball = df[df.kind == "ball"].drop_duplicates("t")
    if len(ball) and "px" in df:   # only a ball some player is near
        near = pl[["t", "px", "py"]].merge(ball[["t", "px", "py"]], on="t", suffixes=("", "_b"))
        dmin = np.hypot(near.px - near.px_b, near.py - near.py_b).groupby(near.t).min()
        ball = ball[ball.t.map(dmin).le(BALL_NEAR_M)]
    end = df.t.max() if len(df) else 0.0
    grid = np.arange(0.0, end + step, step)
    b = ball.groupby(np.round(ball.t / step).astype(int))[["u", "v"]].median()
    c = pl.groupby(np.round(pl.t / step).astype(int))[["u", "v"]].median()
    c = c.reindex(range(len(grid))).interpolate(limit_direction="both")
    out = np.zeros((len(grid), 2))
    seen = np.array(sorted(b.index))
    look = int(round(LOOK_S / step))
    for i in range(len(grid)):
        if i in b.index:
            out[i] = b.loc[i].values
            continue
        k = np.searchsorted(seen, i)
        nxt = seen[k] if k < len(seen) and seen[k] - i <= look else None
        prv = seen[k - 1] if k > 0 and i - seen[k - 1] <= look else None
        if nxt is not None:   # favour where it turns up next
            out[i] = b.loc[nxt].values
            continue
        if prv is not None:
            out[i] = b.loc[prv].values
            continue
        crowd = c.iloc[i].values
        if np.isnan(crowd).any():   # no players anywhere in the match
            crowd = np.array([w / 2, h / 2])
        if k == 0:   # before the first ball: the players
            out[i] = crowd
            continue
        last, age = b.loc[seen[k - 1]].values, (i - seen[k - 1]) * step   # gone a while: drift to the players
        f = 1 - np.exp(-(age - LOOK_S) / DRIFT_S)
        out[i] = last + f * (crowd - last)
    out[:, 0] = _limit(_smooth(out[:, 0], step, SMOOTH_S), step, MAX_PAN * w)
    out[:, 1] = _limit(_smooth(out[:, 1], step, SMOOTH_S), step, MAX_PAN * h)
    return [[round(float(t), 2), round(float(u / w), 4), round(float(v / h), 4)] for t, (u, v) in zip(grid, out)]
