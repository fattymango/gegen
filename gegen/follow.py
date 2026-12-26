"""Where a virtual camera operator would point, for the Follow view of a camera that never moves.

The ball is seen about half the time, and the players' middle is ~20 m from it on average: switching between the two
made the view jump back and forth. Instead: follow a ball near a player; when it's lost, stay where it was for a few
seconds (it's usually still there, hidden by a player), then drift towards the players; and move smoothly.
"""
import numpy as np
import pandas as pd

STEP_S = 0.5
BALL_NEAR_M = 15.0   # a "ball" further than this from every player is a stray (spare ball, white boot): not followed
HOLD_S = 3.0         # a lost ball is looked for where it was this long...
DRIFT_S = 4.0        # ...then the view drifts to the players' middle with this time constant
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
    last, age = None, np.inf
    for i in range(len(grid)):
        crowd = c.iloc[i].values
        crowd = None if np.isnan(crowd).any() else crowd   # no players anywhere in the match
        if i in b.index:
            last, age = b.loc[i].values, 0.0
            out[i] = last
            continue
        age += step
        if last is None:
            out[i] = crowd if crowd is not None else (w / 2, h / 2)
        elif age <= HOLD_S or crowd is None:
            out[i] = last
        else:   # drift from where the ball was lost to the players
            k = 1 - np.exp(-(age - HOLD_S) / DRIFT_S)
            out[i] = last + k * (crowd - last)
    out[:, 0] = _limit(_smooth(out[:, 0], step, SMOOTH_S), step, MAX_PAN * w)
    out[:, 1] = _limit(_smooth(out[:, 1], step, SMOOTH_S), step, MAX_PAN * h)
    return [[round(float(t), 2), round(float(u / w), 4), round(float(v / h), 4)] for t, (u, v) in zip(grid, out)]
