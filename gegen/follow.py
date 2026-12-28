"""Where a virtual camera operator would point, for the Follow view of a camera that never moves.

The ball path alone is too unreliable to steer by (seen about half the time; strays, boots and motion blobs in
between): following it, or looking ahead for it, kept showing empty grass. The view frames the play instead: the
middle of the players, weighted towards where they crowd together, pulled halfway to the ball when the ball moves like
one and is among players. It pans smoothly, never cuts. Scored on the two-lens Vole clip by players and steady balls
kept in view (gegen eval in the commit message).
"""
import numpy as np

STEP_S = 0.5
CROWD_M = 15.0       # a player's weight: (players within this many metres of him)^2, so the crowd around the ball counts
BALL_NEAR_M = 10.0   # the ball pulls the view only with at least BALL_NEAR_N players this close to it...
BALL_NEAR_N = 2
BALL_W = 0.5         # ...this far from the crowd's middle towards the ball
SMOOTH_S = 1.0       # time constant of the camera's own movement (both ways in time: no lag)
MAX_PAN = 0.1        # share of the picture's width (and height) the view moves per second at most: it pans, never cuts
KEEP_U, KEEP_V = 0.25, 0.12   # that ball stays this close to the aim (shares of the picture's height: the app's tightest
                              # zoom shows +-0.36 x +-0.2 of it), so it's never out of the picture...
BALL_HOLD_S = 2.0    # ...and where it was last seen is kept this long when it drops out (two-lens Vole 9:40, 11:20)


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
    """tracks.parquet rows (t, kind, team, x0..y1 in px, px, py in metres) -> [[t, x, y], ...] as shares of width /
    height of the picture."""
    from .api import steady_ball
    pl = df[(df.kind == "player") & df.px.notna()]
    if "team" in pl:
        pl = pl[pl.team >= 0]   # not officials or staff
    pl = pl.assign(u=(pl.x0 + pl.x1) / 2, v=pl.y1)   # players by their feet
    ball = df[(df.kind == "ball") & df.px.notna()].drop_duplicates("t").sort_values("t")
    ball = ball[steady_ball(ball.t.values, ball.px.values, ball.py.values)]
    ball = ball.assign(u=(ball.x0 + ball.x1) / 2, v=(ball.y0 + ball.y1) / 2)
    end = df.t.max() if len(df) else 0.0
    grid = np.arange(0.0, end + step, step)
    by_bin = {k: g[["u", "v", "px", "py"]].values for k, g in pl.groupby(np.round(pl.t / step).astype(int))}
    b = ball.groupby(np.round(ball.t / step).astype(int))[["u", "v", "px", "py"]].median()
    out = np.zeros((len(grid), 2))
    last = np.array([w / 2, h / 2])
    keep, seen = None, -np.inf
    keep_r = np.array([KEEP_U, KEEP_V]) * h
    for i in range(len(grid)):
        g = by_bin.get(i)
        if g is None or not len(g):
            out[i] = last
            continue
        d = np.hypot(g[:, 2, None] - g[None, :, 2], g[:, 3, None] - g[None, :, 3])
        wt = (d < CROWD_M).sum(1).astype(float) ** 2
        aim = np.average(g[:, :2], axis=0, weights=wt)
        if i in b.index:
            r = b.loc[i]
            if (np.hypot(g[:, 2] - r.px, g[:, 3] - r.py) < BALL_NEAR_M).sum() >= BALL_NEAR_N:
                keep, seen = np.array([r.u, r.v]), grid[i]
                aim = aim + BALL_W * (keep - aim)
        if keep is not None and grid[i] - seen <= BALL_HOLD_S:
            aim = np.clip(aim, keep - keep_r, keep + keep_r)
        out[i] = last = aim
    out[:, 0] = _limit(_smooth(out[:, 0], step, SMOOTH_S), step, MAX_PAN * w)
    out[:, 1] = _limit(_smooth(out[:, 1], step, SMOOTH_S), step, MAX_PAN * h)
    return [[round(float(t), 2), round(float(u / w), 4), round(float(v / h), 4)] for t, (u, v) in zip(grid, out)]
