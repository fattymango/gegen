"""The Follow view's camera: frames the crowd of players (not a lone one, not a stray ball), leans towards a ball
that's among players, and pans (never cuts)."""
import numpy as np
import pandas as pd

from gegen import follow as F

W_PX, H_PX = 5000, 1600


def crowd(t, u0, px0, n):
    """n players close together: u from u0 (10 px apart), px from px0 (1 m apart)."""
    return [dict(t=t, kind="player", team=j % 2, x0=u0 + 10 * j, x1=u0 + 10 + 10 * j, y0=300, y1=340, px=px0 + j, py=30)
            for j in range(n)]


def ball(t, u, px):
    return dict(t=t, kind="ball", team=-1, x0=u - 5, x1=u + 5, y0=330, y1=340, px=px, py=30.5)


def view(rows):
    return np.array(F.track(pd.DataFrame(rows), W_PX, H_PX))[:, 1] * W_PX


rows = []
for k in range(400):
    t = k / 20
    rows += crowd(t, 1000, 40, 12) + crowd(t, 4000, 95, 1)   # the play, and one player far away (a keeper)
    rows.append(ball(t, 4005 if 8 <= t < 12 else 1100, 95 if 8 <= t < 12 else 50))   # 8-12 s: a "ball" at the keeper
u = view(rows)
play = np.mean([1005 + 10 * j for j in range(12)])
assert np.abs(u[6:14] - (play + F.BALL_W * (1100 - play))).max() < 40, u[6:14]   # leans to the ball among the players
assert np.abs(u[18:22] - play).max() < 200, u[18:22]   # a ball alone by the keeper doesn't pull the view across
assert np.abs(np.diff(u)).max() <= F.MAX_PAN * W_PX * F.STEP_S + 1   # pans, never cuts

rows = []   # a long ball: the crowd stays at 1000 px, the ball and two players run off to 2500 px
for k in range(400):
    t = k / 20
    far = t >= 8
    rows += crowd(t, 1000, 40, 14) + crowd(t, 2500 if far else 1050, 80 if far else 42, 2)
    rows.append(ball(t, 2505 if far else 1060, 80.5 if far else 42.5))
u = view(rows)
assert np.abs(u[24:34] - 2505).max() <= F.KEEP_U * H_PX + 10, u[24:34]   # the ball never leaves the picture
print("ok")
