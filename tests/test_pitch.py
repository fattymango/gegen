"""Synthetic checks for pitch calibration and formation roles."""
import numpy as np
import pandas as pd

from gegen import pitch as P, roles as RO


def _camera():
    src = np.float32([[52.5, 0], [52.5, 68], [88.5, 13.84], [88.5, 54.16], [105, 0]])
    dst = np.float32([[483, 203], [555, 918], [1285, 245], [1722, 577], [1500, 165]])
    import cv2
    H, _ = cv2.findHomography(src, dst)
    return P.from_homography(H)


def test_round_trip_metres():
    cam, p = _camera()
    xy = np.array([[52.5, 34.0], [70.0, 10.0], [90.0, 50.0]])
    uv, ok = cam.project(p, xy)
    assert ok.all()
    cam_df = pd.DataFrame([[0.0, *p, 5.0], [10.0, *p, 5.0]], columns=["t", "rx", "ry", "rz", "f", "cost"])
    back = P.to_metres(np.full(3, 5.0), uv[:, 0], uv[:, 1], cam_df, cam.C)
    assert np.abs(back - xy).max() < 1e-6


def test_roles_survive_broken_ids():
    rng = np.random.default_rng(0)
    shape = np.array([[-20, -20], [-20, -7], [-20, 7], [-20, 20], [0, -15], [0, 0], [0, 15], [18, -12], [18, 0], [18, 12]])
    rows, next_id, ids = [], 0, list(range(10))
    for f in range(600):
        centre = np.array([50 + 15 * np.sin(f / 60), 34])
        if f % 50 == 0:   # every player's track breaks: new tracker ids
            ids = list(range(next_id, next_id + 10))
            next_id += 10
        for k in range(10):
            if rng.random() < 0.15:   # off camera
                continue
            x, y = centre + shape[k] + rng.normal(0, 1.5, 2)
            rows.append(dict(frame=f, t=f / 15, kind="player", id=ids[k], team=0, keeper=False, px=x, py=y))
    df = RO.assign_roles(pd.DataFrame(rows))
    # each true slot should map to one role, and ids of different slots to different roles
    truth = df.id % 10
    pairs = df.groupby(truth).role.agg(lambda r: r.value_counts().index[0])
    assert pairs.nunique() == 10


def test_possession_follows_the_wider_team():
    from gegen import events as E
    rng = np.random.default_rng(1)
    rows = []
    for f in range(400):
        wide = 0 if f < 200 else 1   # team 0 has the ball first, then team 1
        for team in (0, 1):
            s = 15 if team == wide else 6
            for k in range(10):
                x, y = 52 + rng.normal(0, s), 34 + rng.normal(0, s)
                rows.append(dict(frame=f, t=f / 10, kind="player", id=team * 100 + k, team=team, keeper=False, px=x, py=y))
    poss = E.possession_by_shape(pd.DataFrame(rows))
    secs = (poss.t1 - poss.t0).groupby(poss.team).sum()
    assert abs(secs[0] - 20) < 2 and abs(secs[1] - 20) < 2


def test_zone_passes_respect_attacking_direction():
    from gegen import events as E
    # team 0 stands left of team 1 -> defends x = 0, attacks right
    rows = [dict(frame=f, t=f / 10, kind="player", id=k + 10 * tm, team=tm, keeper=False, px=30 + 40 * tm + k, py=34)
            for f in range(50) for tm in (0, 1) for k in range(8)]
    df = pd.DataFrame(rows)
    ev = pd.DataFrame([
        dict(t=1.0, kind="pass", team=0, x0=60, y0=34, x1=75, y1=34),   # into final third, progressive
        dict(t=2.0, kind="pass", team=0, x0=80, y0=34, x1=95, y1=34),   # into the box, progressive
        dict(t=3.0, kind="pass", team=1, x0=60, y0=34, x1=75, y1=34),   # team 1 attacks left: backwards
    ])
    z = E.zone_passes(ev, df)
    assert z[0] == dict(final_third_entries=1, passes_into_box=1, progressive_passes=2)
    assert z[1] == dict(final_third_entries=0, passes_into_box=0, progressive_passes=0)

from gegen.anysize import plausible
assert plausible(105, 68) and plausible(108.1, 65) and plausible(40, 25) and plausible(25, 16)
assert not plausible(195.4, 128.9) and not plausible(60, 70) and not plausible(15, 10)
