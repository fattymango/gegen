"""Player tracking in pitch metres, for a fixed camera with the whole pitch mapped (gegen.rig).

BoT-SORT matches boxes by overlap in the picture. Far from a low mast a player is ~12 px wide and moves ~9 px
between analysed frames, so his boxes barely overlap and his track keeps breaking; growing the boxes instead makes
neighbours swap, because a few pixels of height there are many metres of depth. Here each player is a point on the
pitch with a velocity. A detection's cost is its distance from where the player should be by now, measured in
metres but with the line of sight from the mast discounted by how many metres one pixel covers there (feet
jitter a few px), plus a penalty for a different shirt colour. Two rounds as in ByteTrack: confident detections,
then the rest for the players still unmatched.
Rig test match, 5 min after kick-off, vs BoT-SORT: 121 tracks instead of 261, likely swaps 5 instead of 7
(settings swept in .scratch: a looser gate joins more but swaps more).
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

GATE = 4.5          # match cost above this: not the same player (cost ~ standard deviations)
POS_SD = 0.9        # m: a matched detection's spread across the line of sight
JITTER_PX = 3.5     # px: foot height jitter of a detection box, turned into metres along the line of sight
RUN_MS = 7.0        # m/s: how fast the uncertainty of an unseen player grows
COLOUR_SD = 14.0    # Lab units: shirt colour spread of one player across frames
KEEP_S = 3.0        # s: a player unseen this long ends his track
NEW_CONF = 0.5      # a track starts only from a detection this confident
LOW_CONF = 0.35     # second round: detections down to this


def depth_metres_per_px(to_metres, t, u, v):
    """Metres the foot point moves per pixel of height, and the unit line-of-sight direction (on the pitch)."""
    a = to_metres(t, u, v)
    b = to_metres(t, u, v + 1.0)
    d = b - a
    n = np.hypot(d[:, 0], d[:, 1])
    return n, d / np.where(n > 0, n, 1)[:, None]


def track_metres(players, to_metres, fps, stride):
    """players: detection rows (frame, t, x0..y1, conf, L, A, B). Returns the rows kept, with an id column."""
    p = players.copy()
    u, v = ((p.x0 + p.x1) / 2).values, p.y1.values
    xy = to_metres(p.t.values, u, v)
    mpp, ray = depth_metres_per_px(to_metres, p.t.values, u, v)
    p["mx"], p["my"], p["mpp"], p["rx"], p["ry"] = xy[:, 0], xy[:, 1], mpp, ray[:, 0], ray[:, 1]
    p = p[np.isfinite(p.mx) & np.isfinite(p.my)]
    col = p[["L", "A", "B"]].to_numpy(float)
    p["has_col"] = np.isfinite(col).all(1)
    ids = np.full(len(p), -1)
    tracks = []   # dicts: id, pos, vel, t, col, n
    next_id = 0
    rows = {f: g for f, g in p.reset_index(drop=True).groupby("frame")}
    for f in sorted(rows):
        g = rows[f]
        t = g.t.iloc[0]
        tracks = [k for k in tracks if t - k["t"] <= KEEP_S]
        free = list(range(len(tracks)))
        for lo, hi in ((NEW_CONF, 2.0), (LOW_CONF, NEW_CONF)):
            dets = g[(g.conf >= lo) & (g.conf < hi)]
            if dets.empty or not free:
                continue
            P = np.array([tracks[k]["pos"] + tracks[k]["vel"] * (t - tracks[k]["t"]) for k in free])
            gap = np.array([t - tracks[k]["t"] for k in free])
            D = dets[["mx", "my"]].to_numpy()
            r = D[None] - P[:, None]                                   # tracks x dets x 2
            ray = dets[["rx", "ry"]].to_numpy()[None]
            along = (r * ray).sum(-1)
            across = r[..., 0] * ray[..., 1] - r[..., 1] * ray[..., 0]
            sd_move = POS_SD + RUN_MS * gap[:, None] * 0.5
            sd_along = np.hypot(sd_move, JITTER_PX * dets.mpp.to_numpy()[None])
            cost = np.hypot(along / sd_along, across / sd_move)
            tc = np.array([tracks[k]["col"] for k in free])
            dc = dets[["L", "A", "B"]].to_numpy(float)
            cd = np.linalg.norm(tc[:, None] - dc[None], axis=-1) / COLOUR_SD
            cost = cost + np.where(np.isfinite(cd), np.clip(cd - 1, 0, None), 0)   # beyond normal shirt-colour spread
            cost = np.where(cost > GATE, 1e6, cost)
            ri, ci = linear_sum_assignment(cost)
            used = []
            for a, b in zip(ri, ci):
                if cost[a, b] >= 1e6:
                    continue
                k, row = free[a], dets.iloc[b]
                tr = tracks[k]
                dt = max(t - tr["t"], 1e-3)
                new = np.array([row.mx, row.my])
                pred = tr["pos"] + tr["vel"] * dt
                # alpha-beta filter, trusting the detection less along the line of sight where it jitters
                w = 1.0 / (1.0 + (JITTER_PX * row.mpp / POS_SD) ** 2)
                ray_v = np.array([row.rx, row.ry])
                res = new - pred
                res = res - (1 - w) * (res @ ray_v) * ray_v
                old = tr["pos"]
                tr["pos"] = pred + 0.7 * res
                tr["vel"] = 0.7 * tr["vel"] + 0.3 * (tr["pos"] - old) / dt
                tr["vel"] *= min(1.0, 9.0 / max(np.hypot(*tr["vel"]), 1e-6))   # nobody runs faster than 9 m/s
                if row.has_col:
                    tr["col"] = 0.9 * tr["col"] + 0.1 * np.array([row.L, row.A, row.B]) if np.isfinite(tr["col"]).all() else np.array([row.L, row.A, row.B])
                tr["t"], tr["n"] = t, tr["n"] + 1
                ids[row.name] = tr["id"]
                used.append(a)
            free = [k for j, k in enumerate(free) if j not in set(used)]
        for idx, row in g[(g.conf >= NEW_CONF) & (ids[g.index] < 0)].iterrows():   # confident and unmatched: someone new
            tracks.append(dict(id=next_id, pos=np.array([row.mx, row.my]), vel=np.zeros(2), t=t,
                               col=np.array([row.L, row.A, row.B]) if row.has_col else np.full(3, np.nan), n=1))
            ids[idx] = next_id
            next_id += 1
    out = p.reset_index(drop=True).assign(id=ids)
    out = out[out.id >= 0].drop(columns=["mx", "my", "mpp", "rx", "ry", "has_col"])
    out["x"] = (out.x0 + out.x1) / 2
    out["y"] = out.y1
    return out.reset_index(drop=True)
