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
COLOUR_W = 1.0      # weight of a shirt colour beyond that spread in the match cost
TEAM_PEN = 6.0      # cost of a detection clearly in the other team's kit joining a track that is clearly one team
TEAM_MIN = 4        # clear kit votes a track needs before it counts as one team...
TEAM_SHARE = 0.8    # ...with at least this share for one kit
KIT_RATIO = 0.7     # a detection votes for a kit only when clearly closer to it than to the other

KEEP_S = 3.0        # s: a player unseen this long ends his track
NEW_CONF = 0.5      # a track starts only from a detection this confident
LOW_CONF = 0.35     # second round: detections down to this


def kit_votes(col):
    """Each detection's kit (0 / 1 / -1 unclear) from the match's two biggest shirt colour clusters."""
    from sklearn.cluster import KMeans
    ok = np.isfinite(col).all(1)
    X = col[ok]
    X = X[np.random.default_rng(0).choice(len(X), min(len(X), 20000), replace=False)]
    km = KMeans(3, n_init=10, random_state=0).fit(X)
    K = km.cluster_centers_[np.argsort(-np.bincount(km.labels_))[:2]]   # (a third group for referees / keepers split the striped team: 3x the swaps)
    d = np.linalg.norm(np.where(ok[:, None], col, 0)[:, None] - K[None], axis=2)
    v = np.where(d[:, 0] < KIT_RATIO * d[:, 1], 0, np.where(d[:, 1] < KIT_RATIO * d[:, 0], 1, -1))
    return np.where(ok, v, -1)


def depth_metres_per_px(to_metres, t, u, v):
    """Metres the foot point moves per pixel of height, and the unit line-of-sight direction (on the pitch)."""
    a = to_metres(t, u, v)
    b = to_metres(t, u, v + 1.0)
    d = b - a
    n = np.hypot(d[:, 0], d[:, 1])
    return n, d / np.where(n > 0, n, 1)[:, None]


LINK_S = 5.0        # offline: join a piece that ends to one that starts within this many seconds...
LINK_RATIO = 0.6    # ...only when it is clearly the best fit both ways (two players out of a crowd: leave them apart)
LINK_EDGE_S = 0.6   # end / start position and velocity from this much of each piece


def link(out):
    """Join track pieces across short gaps, the whole match at once: a piece's end (where it was heading) against
    every later piece's start, same team only, cost as in the tracker (metres in standard deviations of how far he
    could have run). A join is made only when it is clearly the best for both pieces, so the tracker's breaks at
    crossings stay breaks unless one way of continuing is clearly right."""
    g = out.sort_values("t").groupby("id")
    rows = []
    for pid, q in g:
        a, b = q[q.t <= q.t.iloc[0] + LINK_EDGE_S], q[q.t >= q.t.iloc[-1] - LINK_EDGE_S]
        k = q.kit[q.kit >= 0]
        team = int(k.mode().iloc[0]) if len(k) >= TEAM_MIN and (k == k.mode().iloc[0]).mean() >= TEAM_SHARE else -1
        dt = max(b.t.iloc[-1] - b.t.iloc[0], 1e-3)
        vel = np.array([b.mx.iloc[-1] - b.mx.iloc[0], b.my.iloc[-1] - b.my.iloc[0]]) / dt if len(b) > 1 else np.zeros(2)
        sp = np.hypot(*vel)
        vel = vel * min(1.0, 9.0 / sp) if sp > 0 else vel
        rows.append((pid, a.t.iloc[0], b.t.iloc[-1], a.mx.median(), a.my.median(), b.mx.iloc[-1], b.my.iloc[-1], *vel, team))
    P = pd.DataFrame(rows, columns=["id", "t0", "t1", "sx", "sy", "ex", "ey", "vx", "vy", "team"])
    gap = P.t0.values[None] - P.t1.values[:, None]                       # end of row piece -> start of column piece
    ok = (gap > 0) & (gap <= LINK_S)
    ok &= ~((P.team.values[:, None] >= 0) & (P.team.values[None] >= 0) & (P.team.values[:, None] != P.team.values[None]))
    h = np.clip(gap, 0, 1.0)   # carry on in the same direction for at most a second
    px, py = P.ex.values[:, None] + P.vx.values[:, None] * h, P.ey.values[:, None] + P.vy.values[:, None] * h
    cost = np.hypot(P.sx.values[None] - px, P.sy.values[None] - py) / (POS_SD + RUN_MS * np.clip(gap, 0, None) * 0.5)
    cost = np.where(ok & (cost <= GATE), cost, np.inf)
    nxt = {}
    for i in range(len(P)):
        j = int(np.argmin(cost[i]))
        if not np.isfinite(cost[i, j]):
            continue
        row2 = np.partition(cost[i], 1)[1] if len(P) > 1 else np.inf
        col2 = np.partition(cost[:, j], 1)[1] if len(P) > 1 else np.inf
        if cost[i, j] <= LINK_RATIO * min(row2, col2) and int(np.argmin(cost[:, j])) == i:
            nxt[P.id[i]] = P.id[j]
    root = {}
    for a in P.sort_values("t0").id:   # chains: each piece takes the id of the first piece of its chain
        for b in [nxt.get(a)]:
            if b is not None:
                root[b] = root.get(a, a)
    return out.assign(id=out.id.map(lambda i: root.get(i, i)))


def _team(tr):
    n = sum(tr["kits"])
    return int(np.argmax(tr["kits"])) if n >= TEAM_MIN and max(tr["kits"]) >= TEAM_SHARE * n else -1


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
    p["kit"] = kit_votes(col) if TEAM_PEN and p.has_col.sum() > 100 else -1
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
            cost = cost + COLOUR_W * np.where(np.isfinite(cd), np.clip(cd - 1, 0, None), 0)   # beyond normal shirt-colour spread
            if TEAM_PEN:   # a track that is clearly one team doesn't take a detection clearly in the other kit
                team = np.array([_team(tracks[k]) for k in free])
                dk = dets.kit.to_numpy()
                cost = cost + TEAM_PEN * ((team[:, None] >= 0) & (dk[None] >= 0) & (team[:, None] != dk[None]))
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
                if row.kit >= 0:
                    tr["kits"][int(row.kit)] += 1
                tr["t"], tr["n"] = t, tr["n"] + 1
                ids[row.name] = tr["id"]
                used.append(a)
            free = [k for j, k in enumerate(free) if j not in set(used)]
        for idx, row in g[(g.conf >= NEW_CONF) & (ids[g.index] < 0)].iterrows():   # confident and unmatched: someone new
            tracks.append(dict(id=next_id, pos=np.array([row.mx, row.my]), vel=np.zeros(2), t=t,
                               col=np.array([row.L, row.A, row.B]) if row.has_col else np.full(3, np.nan), n=1,
                               kits=[int(row.kit == 0), int(row.kit == 1)]))
            ids[idx] = next_id
            next_id += 1
    out = p.reset_index(drop=True).assign(id=ids)
    out = out[out.id >= 0].drop(columns=["mpp", "rx", "ry", "has_col"])
    if LINK_S:
        out = link(out)
    out = out.drop(columns=["mx", "my", "kit"])
    out["x"] = (out.x0 + out.x1) / 2
    out["y"] = out.y1
    return out.reset_index(drop=True)
