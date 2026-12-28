"""Where every player is all match, seen or not: fill the gaps between sightings of each person (identity.py).

Short gaps: a straight line from where he was last seen to where he reappeared. Long gaps: that line pulls less in the
middle, where his usual spot in the team takes over: the team's centre (estimated from the teammates in view, each
minus his own usual offset) plus this person's usual offset from it. So a full back gone while his team attacks moves
up the pitch with it and comes back for his reappearance. Estimated positions are flagged (seen=False): sprints and top
speed use seen positions only; distance is reported as seen + estimated.
"""
import numpy as np
import pandas as pd

BLEND_S = 5.0      # the straight line fully gives way to the team-shape estimate this far from either sighting
SMOOTH_N = 5       # seen positions: rolling median over this many analysed frames (jitter would add fake metres)...
SMOOTH_S = 1.0     # ...then a rolling mean over this many seconds
KEEPER = 10        # identity.py: person team*100 + 10 is the keeper
CENTRE_S = 10.0    # team centre: rolling mean over this many seconds (it jumps as players enter/leave the view;
                   # Sunday: estimated speed median 4 s 1.8, 10 s 1.5, 20 s 1.2 m/s vs 1.8 seen)
MAX_RUN_MS = 11.0  # steps faster than this (m/s) are tracking noise, not running
CLAIM_M = 40.0     # a visible player left without a person joins the off-camera teammate estimated closest (mean m, cap):
                   # 11 a side, so a visible teammate is one of the off-camera ones; the guess beats drawing him nowhere
CLAIM_MIN_N = 3    # ...for the stretch of the piece (analysed frames, at least this many) that teammate is off camera
MAP_GAP_S = 10.0   # a tracker piece that loses its pitch position (camera mapping gap) this long or less is bridged
CLAIM_ROUNDS = 2
EST_MAX_MS = 7.0   # an estimated (dashed) dot moves at most this fast: it glides, never jumps
SHORT_GAP_S = 1.0  # gaps this short (detector flicker) keep the straight line between sightings: no push, no limit
EDGE_BAND = 0.12     # a guessed dot inside the picture this far from every border is in plain view: never solid
DASH_MIN_S = 3.0     # shorter dashed spells between two solid ones are drawn solid (edge of the picture, camera pans)
STATE_MIN_N = 9      # solid/dashed state: rolling majority over this many analysed frames, so dots don't flicker
VIEW_EDGE = 0.03   # share of the picture at each border where a player may be cut off and missed by the detector:
                   # an estimate there is allowed; inside it the camera would have seen him, so it is moved out   # claim, rebuild the estimates (they now pass through the claimed sightings), claim again


def _team_centre(seen, offsets):
    """Per (team, t): mean over visible people of position minus their usual offset."""
    s = seen.assign(ox=seen.person.map(lambda k: offsets.get(k, (0, 0))[0]),
                    oy=seen.person.map(lambda k: offsets.get(k, (0, 0))[1]))
    return s.assign(cx=s.px - s.ox, cy=s.py - s.oy).groupby(["team", "t"])[["cx", "cy"]].mean()


def timeline(df, L=105.0, W=68.0):
    """One row per (person, analysed frame): t, frame, person, team, role, px, py, seen, piece (tracker id, -1 = estimated). df needs person (identity.assign*)."""
    times = np.sort(df.t.unique())
    frame_of = df.groupby("t").frame.first()
    p = df[(df.kind == "player") & (df.person >= 0) & df.px.notna()]
    p = p.assign(id=p.id if "id" in p else -1)
    seen = p.groupby(["person", "t"]).agg(team=("team", "first"), px=("px", "mean"), py=("py", "mean"),
                                          piece=("id", "first")).reset_index()
    seen = seen.sort_values(["person", "t"])
    fps = 1 / np.median(np.diff(times))
    stretch = (seen.groupby("person").t.diff().fillna(np.inf) > 3 / fps).cumsum()   # never smooth across a gap
    for c in ("px", "py"):
        seen[c] = seen.groupby(stretch)[c].transform(lambda s: s.rolling(SMOOTH_N, center=True, min_periods=1).median()
                                                     .rolling(max(1, round(SMOOTH_S * fps)), center=True, min_periods=1).mean())
    # usual offset from the team centre: two rounds (the centre estimate needs the offsets and vice versa)
    offsets = {}
    for _ in range(3):
        c = _team_centre(seen, offsets)
        m = seen.join(c, on=["team", "t"])
        offsets = {k: (float((g.px - g.cx).median()), float((g.py - g.cy).median())) for k, g in m.groupby("person")}
    centre = _team_centre(seen, offsets)
    # formation role each person holds most: lets the app put the role's name/number on him (keeper = 10)
    role_of = {}
    if "role_frame" in p:   # one role per person, one person per role (optimal matching on how often he held it)
        from scipy.optimize import linear_sum_assignment
        c = p[(p.role_frame >= 0) & (p.role_frame != KEEPER) & (p.person % 100 != KEEPER)]
        for team, g in c.groupby("team"):
            m = pd.crosstab(g.person, g.role_frame)
            r, k = linear_sum_assignment(-m.values)
            role_of.update({int(m.index[i]): int(m.columns[j]) for i, j in zip(r, k)})
    out = []
    for k, g in seen.groupby("person"):
        team = int(g.team.iloc[0])
        ct = centre.loc[team].reindex(times).interpolate(limit_direction="both")
        ct = ct.rolling(max(1, round(CENTRE_S * fps)), center=True, min_periods=1).mean()
        shape = ct.values + np.array(offsets[k])
        if k % 100 == KEEPER:   # seen only when play is near his goal: an offset from the team would drag him upfield
            shape = np.tile([np.median(g.px), np.median(g.py)], (len(times), 1))
        ts, x, y = g.t.values, g.px.values, g.py.values
        pos = np.full((len(times), 2), np.nan)
        is_seen = np.isin(times, ts)
        idx = np.searchsorted(times, ts)
        pos[idx] = np.c_[x, y]
        piece = np.full(len(times), -1)
        piece[idx] = g.piece.values
        j = np.searchsorted(ts, times)              # next sighting index for every frame
        before = np.clip(j - 1, 0, len(ts) - 1)
        after = np.clip(j, 0, len(ts) - 1)
        ta, tb = ts[before], ts[after]
        gap = ~is_seen
        f = np.where(tb > ta, (times - ta) / np.where(tb > ta, tb - ta, 1), 0.0)
        line = np.c_[x[before] + (x[after] - x[before]) * f, y[before] + (y[after] - y[before]) * f]
        near = np.minimum(np.abs(times - ta), np.abs(tb - times))
        near = np.where(times < ts[0], ts[0] - times, np.where(times > ts[-1], times - ts[-1], near))
        w = np.clip(near / BLEND_S, 0, 1)[:, None]
        anchor = np.where((times < ts[0])[:, None], np.c_[x[[0]], y[[0]]].repeat(len(times), 0),
                          np.where((times > ts[-1])[:, None], np.c_[x[[-1]], y[[-1]]].repeat(len(times), 0), line))
        est = (1 - w) * anchor + w * shape
        pos[gap] = est[gap]
        pos[:, 0], pos[:, 1] = pos[:, 0].clip(-2, L + 2), pos[:, 1].clip(-2, W + 2)
        # missed for under SHORT_GAP_S between two sightings: detector flicker, he is still in the picture
        is_seen = is_seen | (gap & (times > ts[0]) & (times < ts[-1]) & (tb - ta < SHORT_GAP_S))
        role = KEEPER if k % 100 == KEEPER else role_of.get(k, -1)
        out.append(pd.DataFrame(dict(t=times, frame=frame_of.reindex(times).values, person=k, team=team, role=role,
                                     px=pos[:, 0], py=pos[:, 1], seen=is_seen, piece=piece)))
    return pd.concat(out, ignore_index=True)


def claim(df, tl, max_m=CLAIM_M, strict=True):
    """Pieces identity.py left without a person are still somebody on the pitch: give each (longest first) to the
    teammate whose estimated off-camera path runs closest to it, for the frames he is off camera. Otherwise a visible
    player is drawn nowhere while his person is drawn dashed at a guess. Returns df with person filled where claimed."""
    df = df.copy()
    times = np.sort(tl.t.unique())
    est = {k: g.set_index("t").reindex(times) for k, g in tl.groupby("person")}
    seen = {k: g.seen.fillna(False).values.astype(bool) for k, g in est.items()}
    team_of = {k: int(g.team.dropna().iloc[0]) for k, g in est.items()}
    from . import identity as I
    free_rows = (df.kind == "player") & (df.team >= 0) & (df.person < 0) & df.px.notna()
    p = df[free_rows]
    xy = {k: e[["px", "py"]].values.copy() for k, e in est.items()}   # seen positions, updated as pieces are claimed

    def reachable(k, a, b, pa, pb):
        """Claiming frames a..b (indexes into times) for person k keeps him within running speed of his
        sightings either side (identity.py's rule); pa, pb: the piece's positions at a and b."""
        sk = seen[k]
        before = np.flatnonzero(sk[:a])
        if len(before):
            j = before[-1]
            if np.hypot(*(xy[k][j] - pa)) > I.MAX_RUN_MS * (times[a] - times[j]) + I.SLACK_M:
                return False
        after = np.flatnonzero(sk[b + 1:])
        if len(after):
            j = b + 1 + after[0]
            if np.hypot(*(xy[k][j] - pb)) > I.MAX_RUN_MS * (times[j] - times[b]) + I.SLACK_M:
                return False
        return True

    for _, g in sorted(p.groupby("id"), key=lambda kv: -len(kv[1])):
        pos = g.groupby("t")[["px", "py"]].mean()
        P_ = pos.values
        i = np.searchsorted(times, pos.index.values).clip(0, len(times) - 1)
        todo = np.ones(len(i), bool)
        tried = set()
        while todo.sum() >= CLAIM_MIN_N:   # a piece may be split: part to one teammate, the rest to another
            best, best_d = None, max_m
            for k, tm in team_of.items():
                if tm != int(g.team.iloc[0]) or k in tried:
                    continue
                free = todo & ~seen[k][i]
                # keep only stretches he can run to and from (no teleport between two different players)
                edges = np.flatnonzero(np.diff(np.r_[0, free.astype(int), 0]))
                for a, b in zip(edges[::2], edges[1::2] - 1):
                    if strict and not reachable(k, i[a], i[b], P_[a], P_[b]):
                        free[a:b + 1] = False
                if free.sum() < CLAIM_MIN_N:
                    continue
                e = xy[k]
                dd = np.hypot(e[i][free, 0] - P_[free, 0], e[i][free, 1] - P_[free, 1]).mean()
                if dd < best_d:
                    best, best_d = (k, free), dd
            if not best:
                break
            k, free = best
            tried.add(k)
            df.loc[g.index[g.t.isin(pos.index.values[free])], "person"] = k
            seen[k][i[free]] = True
            xy[k][i[free]] = P_[free]
            todo &= ~free
    return df


EXTEND_S = 3.0     # a piece is carried through detections the tracker dropped, up to this long at each loose end
OFF_PITCH_M = 1.0  # ...only through boxes whose feet are on the pitch or this close to its lines
EXTEND_IOU = 0.3   # ...each the box overlapping his previous box most (at least this much: 15 fps, players move little)


def _iou(a, b):
    """a (n, 4), b (m, 4) boxes x0 y0 x1 y1 -> (n, m)."""
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def extend_pieces(df, dets, cam_df, C, max_s=EXTEND_S, thr=EXTEND_IOU, L=105.0, W=68.0):
    """The tracker drops ~11% of player detections (a new track not confirmed yet, a lost one not resumed): the
    player is in the picture but in no piece, so he would be drawn dashed. Carry every teamed piece forward from
    each of its loose ends (and backward from each start) through those dropped detections, box to box."""
    from . import pitch as P
    box = ["x0", "y0", "x1", "y1"]
    df = df.copy()
    if "person" in df:
        df["person"] = df.person.fillna(-1).astype(int)
    pl = df[(df.kind == "player") & (df.team >= 0)]
    D = dets[dets.kind == "player"]
    xy = P.to_metres(D.t.values, ((D.x0 + D.x1) / 2).values, D.y1.values, cam_df, C)
    # feet off the pitch: the bench and spectators at the touchline (the detector's grass flag misses ~6% both ways)
    D = D[(xy[:, 0] > -OFF_PITCH_M) & (xy[:, 0] < L + OFF_PITCH_M) & (xy[:, 1] > -OFF_PITCH_M) & (xy[:, 1] < W + OFF_PITCH_M)]
    frames = np.sort(D.frame.unique())
    fi = {f: i for i, f in enumerate(frames)}
    tracked = {f: g[box].values for f, g in df[df.kind == "player"].groupby("frame")}
    free = {}   # frame -> (boxes, t, used flags) of detections the tracker dropped
    for f, g in D.groupby("frame"):
        b = g[box].values
        tb = tracked.get(f)
        keep = np.ones(len(b), bool) if tb is None or not len(tb) else _iou(b, tb).max(1) < 0.5
        if keep.any():
            lab = g[["L", "A", "B"]].values[keep] if {"L", "A", "B"} <= set(g) else np.full((keep.sum(), 3), np.nan)
            free[f] = [b[keep], float(g.t.iloc[0]), np.zeros(keep.sum(), bool), lab]
    span = max(1, int(round(max_s / np.median(np.diff(np.sort(D.t.unique()))))))
    new = []
    for pid, g in pl.sort_values("frame").groupby("id"):
        have = set(g.frame.values)
        for _, r in g.iterrows():
            i = fi.get(r.frame)
            if i is None:
                continue
            for step in (1, -1):
                nb = frames[i + step] if 0 <= i + step < len(frames) else None
                if nb is None or nb in have:
                    continue          # not a loose end in this direction
                cur = r[box].values.astype(float)[None]
                for k in range(1, span + 1):
                    j = i + step * k
                    if not 0 <= j < len(frames) or frames[j] in have or frames[j] not in free:
                        break
                    b, t, used, _ = free[frames[j]]
                    o = _iou(cur, b)[0]
                    o[used] = 0
                    m = o.argmax()
                    if o[m] < thr:
                        break
                    used[m] = True
                    cur = b[m][None]
                    have.add(frames[j])
                    new.append(dict(r.to_dict(), frame=frames[j], t=t, x0=b[m, 0], y0=b[m, 1], x1=b[m, 2], y1=b[m, 3],
                                    x=(b[m, 0] + b[m, 2]) / 2, y=b[m, 3]))
    new += _orphans(df, free, frames, thr)
    if not new:
        return df
    n = pd.DataFrame(new)
    xy = P.to_metres(n.t.values, n.x.values, n.y1.values, cam_df, C)
    n["px"], n["py"] = xy[:, 0], xy[:, 1]
    if "rig" in cam_df:   # whole pitch in view: a new piece living by a touchline is bench staff, as in roles (a coach in
        from .roles import by_whole_line   # a dark top took a team's kit colour and got a dot on the far line)
        by_line = by_whole_line(n.px, n.py).groupby(n.id).transform("mean")
        n = n[(by_line < 0.5) | (n.id < ORPHAN_ID0)]
        if n.empty:
            return df
    return pd.concat([df, n[df.columns.intersection(n.columns)]], ignore_index=True).sort_values(["t", "id"]).reset_index(drop=True)


ORPHAN_ID0 = 10_000_000   # ids of those new pieces start here; they are drawn only when claim() names them
ORPHAN_MIN_N = 3   # leftover dropped detections chained box to box into a new piece of at least this many frames


def _orphans(df, free, frames, thr):
    """Dropped detections no piece could take (the tracker never followed him there): chain them box to box into
    new pieces, team from the kit colour (nearest team mean; officials' colour: skipped), person -1 (claim() names
    them). Returns new rows."""
    pl = df[df.kind == "player"]
    if not {"L", "A", "B"} <= set(pl):
        return []
    means = {tm: pl[pl.team == tm][["L", "A", "B"]].mean().values for tm in (0, 1)}
    if "official" in pl and pl.official.fillna(False).astype(bool).any():
        means[-1] = pl[pl.official.fillna(False).astype(bool)][["L", "A", "B"]].mean().values
    chains, open_ = [], []
    for i, f in enumerate(frames):
        if f not in free:
            open_ = []
            continue
        b, t, used, lab = free[f]
        idx = np.flatnonzero(~used)
        nxt = []
        if open_ and len(idx):
            o = _iou(np.array([c[-1][2] for c in open_]), b[idx])
            for _ in range(min(o.shape)):
                a, k = np.unravel_index(o.argmax(), o.shape)
                if o[a, k] < thr:
                    break
                open_[a].append((f, t, b[idx[k]], lab[idx[k]])); nxt.append(open_[a])
                used[idx[k]] = True
                o[a, :] = 0; o[:, k] = 0
        for k in idx[~used[idx]]:
            used[k] = True
            c = [(f, t, b[k], lab[k])]; chains.append(c); nxt.append(c)
        open_ = nxt
    rows, nid = [], max(int(df.id.max()) + 1, ORPHAN_ID0)
    for c in chains:
        if len(c) < ORPHAN_MIN_N:
            continue
        labs = np.array([x[3] for x in c])
        if np.isnan(labs).all():
            continue
        m = np.nanmedian(labs, 0)
        if np.isnan(m).any():
            continue
        team = min(means, key=lambda tm: np.linalg.norm(means[tm] - m))
        if team < 0:
            continue
        for f, t, bx, _ in c:
            rows.append(dict(kind="player", id=nid, team=team, person=-1, role_frame=-1, frame=f, t=t, x0=bx[0], y0=bx[1],
                             x1=bx[2], y1=bx[3], x=(bx[0] + bx[2]) / 2, y=bx[3]))
        nid += 1
    return rows


def bridge_mapping_gaps(df, max_s=MAP_GAP_S):
    """Player rows with no pitch position (the camera-to-pitch mapping dropped out) inside a tracker piece get a
    straight line between the piece's positions either side: he is on camera, only the mapping is missing."""
    df = df.copy()
    pl = (df.kind == "player") & df.id.notna() if "id" in df else df.kind == "player"
    if "id" not in df or not pl.any():
        return df
    g = df[pl].sort_values("t")
    known = g.t.where(g.px.notna())
    before = known.groupby(g.id).ffill()
    after = known.groupby(g.id).bfill()
    ok = g.px.isna() & (after - before <= max_s)
    for c in ("px", "py"):
        filled = g.set_index("t").groupby(g.id.values)[c].transform(lambda s: s.interpolate("index", limit_area="inside")).values
        df.loc[g.index[ok.values], c] = filled[ok.values]
    return df


def timeline_claimed(df, L=105.0, W=68.0):
    """timeline() after bridging mapping gaps and with unassigned visible pieces claimed by off-camera teammates
    (claim). Returns (df, timeline)."""
    df = bridge_mapping_gaps(df)
    tl = timeline(df, L, W)
    for strict in [True] * CLAIM_ROUNDS + [False]:   # first only claims he can run to; then the rest (glide smooths)
        df = claim(df, tl, strict=strict)
        tl = timeline(df, L, W)
    return df, tl


def _view(cam, p):
    """What _inside needs of a camera at params p: its homography, or the panorama itself (gegen.rig)."""
    return cam.H(p) if hasattr(cam, "H") else cam


def _inside(Hm, xy, w, h, edge):
    """Pitch points xy (..., 2) that the camera (homography Hm, picture w x h) shows, more than edge from each border."""
    if not isinstance(Hm, np.ndarray):   # panorama
        uv, ok = Hm.project(None, xy.reshape(-1, 2))
        u, v = uv[:, 0].reshape(xy.shape[:-1]), uv[:, 1].reshape(xy.shape[:-1])
        return ok.reshape(xy.shape[:-1]) & (u > edge * w) & (u < (1 - edge) * w) & (v > edge * h) & (v < (1 - edge) * h)
    q = np.concatenate([xy, np.ones(xy.shape[:-1] + (1,))], -1) @ Hm.T
    z = q[..., 2]
    u, v = q[..., 0] / np.where(z > 0, z, 1), q[..., 1] / np.where(z > 0, z, 1)
    return (z > 0) & (u > edge * w) & (u < (1 - edge) * w) & (v > edge * h) & (v < (1 - edge) * h)


def keep_out_of_view(tl, cam_df, C, L=105.0, W=68.0, edge=VIEW_EDGE, vmax=EST_MAX_MS):
    """An off-camera player cannot stand where the camera shows empty grass: estimates that project inside the
    picture are moved just outside the view (on the pitch), to the way out nearest where his dot already is. Dots
    then move at most vmax: forward from his last sighting and backward from his next, so a dot never jumps when
    he leaves or comes back into view, or when the camera pans (the view on the pitch is convex: along each of 16
    directions the way out is found by halving)."""
    from . import pitch as P
    tl = tl.sort_values(["person", "t"]).reset_index(drop=True)
    times = np.sort(tl.t.unique())
    people = tl.person.unique()
    T, N = len(times), len(people)
    ti, pi = np.searchsorted(times, tl.t.values), np.searchsorted(np.sort(people), tl.person.values)
    order = np.argsort(people); people = people[order]
    X = np.full((T, N, 2), np.nan); S = np.ones((T, N), bool)
    X[ti, pi] = tl[["px", "py"]].values; S[ti, pi] = tl.seen.values
    cam, prm, bad = P.cam_at(times, cam_df, C)
    w, h = cam.w, cam.h
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    d = np.c_[np.cos(ang), np.sin(ang)]

    def inside(Hm, xy, edge=edge):
        return _inside(Hm, xy, w, h, edge)

    # a guessed frame is never drawn solid in the middle of the picture: if he were there the detector would have
    # him, and a detected player already has a solid dot (his own, a teammate's wrong join, or an unnamed one)
    inner = np.zeros((T, N), bool)
    for k in np.flatnonzero((~S).any(1)):
        if not bad[k]:
            inner[k] = inside(_view(cam, prm[k]), X[k], EDGE_BAND)
    on = pd.DataFrame(S).rolling(STATE_MIN_N, center=True, min_periods=1).mean().values > 0.5
    S = S | (on & ~inner)
    for n in range(N):   # a dashed spell under DASH_MIN_S between two solid ones, at the picture edge: he is cut off
        gap = ~S[:, n]
        edges = np.flatnonzero(np.diff(np.r_[0, gap.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if a > 0 and b < T and times[b] - times[a - 1] < DASH_MIN_S and not inner[a:b, n].any():
                S[a:b, n] = True
    out = X.copy()
    for k in range(T):
        est = ~S[k] & ~np.isnan(X[k, :, 0])
        tgt = X[k].copy()
        if est.any() and not bad[k]:
            Hm = _view(cam, prm[k])
            j = np.flatnonzero(est & inside(Hm, X[k]))
            if len(j):
                p0 = X[k, j][:, None, :]
                lo, hi = np.zeros((len(j), 16)), np.full((len(j), 16), 150.0)
                for _ in range(12):
                    mid = (lo + hi) / 2
                    ins = inside(Hm, p0 + d * mid[..., None])
                    lo, hi = np.where(ins, mid, lo), np.where(ins, hi, mid)
                ex = p0 + d * (hi[..., None] + 0.5)
                ok = ~inside(Hm, p0 + d * 150.0) & (ex[..., 0] > -1) & (ex[..., 0] < L + 1) & (ex[..., 1] > -1) & (ex[..., 1] < W + 1)
                ref = out[k - 1, j] if k else X[k, j]
                ref = np.where(np.isnan(ref), X[k, j], ref)
                cost = np.where(ok, np.hypot(*(ex - ref[:, None, :]).transpose(2, 0, 1)), np.inf)
                c = cost.argmin(1)
                got = np.isfinite(cost[np.arange(len(j)), c])
                tgt[j[got]] = ex[np.arange(len(j)), c][got]
        out[k] = np.where(est[:, None], tgt, X[k])
        if k and est.any():   # forward: from where the dot was, at most vmax
            prev = out[k - 1, est]
            step = out[k, est] - prev
            n = np.hypot(step[:, 0], step[:, 1])[:, None]
            lim = vmax * (times[k] - times[k - 1])
            out[k, est] = np.where(np.isnan(prev), out[k, est], prev + step * np.minimum(1, lim / np.maximum(n, 1e-9)))
    for k in range(T - 2, -1, -1):   # backward: always able to reach where he is next
        est = ~S[k]
        if est.any():
            nxt = out[k + 1, est]
            step = out[k, est] - nxt
            n = np.hypot(step[:, 0], step[:, 1])[:, None]
            lim = vmax * (times[k + 1] - times[k])
            out[k, est] = np.where(np.isnan(nxt), out[k, est], nxt + step * np.minimum(1, lim / np.maximum(n, 1e-9)))
    tl[["px", "py"]] = out[ti, np.searchsorted(people, tl.person.values)]
    tl["seen"] = S[ti, np.searchsorted(people, tl.person.values)]   # "seen" = drawn solid: on camera
    return tl


DRAW_MAX_MS = 12.0  # no guessed dot moves faster than this (above any sprint)


def glide(tl, vmax=DRAW_MAX_MS):
    """Last step before drawing: a guessed (dashed) dot moves at most vmax (a forward, then a backward pass), so
    it never jumps. A seen dot is always drawn on his box: when his name moves to another box (a wrong join) the
    name jumps, but every dot stays on a real player (a glide there left visible players drawn as lagging ghosts)."""
    tl = tl.sort_values(["person", "t"]).reset_index(drop=True)
    times = np.sort(tl.t.unique())
    people = np.sort(tl.person.unique())
    ti, pi = np.searchsorted(times, tl.t.values), np.searchsorted(people, tl.person.values)
    X0 = np.full((len(times), len(people), 2), np.nan)
    X0[ti, pi] = tl[["px", "py"]].values
    S = np.zeros((len(times), len(people)), bool)
    S[ti, pi] = tl.seen.values
    X = X0.copy()
    for rng in (range(1, len(times)), range(len(times) - 2, -1, -1)):   # forward, then backward on its result: meets the next box
        for k in rng:
            j = k - 1 if rng.step == 1 else k + 1
            ref, step = X[j], X[k] - X[j]
            n = np.hypot(step[:, 0], step[:, 1])[:, None]
            lim = vmax * abs(times[k] - times[j])
            g = np.where(np.isnan(ref) | np.isnan(n), X[k], ref + step * np.minimum(1, lim / np.maximum(n, 1e-9)))
            X[k] = np.where(S[k][:, None], X0[k], g)
    tl[["px", "py"]] = X[ti, pi]
    return tl


DRAW_MIN_N = 5       # a tracked box is drawn only from a piece at least this many analysed frames long (scraps flicker)
DRAW_HOLD_S = 0.5    # a piece missed this long or less between two of its boxes: drawn on the line between them
DRAW_SLACK_M = 1.0   # ...a box further than this + MAX_RUN_MS * dt from the piece's last box starts a new dot
DOT_ID0 = 20_000_000  # dot ids (a piece, cut at jumps) start here
KIT_N = 9            # kit colour check: rolling median over this many of a piece's boxes
STILL_S, STILL_M, STILL_MS = 10.0, 3.5, 1.0   # whole view: a dot by a line this long, within this spread (m) or this slow
                                              # on average (m/s), is staff even with a name
DRAW_OFF_M = 1.0     # boxes whose feet map further than this off the pitch (bench, spectators, mapping slips): not drawn


WHOLE_PITCH_PLAYERS = 19   # as roles: median players per frame from which the camera sees the whole pitch
OFF_INSIDE_M = 3.0         # officials at least this far inside the touchlines: the referee
OFF_KIT_RATIO_WHOLE = 0.35  # whole view: a piece is the referee's only if its kit is this much nearer his than its team's
                            # (first half: at 1.0 a fifth of white/red rows were dropped, 3 of 11 dots missing)


def drawn(df, tl, L=105.0, W=68.0):
    """What the tactical view draws: one solid dot per player box the camera sees, nothing else. No guesses: an
    estimated spot read as a ghost wherever it was put. Dot = tracker piece cut at jumps (column piece = dot id), position =
    its boxes, smoothed within the piece; name = the piece's person at that moment (one piece per person per frame:
    the longest keeps it). Appended to the timeline (kept for distances) whose own rows all get hide=True."""
    times = np.union1d(df.t.unique(), tl.t.unique())   # every analysed frame
    fps = 1 / np.median(np.diff(times))
    p = df[(df.kind == "player") & (df.team >= 0) & df.px.notna()]
    lab = {"L", "A", "B"} <= set(p) and "official" in df and df.official.fillna(False).astype(bool).any()
    p = p.groupby(["id", "t"]).agg(frame=("frame", "first"), team=("team", "first"), person=("person", "first"),
                                   px=("px", "mean"), py=("py", "mean"),
                                   **({c: (c, "mean") for c in "LAB"} if lab else {})).reset_index()
    if lab:   # a piece the tracker moved onto a referee: his kit (rolling median) is nearer the officials' than the team's
        p = p.sort_values(["id", "t"])
        kit = p.groupby("id")[["L", "A", "B"]].transform(lambda c: c.rolling(KIT_N, center=True, min_periods=1).median()).values
        offs = df[df.official.fillna(False).astype(bool)]
        whole = df[df.kind == "player"].groupby("frame").size().median() >= WHOLE_PITCH_PLAYERS
        if whole:   # whole-pitch view: officials include coaches standing at the line; the kit to avoid is the referee's
            offs = offs[offs.py.between(OFF_INSIDE_M, W - OFF_INSIDE_M)]
        off = offs[["L", "A", "B"]].median().values
        team = np.stack([df[(df.kind == "player") & (df.team == k)][["L", "A", "B"]].median().values for k in (0, 1)])
        d_team = np.linalg.norm(kit - team[p.team.values.astype(int)], axis=1)
        # whole view: the referee's kit may sit close to a team's (yellow vs white under floodlights): only clearly his
        p = p[~(np.linalg.norm(kit - off, axis=1) < (OFF_KIT_RATIO_WHOLE if whole else 1.0) * d_team)]
    # the tracker sometimes moves a piece onto another player: cut it wherever it moves faster than anyone runs, so each
    # part is its own dot (smoothing a cut-less jump made a dot slide across the pitch at 40 m/s)
    p = p.sort_values(["id", "t"])
    dt, step = p.groupby("id").t.diff(), np.hypot(p.groupby("id").px.diff(), p.groupby("id").py.diff())
    cut = (p.id != p.id.shift()) | (step > DRAW_SLACK_M + MAX_RUN_MS * dt) | (dt > DRAW_HOLD_S + 1e-6)   # ...or after a gap
    jumped = cut & (p.id == p.id.shift())   # a dot that starts where its piece jumped (or came back after a gap)
    p = p.assign(piece=p.id, id=DOT_ID0 + cut.cumsum())
    jumped = set(p.id[jumped])
    p = p[p.groupby("id").t.transform("size") >= DRAW_MIN_N]
    out = []
    for pid, g in p.groupby("id"):
        ts = g.t.values
        k0, k1 = np.searchsorted(times, [ts[0], ts[-1]])
        grid = times[k0:k1 + 1]
        x, y = (np.interp(grid, ts, g[c].values) for c in ("px", "py"))
        x = pd.Series(x).rolling(SMOOTH_N, center=True, min_periods=1).median().rolling(max(1, round(SMOOTH_S * fps)), center=True, min_periods=1).mean().values
        y = pd.Series(y).rolling(SMOOTH_N, center=True, min_periods=1).median().rolling(max(1, round(SMOOTH_S * fps)), center=True, min_periods=1).mean().values
        who = g.person.values[np.clip(np.searchsorted(ts, grid, side="right") - 1, 0, len(ts) - 1)]
        out.append(pd.DataFrame(dict(t=grid, person=who, team=int(g.team.iloc[0]), px=x, py=y, piece=pid, n=len(g))))
    d = pd.concat(out, ignore_index=True)
    d = d[d.px.between(-DRAW_OFF_M, L + DRAW_OFF_M) & d.py.between(-DRAW_OFF_M, W + DRAW_OFF_M)]
    d = d.sort_values("n", ascending=False)
    d.loc[(d.person >= 0) & d.duplicated(["person", "t"]), "person"] = -1   # a name on two boxes: the longer piece keeps it
    if df[df.kind == "player"].groupby("frame").size().median() >= WHOLE_PITCH_PLAYERS:
        # whole-pitch view: a dot mostly without a player's name, living by a touchline, is bench staff (coaches in dark
        # tops took a team's kit colour: dots on the far line all match on the two-lens Vole clip)
        from . import pitch as P
        from .roles import WHOLE_LINE_M, by_whole_line
        # On a goal line wide of the goal a name doesn't save a dot that began with a jump: the piece leapt from a player
        # onto staff there and kept his name (Vole 10:14, 11:34; a corner taker walks to the flag, no jump). Not on the
        # touchlines: wingers' pieces jump there too (that cut 5% of the dots)
        goal = ((d.px < WHOLE_LINE_M) | (d.px > L - WHOLE_LINE_M)) & ((d.py - W / 2).abs() > P.MARK["gbox_w"] / 2)   # corners too
        g = d.assign(line=by_whole_line(d.px, d.py), named=(d.person >= 0) & ~(d.piece.isin(jumped) & goal)).groupby("piece")
        staff = g.line.transform("mean").ge(0.5) & g.named.transform("mean").lt(0.5)   # (a name can land on him briefly)
        # ...and, name or not, a dot standing still by a line: coaches at the bench carried players' names for minutes
        # (Vole: 5 of 6 checked); wingers on the line move 6-16 m at 1.2-2.6 m/s
        o = d.sort_values("t")
        step = np.hypot(o.groupby("piece").px.diff(), o.groupby("piece").py.diff()).groupby(o.piece).sum()
        h = o.groupby("piece").agg(dur=("t", lambda t: t.max() - t.min()), sx=("px", "std"), sy=("py", "std"))
        still = (h.dur >= STILL_S) & ((np.hypot(h.sx, h.sy) < STILL_M) | (step / h.dur.clip(lower=1e-6) < STILL_MS))
        # only by the benches' touchline (the one more still dots stand on) and the goal lines: a player waiting on the
        # other touchline at a dead ball stood still 14 s (Vole 23:46)
        far = o.groupby("piece").py.median() < W / 2
        on_line = d.assign(line=by_whole_line(d.px, d.py)).groupby("piece").line.mean() >= 0.5
        bench_far = h.dur[still & on_line & far].sum() >= h.dur[still & on_line & ~far].sum()
        other = (d.py > W - WHOLE_LINE_M) if bench_far else (d.py < WHOLE_LINE_M)
        other = (other & (d.px > WHOLE_LINE_M) & (d.px < L - WHOLE_LINE_M)).groupby(d.piece).mean() >= 0.5
        still &= ~other.reindex(still.index).fillna(False)
        staff |= g.line.transform("mean").ge(0.5) & d.piece.map(still).fillna(False).astype(bool)
        d = d[~staff]
    role = tl.groupby("person").role.first()
    frame = pd.concat([df[["t", "frame"]], tl[["t", "frame"]]]).groupby("t").frame.first()
    d = d.assign(frame=frame.reindex(d.t).values, role=d.person.map(role).fillna(-1).astype(int), seen=True, hide=False,
                 drawn=True).drop(columns="n")
    return pd.concat([tl.assign(hide=True, drawn=False), d], ignore_index=True).sort_values(["t", "person"]).reset_index(drop=True)


DASH_ID0 = 10_000_000  # dashed dot ids (one per unbroken spell) start here, apart from solid ones (DOT_ID0)
DASH_MIN_N = 8         # a dashed spell shorter than this many analysed frames is not drawn (flicker at the picture edge)
DASH_NEAR_S = 10.0     # a guess is drawn only this close in time to his last or next solid dot
DASH_NEAR_M = 2.0      # a guess this close to a solid dot of his team is that player (a wrong or missing name): not drawn
DASH_BODY_M = 1.0      # ...nor this high above his feet (waist): a body in the picture would have been detected
DASH_SLACK_M = 0.5     # ...a step further than this + EST_MAX_MS * dt ends the spell: a new dot starts, none slides


DASH_VIEW_M = np.inf    # a guess inside the picture is drawn too when no dot of his team is within this (missed by the detector)


def dashed(tl, cam_df, C, edge=0.0, vmax=EST_MAX_MS, near_s=DASH_NEAR_S, view_m=DASH_VIEW_M):
    """Off-camera guesses the tactical view may draw dashed, appended as drawn rows (seen=False). Strict: a guess is
    drawn only within DASH_NEAR_S of his last or next solid dot, and while (1) no solid dot carries that person or sits within DASH_NEAR_M of the guess, and the team stays within its number of people, (2) the camera at that moment shows neither his feet nor his waist there (outside
    the picture or in its outer VIEW_EDGE, where a player may be cut off), (3) it moves at walking-to-running pace without gaps; each unbroken spell of at
    least DASH_MIN_N frames is its own dot (piece = DASH_ID0 + spell), so the app never slides one into a solid dot."""
    from . import pitch as P
    g = tl[~tl.drawn & (tl.person >= 0)]   # seen too: keep_out_of_view holds some guesses solid (no box); the picture test decides
    solid = tl[tl.drawn & (tl.person >= 0)]
    g = g[~pd.MultiIndex.from_frame(g[["t", "person"]]).isin(pd.MultiIndex.from_frame(solid[["t", "person"]]))]
    # only near a sighting: his last or next solid dot at most DASH_NEAR_S away (further, the guess is made up)
    near_s_max, near_s = near_s, np.full(len(g), np.inf)
    for k, idx in g.groupby("person").indices.items():
        st = np.sort(solid.t.values[solid.person.values == k])
        if len(st):
            ts = g.t.values[idx]
            i = np.searchsorted(st, ts)
            near_s[idx] = np.minimum(np.abs(ts - st[np.clip(i - 1, 0, None)]), np.abs(st[np.clip(i, None, len(st) - 1)] - ts))
    g = g[near_s <= near_s_max]
    times = np.sort(tl.t.unique())
    ti = np.searchsorted(times, g.t.values)
    cam, prm, bad = P.cam_at(times, cam_df, C)
    hidden = np.zeros(len(g), bool)   # spot out of the camera's sight at that moment (it pans): may be drawn
    xy = g[["px", "py"]].values
    for k in np.unique(ti[~bad[ti]]):
        m = ti == k
        Hm = _view(cam, prm[k])
        hidden[m] = ~_inside(Hm, xy[m], cam.w, cam.h, edge)
        if isinstance(cam, P.Camera):   # feet just under the picture: his body is in it, so he would be seen
            import cv2
            up = cam.K(prm[k][3], prm[k][4] if len(prm[k]) > 4 else 0.0) @ cv2.Rodrigues(np.asarray(prm[k][:3], float))[0][:, 2] * np.sign(cam.C[2])   # up = towards the camera
            hidden[m] &= ~_inside(Hm + np.c_[np.zeros((3, 2)), DASH_BODY_M * up], xy[m], cam.w, cam.h, edge)
    g = g.assign(k=ti)
    near = g.reset_index().merge(tl[tl.drawn][["t", "team", "px", "py"]], on=["t", "team"], suffixes=("", "_s"))
    d = pd.Series(np.hypot(near.px - near.px_s, near.py - near.py_s).values, index=near["index"]).groupby(level=0).min()
    d = d.reindex(g.index).fillna(np.inf).values
    g = g[(hidden | (d > view_m)) & (d >= DASH_NEAR_M)].sort_values(["t", "person"])
    # never more dots than the team has people: a guess beyond that is someone on camera under another (or no) name
    size = tl[tl.person >= 0].groupby("team").person.nunique()
    n_solid = tl[tl.drawn].groupby(["t", "team"]).size()
    room = size.reindex(g.team).values - n_solid.reindex(pd.MultiIndex.from_frame(g[["t", "team"]])).fillna(0).values
    g = g[g.groupby(["t", "team"]).cumcount().values < room].sort_values(["person", "t"])
    dt, step = g.groupby("person").t.diff(), np.hypot(g.groupby("person").px.diff(), g.groupby("person").py.diff())
    cut = (g.person != g.person.shift()) | (g.k.diff() != 1) | (step > DASH_SLACK_M + vmax * dt)
    g = g.assign(piece=DASH_ID0 + cut.cumsum())
    g = g[g.groupby("piece").t.transform("size") >= DASH_MIN_N].drop(columns="k")
    return pd.concat([tl, g.assign(hide=False, drawn=True, seen=False)], ignore_index=True).sort_values(["t", "person"]).reset_index(drop=True)


def distances(tl):
    """Per person: km seen, km estimated, top speed (km/h, seen only), share of the match seen."""
    rows = []
    tl = tl[tl.person >= 0]
    for k, g in tl.sort_values("t").groupby("person"):
        dt = np.diff(g.t.values)
        step = np.hypot(np.diff(g.px.values), np.diff(g.py.values))
        ok = (dt > 0) & (step / np.where(dt > 0, dt, 1) < MAX_RUN_MS)
        both_seen = g.seen.values[1:] & g.seen.values[:-1]
        # top speed within one tracker piece only: a step between two pieces may join two different players
        one = both_seen & (g.piece.values[1:] == g.piece.values[:-1]) if "piece" in g else both_seen
        v = pd.Series(np.where(ok & one, step / np.where(dt > 0, dt, 1), np.nan)).rolling(8, min_periods=6).mean()
        rows.append(dict(person=k, team=int(g.team.iloc[0]), km_seen=step[ok & both_seen].sum() / 1000,
                         km_estimated=step[ok & ~both_seen].sum() / 1000,
                         top_kmh=float(np.nanpercentile(v, 99.5) * 3.6) if v.notna().any() else np.nan,
                         seen_share=float(g.seen.mean())))
    d = pd.DataFrame(rows)
    d["km"] = d.km_seen + d.km_estimated
    return d.round(3)
