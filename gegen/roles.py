"""Player identity from formation roles.

Tracker ids break every time a player is hidden or leaves the frame (hundreds of fragments per match).
Each team keeps a shape, though: 10 outfield roles at fairly stable offsets from the team's centre.
We learn those offsets (EM: assign visible players to roles by optimal matching, update role means) and give
every track fragment the role it holds most often. One role = one player for the maps and per-player stats.
shortcut: players who swap roles for long spells get merged/split; fine for heat maps, upgrade with jersey re-ID.
"""
import numpy as np
import pandas as pd

from . import pitch as P
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

N_ROLES = 10
MIN_VISIBLE = 6


def _assign(pos, means, iters=3):
    """Match visible players to roles allowing the whole shape to shift (some players are off camera)."""
    shift = pos.mean(0) - means.mean(0)
    for _ in range(iters):
        cost = np.linalg.norm((pos - shift)[:, None] - means[None], axis=2)
        r, c = linear_sum_assignment(cost)
        shift = (pos[r] - means[c]).mean(0)
    out = np.full(len(pos), -1)
    out[r] = c
    return out, shift


def learn(team_rows, sample_every=5, em_iters=5):
    """team_rows: one team's outfield rows with frame, px, py. Returns role means (10 x 2, team-centred)."""
    frames = [g for _, g in team_rows.groupby("frame")]
    frames = [g for g in frames[::sample_every] if len(g) >= MIN_VISIBLE]
    full = [g[["px", "py"]].values - g[["px", "py"]].values.mean(0) for g in frames if len(g) == N_ROLES]
    if len(full) < 20:
        full = [g[["px", "py"]].values - g[["px", "py"]].values.mean(0) for g in frames]
    if not full or sum(map(len, full)) < N_ROLES:   # too few players seen together (small-sided game, sparse tracking)
        return None
    means = KMeans(N_ROLES, n_init=10, random_state=0).fit(np.vstack(full)).cluster_centers_
    for _ in range(em_iters):
        acc = [[] for _ in range(N_ROLES)]
        for g in frames:
            pos = g[["px", "py"]].values
            a, shift = _assign(pos, means)
            for i, k in enumerate(a):
                if k >= 0:
                    acc[k].append(pos[i] - shift)
        means = np.array([np.median(a, 0) if a else m for a, m in zip(acc, means)])
    return means


KEEPER_FROM_UNASSIGNED = True
KEEPER_FIX_TEAM = True    # also re-team coloured tracks living in the box their team attacks
KEEPER_BOX_SHARE = 0.8   # a track living inside its own penalty area this much of the time is the keeper...
KEEPER_DEEP_SHARE = 0.5  # ...if it is also the player nearest that goal line this often (attackers crowding the box at
                         # a corner live there too, but are not the deepest: they became extra "keepers", up to 7 at once)
WHOLE_PITCH_PLAYERS = 19  # median players per frame from which the camera sees the whole pitch, not a follow-cam crop...
WHOLE_BOX_SHARE = 0.4     # ...then a keeper may be out of his box more (sweeping): in it this share of his track
WHOLE_DEEP_SHARE = 0.75   # ...as long as he is the deepest player this much of it


def mark_keepers(df):
    """Keepers by place: a track that stays in a penalty area and is usually the deepest player there (the colour-based
    guess misses keepers whose kit is close to one team's). At most one keeper per team in a frame: the deepest."""
    from .goals import own_goals
    from .pitch import W
    sides = own_goals(df)
    df = df.copy()
    df["keeper"] = False   # every keeper must pass the place test: the colour/pass guess also picked corner takers
    p = df[(df.kind == "player") & df.px.notna()]
    lo, hi = p.groupby("frame").px.transform("min"), p.groupby("frame").px.transform("max")
    # the whole pitch in view all match (two-lens rig): a keeper is seen even when he comes out of his box
    whole = p.groupby("frame").size().median() >= WHOLE_PITCH_PLAYERS if len(p) else False
    team_was = df.team.copy()
    for pid, g in p.groupby("id"):
        if len(g) < 50:
            continue
        own = int(g.team.iloc[0])
        for team, goal in sides(g.t.median()).items():
            if team != own and not (KEEPER_FROM_UNASSIGNED and (own < 0 or KEEPER_FIX_TEAM)):
                continue
            inside = (np.abs(g.px - goal) <= P.MARK["box_d"]) & (np.abs(g.py - W / 2) <= P.MARK["box_w"] / 2)
            deep = (g.px <= lo[g.index]) if goal < P.L / 2 else (g.px >= hi[g.index])
            if (inside.mean() >= KEEPER_BOX_SHARE and deep.mean() >= KEEPER_DEEP_SHARE) or \
                    (whole and inside.mean() >= WHOLE_BOX_SHARE and deep.mean() >= WHOLE_DEEP_SHARE):
                m = (df.id == pid) & (df.kind == "player")
                df.loc[m, "team"], df.loc[m, "keeper"] = team, True
                break
    k = df[df.keeper & df.px.notna()]
    if len(k):   # two keepers of one team in a frame: keep the one nearest that team's goal, the other is a player again
        gap = pd.Series(np.abs(k.px.values - [sides(t).get(int(tm), np.nan) for t, tm in zip(k.t, k.team)]), index=k.index)
        k, gap = k[gap.notna()], gap.dropna()
        best = gap.groupby([k.frame, k.team]).idxmin()
        extra = k.index.difference(best.values)
        df.loc[extra, "keeper"], df.loc[extra, "team"] = False, team_was[extra]
    return df


LINESMAN_M = 2.5         # a linesman lives on a touchline: within this many metres of it, or outside...
LINESMAN_SHARE = 0.85    # ...for this share of a long track (wingers visit the line, they don't live on it)
LINESMAN_MIN_ROWS = 150  # ~10 s at 15 analysed fps
WHOLE_LINE_M = 5.0       # whole-pitch views: the band is wider, since at the far touchline a pixel is ~0.5 m deep and
                         # coaches at the benches mapped 3-4 m inside it (two-lens Vole clip: dots on the board)


def by_whole_line(px, py):
    """Whole-pitch views: feet in the band along a touchline, or along a goal line wide of the goal area (coaches by the
    corner flag on the two-lens Vole clip; a keeper stays in front of his goal)."""
    wide = np.abs(np.asarray(py) - P.W / 2) > P.MARK["gbox_w"] / 2
    return ((py < WHOLE_LINE_M) | (py > P.W - WHOLE_LINE_M)
            | (wide & ((px < WHOLE_LINE_M) | (px > P.L - WHOLE_LINE_M))))


OWN_KIT_RATIO = 0.5      # a shirt this much closer to its team's kit than to the other's is clearly that team: not an official
OFFICIAL_RATIO = 0.7     # a shirt this much closer to the linesmen's colour than to either kit is an official (one kit for all)
REF_OVERLAP = 0.1        # ...but there is one referee: a track overlapping a more referee-like one for longer than this share is a player


REF_ODD = 25.0     # Lab units: a shirt this far from the kit of the team it was put in is unusual for that team...
REF_SAME = 18.0    # ...referee pieces are alike each other within this...
REF_COVER = 0.3    # ...never two at once, and together cover this share of the match


def whole_pitch_officials(p, shirt, team, n, on_line, kits):
    """Officials when the whole pitch is seen all match (two-lens rig). Anyone living on a touchline is not a player,
    whatever the colour (linesmen, coaches and subs standing at the line: players visit it, they don't live there).
    The referee is the one person whose shirt is unusual for the team he was put in, the same in every piece, and
    never there twice at once: of the candidates' colours, the one whose alike, non-overlapping pieces cover most of
    the match (at least REF_COVER). No linesmen needed to learn his colour (none may be seen, or none in yellow)."""
    lines = shirt.index[(n.values >= LINESMAN_MIN_ROWS) & (on_line.values >= LINESMAN_SHARE)]
    g = p.groupby("id")
    t0, t1 = g.t.min().reindex(shirt.index), g.t.max().reindex(shirt.index)
    own = np.array([np.linalg.norm(shirt.loc[i].values - kits.loc[team[i]].values) if team[i] in kits.index else np.inf
                    for i in shirt.index])
    cand = shirt.index[(own > REF_ODD) & (n.values >= 30) & ~shirt.index.isin(lines)]
    best, best_cover = [], 0.0
    for seed in cand:
        alike = [i for i in cand if np.linalg.norm(shirt.loc[i].values - shirt.loc[seed].values) < REF_SAME]
        taken = []
        for i in sorted(alike, key=lambda i: -n[i]):
            if all(min(t1[i], t1[j]) - max(t0[i], t0[j]) <= REF_OVERLAP * (t1[i] - t0[i]) for j in taken):
                taken.append(i)
        cover = sum(t1[i] - t0[i] for i in taken)
        if cover > best_cover:
            best, best_cover = taken, cover
    span = p.t.max() - p.t.min()
    ref = best if span > 0 and best_cover >= REF_COVER * span else []
    return list(lines) + list(ref)


def mark_officials(df):
    """Referee and linesmen get no team (official = True). Linesmen by place: long tracks living on a touchline whose
    shirt is not clearly a team's. Then anyone (but a keeper) wearing the linesmen's colour: the referee."""
    from .pitch import W
    df = df.copy()
    df["official"] = False
    if not {"L", "A", "B"} <= set(df.columns):   # no shirt colours measured: can't tell officials from players
        return df
    p = df[(df.kind == "player") & df.py.notna() & ~df.keeper].dropna(subset=["L", "A", "B"])
    if p.empty:
        return df
    kits = p[p.team >= 0].groupby("team")[["L", "A", "B"]].median()
    if len(kits) < 2:
        return df
    g = p.groupby("id")
    shirt, team, n = g[["L", "A", "B"]].median(), g.team.first(), g.size()
    d = np.linalg.norm(shirt.values[:, None] - kits.values[None], axis=2)   # distance to kit 0, kit 1
    own = np.where(team.values >= 0, d[np.arange(len(d)), team.clip(lower=0).values], np.inf)
    other = np.where(team.values >= 0, d[np.arange(len(d)), 1 - team.clip(lower=0).values], np.inf)
    clearly_team = own < OWN_KIT_RATIO * other
    on_line = ((p.py < LINESMAN_M) | (p.py > W - LINESMAN_M)).groupby(p.id).mean().reindex(shirt.index)
    if p.groupby("frame").size().median() >= WHOLE_PITCH_PLAYERS:   # whole pitch in view all match (gegen.rig)
        on_line = by_whole_line(p.px, p.py).groupby(p.id).mean().reindex(shirt.index)
        ids = whole_pitch_officials(p, shirt, team, n, on_line, kits)
        m = df.id.isin(ids) & (df.kind == "player") & ~df.keeper
        df.loc[m, "team"], df.loc[m, "official"] = -1, True
        return df
    lines = (n.values >= LINESMAN_MIN_ROWS) & (on_line.values >= LINESMAN_SHARE) & ~clearly_team
    official = lines.copy()
    if lines.any():
        colour = np.average(shirt.values[lines], axis=0, weights=n.values[lines])
        d_off = np.linalg.norm(shirt.values - colour, axis=1)
        ref = np.flatnonzero((d_off < OFFICIAL_RATIO * d.min(1)) & (n.values >= 30) & ~lines)
        whole = p.groupby("frame").size().median() >= WHOLE_PITCH_PLAYERS
        if not whole:   # follow cam: as before (the one-referee rule is unscored on the Sunday / Rangers truth)
            official[ref] = True
            ref = ref[:0]
        # one referee at a time: most referee-like first, then only tracks not overlapping him in time. A kit close
        # to the officials' colour (yellow and black stripes vs a yellow referee) otherwise turns whole players into him.
        t0, t1 = g.t.min().values, g.t.max().values
        taken = []
        for i in ref[np.argsort((d_off / np.maximum(d.min(1), 1e-6))[ref])]:
            over = sum(max(0.0, min(t1[i], t1[j]) - max(t0[i], t0[j])) for j in taken)
            if over <= REF_OVERLAP * (t1[i] - t0[i]):
                taken.append(i)
        official[taken] = True
    ids = shirt.index[official]
    m = df.id.isin(ids) & (df.kind == "player") & ~df.keeper
    df.loc[m, "team"], df.loc[m, "official"] = -1, True
    return df


def assign_roles(df):
    """Adds 'role' to player rows (0..9 outfield, 10 = keeper, -1 = unknown) and 'player' = team*100 + role,
    taking each tracker id's majority role. Needs px, py (pitch metres)."""
    df = df.copy()
    df["role"] = -1
    df = mark_officials(mark_keepers(df))
    p = df[(df.kind == "player") & (df.team >= 0) & df.px.notna()]
    out = {}
    for team, rows in p.groupby("team"):
        outfield = rows[~rows.keeper] if "keeper" in rows else rows
        means = learn(outfield)
        if means is None:
            continue
        for _, g in outfield.groupby("frame"):
            if len(g) < 3:
                continue
            a, _ = _assign(g[["px", "py"]].values, means)
            out.update(zip(g.index, a))
        if "keeper" in rows:
            out.update(dict.fromkeys(rows.index[rows.keeper], N_ROLES))
    df.loc[list(out), "role"] = pd.Series(out)
    df["role_frame"] = df.role   # unique within a frame (optimal matching); 'role' below is per track
    m = (df.kind == "player") & (df.role >= 0)
    major = df[m].groupby("id").role.agg(lambda r: r.value_counts().index[0])
    df["role"] = df.id.map(major).fillna(-1).astype(int)
    df["player"] = np.where(df.role >= 0, df.team * 100 + df.role, -1)
    return df


def role_at(df, ids, times):
    """Role each (tracker id, time) held at that moment (per-frame matching): stabler than the fragment's
    majority role, which changes with how the tracker happened to split tracks."""
    col = "role_frame" if "role_frame" in df else "role"
    p = df[(df.kind == "player") & (df[col] >= 0)][["id", "t", col]].sort_values("t")
    q = pd.DataFrame(dict(id=np.asarray(ids), t=np.asarray(times, float), k=np.arange(len(ids)))).sort_values("t")
    m = pd.merge_asof(q, p, on="t", by="id", direction="nearest", tolerance=2.0)
    return m.set_index("k")[col].reindex(range(len(ids))).fillna(-1).astype(int).values
