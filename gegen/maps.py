"""Per-player pitch maps: heat map, pass map, shot map (pitch metres, 105 x 68, y = 0 at the far touchline)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplsoccer import Pitch

from .pitch import L, W
from .events import TURNOVER_KINDS

OUTCOME_COLOR = {"goal": "#f5c518", "saved": "#4fc3f7", "on target / unclear": "#4fc3f7", "blocked": "#ef9a9a",
                 "off target": "#bbbbbb", "off target / unclear": "#bbbbbb"}


def _pitch():
    return Pitch(pitch_type="custom", pitch_length=L, pitch_width=W, pitch_color="#1e5631", line_color="#e8e8e8",
                 linewidth=1, goal_type="box")


def _y(y):
    return W - np.asarray(y)   # mplsoccer custom pitches have y upwards; ours runs from the far touchline


def heatmap(ax, xy, color):
    p = _pitch()
    p.draw(ax=ax)
    xy = xy[(xy[:, 0] >= 0) & (xy[:, 0] <= L) & (xy[:, 1] >= 0) & (xy[:, 1] <= W)]
    if len(xy) > 5:
        stats = p.bin_statistic(xy[:, 0], _y(xy[:, 1]), statistic="count", bins=(21, 14))
        stats["statistic"] = stats["statistic"] / stats["statistic"].max()
        p.heatmap(stats, ax=ax, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("h", ["#1e563100", color]),
                  edgecolors="none")
    ax.set_title("Where he played", color="#eee", fontsize=9)


def passmap(ax, passes, color):
    """passes: rows with x0, y0 (passer) and x1, y1 (receiver), complete (bool)."""
    p = _pitch()
    p.draw(ax=ax)
    for done, c, a in ((True, color, .9), (False, "#ff6b6b", .7)):
        q = passes[passes.complete == done]
        if len(q):
            p.arrows(q.x0, _y(q.y0), q.x1, _y(q.y1), ax=ax, color=c, alpha=a, width=1.5, headwidth=4, headlength=4)
    n, ok = len(passes), int(passes.complete.sum()) if len(passes) else 0
    ax.set_title(f"Passes {ok}/{n} completed", color="#eee", fontsize=9)


def shotmap(ax, shots):
    """shots: rows with x, y, outcome."""
    p = _pitch()
    p.draw(ax=ax)
    xg = shots.xg.fillna(0.05) if "xg" in shots else pd.Series(0.05, index=shots.index)
    for (_, s), q in zip(shots.iterrows(), xg):   # marker area grows with the chance's xG
        p.scatter(s.x, _y(s.y), ax=ax, s=(2 if s.outcome == "goal" else 1) * (50 + 900 * q), marker="*" if s.outcome == "goal" else "o",
                  color=OUTCOME_COLOR.get(s.outcome, "#bbb"), edgecolors="black", zorder=3)
    ax.set_title(f"Shots {len(shots)}" + (f" · xG {xg.sum():.2f}" if "xg" in shots else ""), color="#eee", fontsize=9)


def player_card(xy, passes, shots, color):
    """One figure with the three maps side by side."""
    fig, axs = plt.subplots(1, 3, figsize=(12, 3), facecolor="#111")
    heatmap(axs[0], xy, color)
    passmap(axs[1], passes, color)
    shotmap(axs[2], shots)
    fig.tight_layout()
    return fig


def role_name(team_rows, role_xy, attack_dir):
    """'left back', 'centre mid', ... from a role's mean position relative to its team, facing attack_dir (+1 = right)."""
    cx, cy = team_rows
    depth = (role_xy[0] - cx) * attack_dir
    side = (role_xy[1] - cy) * attack_dir      # facing +x, the far touchline (y = 0) is on the left
    d = "back" if depth < -8 else "forward" if depth > 8 else "mid"
    s = "left" if side < -8 else "right" if side > 8 else "centre"
    return f"{s} {d}"


def running(rows):
    """Distance covered (km) and top speed (km/h) from pitch positions; jitter-sized steps and impossible
    speeds (> 11 m/s, faster than a sprinter) are ignored."""
    r = rows.sort_values(["id", "frame"])
    g = r.groupby("id")
    dt, d = g.t.diff(), np.hypot(g.px.diff(), g.py.diff())
    v = d / dt
    ok = (dt > 0) & (dt < 0.5) & (v < 11)
    smooth = v.where(ok).groupby(r.id).transform(lambda s: s.rolling(8, min_periods=6).mean())   # ~0.5 s
    top = np.nanpercentile(smooth, 99.5) if smooth.notna().any() else np.nan
    return d[ok].sum() / 1000, top * 3.6


def player_cards(df, ev, shots, colors, team_names=("Team A", "Team B")):
    """One card per formation role (player): heat map, pass map, shot map. Returns [(title, png_b64)]."""
    from .report import fig_png
    import pandas as pd
    p = df[(df.kind == "player") & (df.get("player", -1) >= 0) & df.px.notna()]
    if p.empty:
        return []
    out = []
    for team in (0, 1):
        tp = p[p.team == team]
        if tp.empty:
            continue
        from .goals import own_goals
        attack = 1 if own_goals(df)(tp.t.median()).get(team, 0.0) == 0.0 else -1
        centre = (tp.px.median(), tp.py.median())
        rcol = "role_frame" if "role_frame" in tp else "role"
        for role, rows in sorted(tp.groupby(rcol), key=lambda r: r[0]):
            name = "goalkeeper" if role == 10 else role_name(centre, (rows.px.median(), rows.py.median()), attack)
            mine = (ev.team == team) & (ev.frm_role == role) if "frm_role" in ev else ev.frm.isin(set(rows.id))
            pas = ev[(ev.kind == "pass") & mine].assign(complete=True)
            lost = ev[ev.kind.isin(TURNOVER_KINDS) & mine].assign(complete=False)
            passes = pd.concat([pas, lost]).dropna(subset=["x0", "x1"]) if "x0" in ev else pd.DataFrame(columns=["x0", "y0", "x1", "y1", "complete"])
            sm = (shots.team == team) & (shots.role == role) if "role" in shots else shots.player.isin(set(rows.id))
            sh = shots[sm].dropna(subset=["x"]) if len(shots) and "x" in shots else pd.DataFrame(columns=["x", "y", "outcome"])
            fig = player_card(rows[["px", "py"]].values[::3], passes, sh, colors[team])
            km, top = running(rows.assign(id=rows.id * 100 + role))   # fragments of this role, kept apart
            title = (f"{team_names[team]} · {name} · {len(pas)} passes · {len(sh)} shots · "
                     f"{km:.1f} km covered while on camera · top speed ≈{top:.0f} km/h")
            out.append((title, fig_png(fig)))
    return out


def team_shape(df, poss, team):
    """Average formation and block measures for one team, in and out of possession (pitch metres, oriented so the
    team attacks left -> right). Returns {phase: (role positions DataFrame, metrics dict)}."""
    import pandas as pd
    from .goals import own_goals
    sides = own_goals(df)
    p = df[(df.kind == "player") & (df.team == team) & df.px.notna() & ~df.keeper & (df.get("role_frame", df.role) >= 0)].copy()
    if p.empty or poss.empty:
        return {}
    own = np.array([sides(t).get(team, 0.0) for t in p.t.values])
    p["x"] = np.where(own == 0.0, p.px, L - p.px)        # distance from own goal line along the pitch
    p["y"] = np.where(own == 0.0, p.py, W - p.py)
    t0, t1, tm = poss.t0.values, poss.t1.values, poss.team.values
    i = np.searchsorted(t0, p.t.values, side="right") - 1
    holder = np.where((i >= 0) & (p.t.values < t1[np.clip(i, 0, None)]), tm[np.clip(i, 0, None)], -1)
    p["phase"] = np.where(holder == team, "with the ball", np.where(holder >= 0, "without the ball", "none"))
    out = {}
    for phase, q in p[p.phase != "none"].groupby("phase"):
        role_col = "role_frame" if "role_frame" in q else "role"
        n = q.groupby("frame").size()
        ok = n[n >= max(3, round(0.8 * q[role_col].nunique()))].index   # most of the outfield visible (8 of 10 at 11-a-side)
        if not len(ok):
            continue
        f = q[q.frame.isin(ok)].groupby("frame")
        line = f.x.apply(lambda x: np.sort(x.values)[:4].mean())          # back four's average depth
        length = f.x.apply(lambda x: np.percentile(x, 90) - np.percentile(x, 10))
        width = f.y.apply(lambda y: np.percentile(y, 90) - np.percentile(y, 10))
        out[phase] = (q.groupby(role_col)[["x", "y"]].median(),
                      dict(defensive_line_m=round(float(line.median()), 1), length_m=round(float(length.median()), 1),
                           width_m=round(float(width.median()), 1), frames=int(len(ok))))
    return out


def team_card(df, poss, team, color, name):
    """Average formation with and without the ball, plus block measures."""
    from .report import fig_png
    shape = team_shape(df, poss, team)
    if not shape:
        return None
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), facecolor="#111")
    for ax, phase in zip(axs, ("with the ball", "without the ball")):
        p = _pitch()
        p.draw(ax=ax)
        if phase in shape:
            pos, m = shape[phase]
            p.scatter(pos.x, _y(pos.y), ax=ax, s=180, color=color, edgecolors="black", zorder=3)
            for r, q in pos.iterrows():
                ax.annotate(str(int(r) + 1), (q.x, W - q.y), ha="center", va="center", fontsize=7, zorder=4)
            ax.axvline(m["defensive_line_m"], color=color, ls="--", lw=1)
            ax.set_title(f"{phase}: line {m['defensive_line_m']} m · length {m['length_m']} m · width {m['width_m']} m",
                         color="#eee", fontsize=8)
    fig.suptitle(f"{name} average shape (attacking →)", color="#eee", fontsize=10)
    fig.tight_layout()
    return fig_png(fig), shape


def pass_network(df, ev, team, color, name, min_passes=2):
    """Who passes to whom: nodes at each role's average on-ball position (attacking left -> right), sized by
    passes made; edges thicker with more passes between the pair."""
    from .report import fig_png
    from .goals import own_goals
    sides = own_goals(df)
    p = df[(df.kind == "player") & (df.team == team) & (df.role >= 0) & df.px.notna()]
    if p.empty or "x0" not in ev:
        return None
    pas = ev[(ev.kind == "pass") & (ev.team == team) & (ev.frm_role >= 0) & (ev.to_role >= 0)].dropna(subset=["x0", "x1"])
    if pas.empty:
        return None
    own = np.array([sides(t).get(team, 0.0) for t in pas.t.values])
    fx = np.where(own == 0.0, pas.x0, L - pas.x0)
    fy = np.where(own == 0.0, pas.y0, W - pas.y0)
    a, b = pas.frm_role.values, pas.to_role.values
    nodes = pd.DataFrame(dict(role=a, x=fx, y=fy)).groupby("role").agg(x=("x", "median"), y=("y", "median"), n=("x", "size"))
    pairs = pd.Series(list(zip(np.minimum(a, b), np.maximum(a, b)))).value_counts()
    fig, ax = plt.subplots(figsize=(6, 4), facecolor="#111")
    pt = _pitch()
    pt.draw(ax=ax)
    for (r1, r2), k in pairs.items():
        if k >= min_passes and r1 in nodes.index and r2 in nodes.index:
            pt.lines(nodes.x[r1], _y(nodes.y[r1]), nodes.x[r2], _y(nodes.y[r2]), ax=ax, lw=min(0.3 * k, 6), color=color, alpha=0.55, zorder=2)
    pt.scatter(nodes.x, _y(nodes.y), s=60 + 8 * nodes.n, ax=ax, color=color, edgecolors="black", zorder=3)
    for r, q in nodes.iterrows():
        ax.annotate("GK" if r == 10 else str(int(r) + 1), (q.x, W - q.y), ha="center", va="center", fontsize=7, zorder=4)
    ax.set_title(f"{name} pass network (attacking →), {len(pas)} passes", color="#eee", fontsize=9)
    return fig_png(fig)
