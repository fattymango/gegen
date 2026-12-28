"""Goals and shots.

Goals: every goal is followed by a kickoff — ball on the centre spot, each team entirely in its own half.
In open play the teams are interleaved, so "teams cleanly split left/right for 2+ seconds" is a strong signal.
The team that kicks off conceded; the scorer is the other team's last touch before it.

Shots: a touch followed by a fast ball (camera pan removed) heading at a goal. Goal mouths are found with a
zero-shot detector (OWLv2) run only on those few candidate frames.
"""
import numpy as np
import pandas as pd

from . import pitch as P

SPLIT = 0.9          # share of (A, B) player pairs ordered the same way left/right
SPLIT_HOLD_S = 1.5   # formation must hold this long
KICKOFF_MAX_S = 90   # longer split+still periods are stoppages (injuries); goal restarts incl. celebration ~30-75 s
KICKOFF_MIN_S = 3.5  # a real kickoff formation lasts several seconds
MIN_PER_TEAM = 3
# uncalibrated: teams split left/right (side camera). Top/bottom (behind a goal) is off: on low amateur side cameras
# far vs near players (and coaches by the camera) split top/bottom in open play -> false goals (Eltham, Sands);
# broadcast footage is normally calibrated and uses pitch metres instead.
IMAGE_AXES = ["x"]
STILL = 0.5          # "still" = below this fraction of the match's median player speed (waiting for the whistle)
SHOT_SPEED_H = 6.0   # ball speed after the kick, in player-heights per second, camera pan removed
SHOT_WINDOW_S = 0.6
SAME_ATTACK_S = 10.0    # strikes this close together by one team are one attack (rebounds aside)
AIM_DEG = 25         # ball direction must point at a goal mouth within this angle
GOAL_SCORE = 0.35
GOAL_MIN_W_H = 1.5   # target goal must look full-size next to the shooter (training goals far away are tiny)...
GOAL_MAX_DIST_W = 3.5  # ...and the ball within this many goal-widths of it (~25 m: realistic shooting range)


def motion(df):
    """Per-frame median player speed in player-heights/s with the camera pan (median displacement) removed."""
    p = df[df.kind == "player"][["frame", "t", "id", "x", "y", "y0", "y1"]].sort_values(["id", "frame"])
    g = p.groupby("id")
    p = p.assign(dx=g.x.diff(), dy=g.y.diff(), dt=g.t.diff(), h=p.y1 - p.y0).dropna()
    p = p[p.dt > 0]
    pan = p.groupby("frame")[["dx", "dy"]].transform("median")
    p["v"] = np.hypot(p.dx - pan.dx, p.dy - pan.dy) / p.h / p.dt
    return p.groupby("frame").agg(t=("t", "first"), v=("v", "median")).set_index("t").v


def kickoffs(df, cands=None):
    """Teams split into their own halves AND everyone standing still (waiting for the whistle). cands: the detector's
    raw ball candidates (t, px, py), for the ball resting on the centre spot (ball_on_spot)."""
    p = df[(df.kind == "player") & (df.team >= 0) & ~df.keeper]
    # pitch length when calibrated; otherwise either image axis (side cameras split teams left/right,
    # cameras behind a goal split them top/bottom)
    axes = ["px"] if "px" in p and p.px.notna().any() else IMAGE_AXES
    rows = []
    for fr, g in p.groupby("frame"):
        if axes == ["px"]:   # in metres: each team's median clearly on its own side of the halfway line
            med = g.groupby("team").px.median()
            if len(med) == 2 and (g.team.value_counts() >= MIN_PER_TEAM).all():
                rows.append((g.t.iloc[0], 1.0 if min(med) < P.L / 2 - HALF_MARGIN_M and max(med) > P.L / 2 + HALF_MARGIN_M else 0.5))
            continue
        best = 0.0
        for ax in axes:
            a, b = g[g.team == 0][ax].dropna().values, g[g.team == 1][ax].dropna().values
            if len(a) < MIN_PER_TEAM or len(b) < MIN_PER_TEAM:
                continue
            left = (a[:, None] < b[None, :]).mean()
            best = max(best, left, 1 - left)
        if best:
            rows.append((g.t.iloc[0], best))
    s = pd.DataFrame(rows, columns=["t", "sep"]).set_index("t")
    if s.empty:
        return []
    s["sep"] = s.sep.rolling(15, center=True, min_periods=5).median()
    m = motion(df).rolling(30, center=True, min_periods=10).median()
    m_min = m.rolling(240, center=True, min_periods=1).min()  # players settle up to ~8 s before the formation is complete
    s["still"] = m_min.reindex(s.index, method="nearest")
    s = s[(s.sep >= SPLIT) & (s.still <= STILL * m.median())].reset_index()
    eps = s.assign(g=(s.t.diff() > 3.0).cumsum()).groupby("g").t.agg(["min", "max"])
    eps = eps[eps["max"] - eps["min"] >= SPLIT_HOLD_S]
    # merge pieces of one restart; a "kickoff" that lasts too long is a stoppage (injury, VAR), not a kickoff
    merged = []
    for _, r in eps.iterrows():
        if merged and r["min"] - merged[-1]["t1"] <= 30:
            merged[-1]["t1"] = r["max"]
        else:
            merged.append(dict(t0=r["min"], t1=r["max"]))
    out = [k for k in merged if KICKOFF_MIN_S <= k["t1"] - k["t0"] <= KICKOFF_MAX_S]
    if "px" in df and df.px.notna().any():
        out = [k for k in out if at_centre(k, df) is not False]
        out += [k for k in ball_on_spot(df, cands) if not any(abs(k["t1"] - o["t1"]) <= 30 for o in out)]
    return sorted(out, key=lambda k: k["t0"])


CENTRE_SPOT_M = 6.0   # ball this close to the centre spot just before play restarts
CENTRE_FAR_M = 25.0   # the restart window also catches play after the kick: real kickoffs had the ball 9-19 m out
HALF_MARGIN_M = 2.0   # ...or each team's median position at least this far into its own half


def at_centre(k, df):
    """With pitch coordinates: is this restart really from the centre spot? None if we can't tell."""
    from .pitch import L, W
    b = df[(df.t >= k["t1"] - 4) & (df.t <= k["t1"] + 1) & df.px.notna() & (df.kind == "ball")]
    if len(b) >= 5:
        d = np.hypot(b.px.median() - L / 2, b.py.median() - W / 2)
        if d < CENTRE_SPOT_M:
            return True
        if d > CENTRE_FAR_M:   # ball clearly elsewhere: a throw-in or free kick with the teams split (Rangers 14:08)
            return False
    p = df[(df.t >= max(k["t0"], k["t1"] - 15)) & (df.t <= k["t1"]) & df.px.notna() & (df.kind == "player") & (df.team >= 0)]
    if p.team.nunique() < 2 or len(p) < 20:
        return None
    med = p.groupby("team").px.median()
    return bool(min(med) < L / 2 - HALF_MARGIN_M and max(med) > L / 2 + HALF_MARGIN_M)


SPOT_BALL_M = 3.0      # a ball resting this close to the centre spot...
SPOT_BALL_S = 0.4      # ...for this long (pieces up to 5 s apart joined)... (was 2 s: on the two-lens half the
                       # kicker hid the ball on the spot, seen only 0.4-0.5 s before the 26:05 and 36:53 kickoffs)
SPOT_LOOKBACK_S = 45.0  # such a kickoff names a goal only if the ball was in a goal this soon before (real: 10-30 s;
                        # Spain-France 35:42 had a slow midfield ball on the spot 72 s after a near miss)
SPOT_SPLIT_M = 8.0     # ...with the two teams' medians this far apart along the pitch = a kickoff, even if players
                       # never stood still (youth teams walk back): found Rangers' 5:12 goal, missed by the formation test


SPOT_OWN_SHARE = 0.45  # ...and at least this share of each team's outfield players in its own half (real kickoffs:
                       # 0.54+; a ball rolling over the spot in open play: 0.25, 0.40 on the two-lens match)


def ball_on_spot(df, cands=None):
    """Kickoffs seen from the ball: it rests on the centre spot while the teams stand in opposite halves. cands: raw
    ball candidates count too: the ball path can leave a resting ball for a stray candidate elsewhere (full-res
    two-lens clip: path on the spot 0.3 s of the 2:58 kickoff, the detector's candidates 177-186 s)."""
    from .pitch import L, W
    b = real_balls(df)[["t", "px", "py"]]
    if cands is not None and len(cands):
        b = pd.concat([b, cands[["t", "px", "py"]]], ignore_index=True)
    b = b.dropna().sort_values("t")
    b = b[np.hypot(b.px - L / 2, b.py - W / 2) < SPOT_BALL_M]
    p = df[(df.kind == "player") & (df.team >= 0) & ~df.keeper & df.px.notna()]
    sides = own_goals(df) if len(b) else None
    out = []
    for _, e in b.groupby((b.t.diff() > 5.0).cumsum()):
        t0, t1 = e.t.min(), e.t.max()
        g = p[(p.t >= t0 - 1) & (p.t <= t1)]
        med = g.groupby("team").px.median()
        own = sides(t0)
        share = [((g[g.team == tm].px < L / 2) == (own.get(tm, 0.0) < L / 2)).mean() for tm in (0, 1)]
        if (t1 - t0 >= SPOT_BALL_S and len(med) == 2 and abs(med.iloc[0] - med.iloc[1]) >= SPOT_SPLIT_M
                and min(share) >= SPOT_OWN_SHARE):
            out.append(dict(t0=float(t0), t1=float(t1), lookback=SPOT_LOOKBACK_S, share=float(min(share))))
    return out


GOAL_MOUTH_M = 2.0  # ball within this distance of a goal line, between the posts = in (or at) the goal
ACTIVE_Q = 0.75     # "intense play" = player movement above this quantile of the match
GOAL_LOOKBACK_S = 150
KICK_SPOT_M = 10.0     # kickoff touch is within this distance of the centre spot
RESTART_SLACK_S = 1.0  # kickoff end is found from smoothed motion, so play may resume this much before it
ATTACK_S = 30       # the scoring team's attack: longest same-team run of touches in this window before the goal


BOX_SHARE = 0.75       # a kickoff from the spot this clean (share of each team in its own half; false restarts: 0.66 at
                       # most on the test matches) is a goal even if the ball was never seen in the goal mouth, when it
                       # was seen in the goal area before (ground 2: the far goal ~60 m away at the lens edge, ball 2 px)
GOAL_LINE_M = 2.0      # a ball this close to a goal line is in that goal's mouth whatever the ball path did
GOAL_VISIT_GAP_S = 1.0  # ball out of the goal mouth this long = a new visit; the goal is the start of the last visit
                        # (was 5 s: the visit then began at the shot before, Sunday/Rangers goals 6-7 s early)
JUMP_M = 25.0       # the ball path moved this far in one step into the goal mouth: it switched to another object


def _jumped_in(b, episode):
    """True when the ball path reaches the goal mouth by jumping from far away (e.g. onto a spare ball by the goal
    line while the real ball is being carried back for the kickoff)."""
    q = episode.iloc[0]
    prev = b[(b.t < q.t) & (b.t >= q.t - 1.0)]
    return bool(len(prev)) and float(np.hypot(q.px - prev.px.iloc[-1], q.py - prev.py.iloc[-1])) > JUMP_M


def in_goal_mouth(b, cam_C=None):
    """Ball rows in (or at) a goal. A ball in the air or up in the net lands on the grass behind the goal, away from
    the camera: with the camera position known, test where the camera->ball line crosses the goal line instead."""
    from .pitch import L, W
    half = P.MARK["goal_w"] / 2 + 1.0
    near = (b.px < GOAL_MOUTH_M) | (b.px > L - GOAL_MOUTH_M)
    flat = (b.py - W / 2).abs() < half
    if cam_C is None:
        return near & flat
    cx, cy = cam_C[0], cam_C[1]
    gx = np.where(b.px < L / 2, 0.0, L)
    y_cross = cy + (b.py - cy) * (gx - cx) / (b.px - cx)
    behind = (b.px < 0) | (b.px > L)   # only a ball past the line can be up in the net
    return near & (flat | (behind & (np.abs(y_cross - W / 2) < half)))   # either: the far end of a fit can be a metre off


def goals(kicks, segs, df, cam_C=None):
    """A kickoff after open play means a goal. The goal is when intense play last stopped before the kickoff
    (celebration and walk-back are calm); the scoring team is the one with the longest unbroken run of
    touches in the 30 s before that (its attack — robust to a defender's deflection being the last touch)."""
    m = motion(df).rolling(30, center=True, min_periods=10).median()
    active = m[m > m.quantile(ACTIVE_Q)]
    pitch = df is not None and "px" in df and df.px.notna().any()
    if pitch:
        from .pitch import L, W
        b = real_balls(df).sort_values("t")
        in_goal = b[in_goal_mouth(b, cam_C)]
        in_box = b[((b.px < P.MARK["gbox_d"]) | (b.px > L - P.MARK["gbox_d"])) & ((b.py - W / 2).abs() < P.MARK["gbox_w"] / 2)]
        sides = own_goals(df)
    out = []
    for k in kicks:
        look = k.get("lookback", GOAL_LOOKBACK_S)
        a = active.loc[k["t0"] - look:k["t0"] - 3]
        if a.empty and not pitch:   # with a pitch the ball in a goal decides (ground 2: a slow far-goal scramble)
            continue
        t_goal = a.index.max() if len(a) else None
        goal_side = None
        if pitch:   # a goal puts the ball in a goal mouth: no ball in a goal -> a stoppage, not a goal
            after = out[-1]["restart_t"] if out else -np.inf   # ...after the last goal's restart (a long stoppage then
            g = in_goal[(in_goal.t >= max(k["t0"] - look, after)) & (in_goal.t <= k["t0"])]   # found that goal again)
            boxed = g.empty and k.get("share", 0) >= BOX_SHARE
            if boxed:
                g = in_box[(in_box.t >= max(k["t0"] - look, after)) & (in_box.t <= k["t0"])]
            if g.empty:
                continue
            ep_id = (g.t.diff().fillna(0) > GOAL_VISIT_GAP_S).cumsum()
            eps = [e for _, e in g.groupby(ep_id)]
            # the last visit before the kickoff (earlier ones can be near-misses), skipping visits the path jumped
            # into (a spare ball by the goal line picked up while the real ball is out of view)
            real = [e for e in eps if not _jumped_in(b, e)]
            # only jumped-in visits: something else ball-like, unless the ball sits on the goal line itself (a ball
            # 5-10 m behind the net during a substitution "scored" on the two-lens match)
            line = [e for e in eps if boxed or (np.minimum(e.px.abs(), (e.px - L).abs()) <= GOAL_LINE_M).any()]
            if not real and not line:
                continue
            episode = (real or line)[-1]
            t_goal = float(episode.t.iloc[0])
            goal_side = 0.0 if episode.px.median() < L / 2 else L
        w = [s for s in segs if t_goal - ATTACK_S <= s["t1"] <= t_goal + 2]
        if not w and goal_side is None:  # no play before: opening kickoff / half start
            continue
        runs = []
        for s in w:
            if runs and s["team"] == runs[-1][-1]["team"]:
                runs[-1].append(s)
            else:
                runs.append([s])
        team = max(runs, key=len)[-1]["team"] if runs else None   # longest run; ties -> earliest
        # the team that conceded kicks off: the first touch when play resumes names the scorer's opponent
        # with pitch coords: the kickoff touch is the first one on the centre spot
        spot = [s for s in segs if k["t1"] - 3 <= s["t0"] <= k["t1"] + 8
                and np.hypot(s.get("mx0", np.nan) - P.L / 2, s.get("my0", np.nan) - P.W / 2) < KICK_SPOT_M]
        restart = spot or [s for s in segs if k["t1"] - RESTART_SLACK_S <= s["t0"] <= k["t1"] + 15]
        if restart:
            team = 1 - restart[0]["team"]
        if goal_side is not None:   # the team attacking the goal the ball went into scored
            own = sides(t_goal)
            team = next((tm for tm, gx in own.items() if gx != goal_side), team)
        if team is None:
            continue
        scorer = next((r[-1]["id"] for r in reversed(runs) if r[-1]["team"] == team), None)
        out.append(dict(t=float(t_goal), kickoff_t=k["t0"], restart_t=k["t1"], team=team, player=scorer))
    return out


def shot_candidates(df, segs):
    """Touches followed by a fast ball, with the camera pan (median player motion) subtracted."""
    balls = df[df.kind == "ball"].drop_duplicates("frame").set_index("t").sort_index()
    players = df[df.kind == "player"]
    cands = []
    for s in segs:
        if s.get("keeper"):  # goal kicks / clearances, not shots
            continue
        w = balls.loc[s["t1"]:s["t1"] + SHOT_WINDOW_S]
        if len(w) < 3:
            continue
        # the ball must leave the shooter's feet...
        if np.hypot(w.iloc[0].x - s["x1"], w.iloc[0].y1 - s["y1"]) > s["h"]:
            continue
        # ...and travel in a consistent line: a detector jump to a false ball looks like a huge kick
        steps = np.diff(w[["x", "y"]].values, axis=0)
        total = steps.sum(0)
        cos = steps @ total / (np.linalg.norm(steps, axis=1) * np.linalg.norm(total) + 1e-9)
        if (cos < 0.7).any() or np.linalg.norm(steps, axis=1).max() > 0.6 * np.linalg.norm(total) + s["h"] * 0.5:
            continue
        t0, t1 = w.index[0], w.index[-1]
        # camera pan = median displacement of players seen at both ends of the window
        p0 = players[np.isclose(players.t, t0)].set_index("id")[["x", "y"]]
        p1 = players[np.isclose(players.t, t1)].set_index("id")[["x", "y"]]
        both = p0.index.intersection(p1.index)
        pan = (p1.loc[both] - p0.loc[both]).median().values if len(both) >= 3 else np.zeros(2)
        v = (w.iloc[-1][["x", "y"]].values - w.iloc[0][["x", "y"]].values - pan) / max(t1 - t0, 1e-6)
        speed = np.hypot(*v) / s["h"]
        if speed >= SHOT_SPEED_H:
            frame = int(w.iloc[0]["frame"])
            cands.append(dict(seg=s, t=t0, frame=frame, bx=w.iloc[0].x, by=w.iloc[0].y, vx=v[0], vy=v[1], speed=speed))
    return cands


class GoalFinder:
    def __init__(self):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        name = "google/owlv2-base-patch16-ensemble"
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.proc = Owlv2Processor.from_pretrained(name)
        self.model = Owlv2ForObjectDetection.from_pretrained(name).to(self.dev).eval()

    def __call__(self, rgb):
        inp = self.proc(text=[["a soccer goal"]], images=rgb, return_tensors="pt").to(self.dev)
        with self.torch.no_grad():
            out = self.model(**inp)
        size = max(rgb.shape[:2])  # OWLv2 pads to a square
        r = self.proc.post_process_grounded_object_detection(out, threshold=GOAL_SCORE, target_sizes=[(size, size)])[0]
        return r["boxes"].float().cpu().numpy()


def shots(video, df, segs, goal_list):
    out = _aimed_shots(video, df, segs, goal_list)
    # one shot per attack: same team within a few seconds → keep the goal, else the hardest strike
    attacks = []
    for x in sorted(out, key=lambda x: x["t"]):
        if attacks and attacks[-1][-1]["team"] == x["team"] and x["t"] - attacks[-1][-1]["t"] <= SAME_ATTACK_S:
            attacks[-1].append(x)
        else:
            attacks.append([x])
    out = [max(a, key=lambda x: (x["outcome"] == "goal", x["speed"] or 0)) for a in attacks]
    # every goal is a shot on target, even if the kick itself was missed (ball blurred or off screen)
    for g in goal_list:
        if any(x["outcome"] == "goal" and abs(x["t"] - g["t"]) < 1 for x in out):
            continue
        last = [s for s in segs if s["id"] == g["player"] and s["t1"] <= g["t"] + 1]
        u, v = (last[-1]["x1"], last[-1]["y1"]) if last else (np.nan, np.nan)
        out.append(dict(t=g["t"], team=g["team"], player=g["player"], speed=None, outcome="goal", u=u, v=v))
    return sorted(out, key=lambda x: x["t"])


def _aimed_shots(video, df, segs, goal_list):
    import cv2
    cands = shot_candidates(df, segs)
    if not cands:
        return []
    finder = GoalFinder()
    cap = cv2.VideoCapture(str(video))
    out = []
    for c in cands:
        cap.set(cv2.CAP_PROP_POS_FRAMES, c["frame"])
        ok, f = cap.read()
        if not ok:
            continue
        boxes = finder(f[:, :, ::-1].copy())
        aim = None
        for x0, y0, x1, y1 in boxes:
            gx, gy = (x0 + x1) / 2, (y0 + y1) / 2
            gw = x1 - x0
            if gw < GOAL_MIN_W_H * c["seg"]["h"] or np.hypot(gx - c["bx"], gy - c["by"]) > GOAL_MAX_DIST_W * gw:
                continue
            ang = np.degrees(np.arccos(np.clip(np.dot([c["vx"], c["vy"]], [gx - c["bx"], gy - c["by"]]) /
                                               (np.hypot(c["vx"], c["vy"]) * np.hypot(gx - c["bx"], gy - c["by"]) + 1e-9), -1, 1)))
            if ang <= AIM_DEG:
                aim = (x0, y0, x1, y1)
                break
        if aim is None:
            continue
        s = c["seg"]
        nxt = next((n for n in segs if n["t0"] > s["t1"]), None)
        scored = any(g["team"] == s["team"] and abs(g["t"] - s["t1"]) < 1 for g in goal_list)
        if scored:
            outcome = "goal"
        elif nxt is not None and nxt["team"] != s["team"] and nxt.get("keeper") and nxt["t0"] - s["t1"] < 3:
            outcome = "saved"
        elif nxt is not None and nxt["team"] != s["team"] and nxt["t0"] - s["t1"] < 1.0:
            outcome = "blocked"
        else:
            outcome = "off target / unclear"
        out.append(dict(t=s["t1"], team=s["team"], player=s["id"], speed=round(c["speed"], 1), outcome=outcome,
                        u=s["x1"], v=s["y1"]))
    cap.release()
    return out


SHOT_MIN_MS = 9.0        # a shot leaves the foot faster than this (m/s); slower = a pass or cross (12 missed real shots)...
SHOT_MAX_MS = 80.0       # ...and slower than this (faster = the ball path jumped)
SHOT_MAX_DIST_M = 25.0   # ...from within this distance of the goal the team attacks
SHOT_CENTRAL_M = 20.0    # ...not from out wide (that's a cross)
SHOT_WIDE_M = 15.0       # ...crossing the goal line within this distance of the goal centre (incl. misses)
SHOT_STOP_S = 1e9        # off: "a shot ends play within 6 s" dropped saves where play went on. With 9 m/s, user-reviewed
                         # Sunday 3 -> 5 of 11 real shots (no new false ones), Spain v France 3 -> 5 of 7 (13 -> 22 flagged)
GOAL_SHOT_S = 15.0       # a goal's strike is at most this long before play stops for the celebration


def real_balls(df):
    """Ball rows with pitch coordinates, minus frames where the path sat on a fixed ball-like object (ball.drop_decoys)."""
    m = (df.kind == "ball") & df.px.notna()
    if "decoy" in df:
        m &= ~df.decoy.astype("boolean").fillna(False).astype(bool)
    return df[m]


def own_goals(df, window_s=300):
    """Which goal each team defends, per time window: each team's shape sits on its own goal's side of the
    other team's (median x of its players, majority over the window). Returns t -> {team: goal x}."""
    from .pitch import L
    p = df[(df.kind == "player") & (df.team >= 0) & df.px.notna()]
    m = p.groupby(["frame", "team"]).px.median().unstack()
    t = p.groupby("frame").t.first().reindex(m.index)
    if m.shape[1] < 2:
        return lambda when: {}
    left0 = (m[0] < m[1]).groupby((t // window_s).astype(int)).mean()
    memo = {}   # called per frame by many stages: one lookup per window
    def at(when):
        k = int(when // window_s)
        if k not in memo:
            share = left0[k] if k in left0.index else left0.iloc[(np.abs(left0.index - k)).argmin()]
            memo[k] = {0: 0.0, 1: L} if share >= 0.5 else {0: L, 1: 0.0}
        return memo[k]
    return at


def shots_metres(df, segs, goal_list, cam_df, C):
    """Shots in pitch coordinates: the ball leaves a player's feet fast and heads for a goal mouth.
    Needs px, py on ball rows (pitch.add_pitch). Outcome from where the line crosses the goal line and who
    touches next."""
    from . import pitch as P
    from .pitch import L, W
    balls = real_balls(df).drop_duplicates("frame").set_index("t").sort_index()
    sides = own_goals(df)
    out = []
    for i, s in enumerate(segs):
        if s.get("keeper"):
            continue
        w = balls.loc[s["t1"]:s["t1"] + SHOT_WINDOW_S]
        if len(w) < 3:
            continue
        foot = P.to_metres([s["t1"]], [s["x1"]], [s["y1"]], cam_df, C)[0]
        if np.isnan(foot).any() or np.hypot(*(w[["px", "py"]].values[0] - foot)) > 3:
            continue
        tt = w.index.values - w.index.values[0]
        vx, vy = np.polyfit(tt, w.px.values, 1)[0], np.polyfit(tt, w.py.values, 1)[0]
        speed = np.hypot(vx, vy)
        if not SHOT_MIN_MS <= speed <= SHOT_MAX_MS or abs(vx) < 1e-3:
            continue
        gx = L if vx > 0 else 0.0
        own = sides(s["t1"]).get(s["team"])
        if own is not None and gx == own:
            continue   # towards its own goal: a back pass or clearance
        x0, y0 = w.px.values[0], w.py.values[0]
        if np.hypot(gx - x0, W / 2 - y0) > SHOT_MAX_DIST_M or abs(y0 - W / 2) > SHOT_CENTRAL_M:
            continue
        yc = y0 + vy * (gx - x0) / vx
        if abs(yc - W / 2) > SHOT_WIDE_M:
            continue
        nxt = segs[i + 1] if i + 1 < len(segs) else None
        if abs(yc - W / 2) > P.MARK["goal_w"] / 2 + 0.5:
            outcome = "off target"
        elif nxt is not None and nxt["team"] != s["team"] and nxt.get("keeper") and nxt["t0"] - s["t1"] < 3:
            outcome = "saved"
        elif nxt is not None and nxt["team"] != s["team"] and nxt["t0"] - s["t1"] < 1.0:
            outcome = "blocked"
        else:
            outcome = "on target / unclear"
        out.append(dict(t=s["t1"], team=s["team"], player=s["id"], speed=round(speed, 1), outcome=outcome,
                        u=s["x1"], v=s["y1"], x=x0, y=y0, end_y=round(yc, 1)))
    # one shot per attack: same team within a few seconds -> keep the goal, else the hardest strike
    keep = []
    for x in sorted(out, key=lambda x: x["t"]):
        if keep and keep[-1]["team"] == x["team"] and x["t"] - keep[-1]["t"] <= SAME_ATTACK_S:
            if (x["outcome"] == "goal", x["speed"]) > (keep[-1]["outcome"] == "goal", keep[-1]["speed"]):
                keep[-1] = x
        else:
            keep.append(x)
    from . import events as E
    starts = np.array(sorted(a for a, _ in E.dead_intervals(goal_list, df)))
    def stops_soon(t):
        nxt = starts[starts > t]
        return len(nxt) and nxt[0] - t <= SHOT_STOP_S
    keep = [x for x in keep if stops_soon(x["t"]) or any(g["team"] == x["team"] and -2 <= g["t"] - x["t"] <= GOAL_SHOT_S for g in goal_list)]
    if END_SHOTS:   # found from where the ball ends up instead (user-reviewed Sunday/Rangers: 7/17 -> 8/17 real, 7 -> 2 false)
        keep = end_shots(df, segs, E.dead_intervals(goal_list, df), sides, C)
    for g in goal_list:   # the goal time is when play stopped: the strike is the team's last shot before it
        before = [x for x in keep if x["team"] == g["team"] and -2 <= g["t"] - x["t"] <= GOAL_SHOT_S]
        if before:
            before[-1]["outcome"] = "goal"
            continue
        last = [s for s in segs if s["id"] == g["player"] and s["t1"] <= g["t"] + 1]
        strike = [s for s in segs if s["team"] == g["team"] and g["t"] - GOAL_STRIKE_S <= s["t1"] <= g["t"]]
        if GOAL_STRIKE_S and strike:   # the goal time is the ball reaching the goal: the shot is the last kick before
            last, t_shot, pid = strike, strike[-1]["t1"], strike[-1]["id"]
        else:
            t_shot, pid = g["t"], g["player"]
        u, v = (last[-1]["x1"], last[-1]["y1"]) if last else (np.nan, np.nan)
        xy = P.to_metres([t_shot], [u], [v], cam_df, C)[0] if last else (np.nan, np.nan)
        keep.append(dict(t=t_shot, team=g["team"], player=pid, speed=None, outcome="goal", u=u, v=v,
                         x=xy[0], y=xy[1], end_y=np.nan))
    if BLOCK_SHOTS:   # kicked at goal and stopped at once by an opponent: the ball never looks fast
        keep += [x for x in blocked_shots(segs, E.dead_intervals(goal_list, df), sides)
                 if not any(abs(x["t"] - k["t"]) < SHOT_TOL_DEDUPE_S for k in keep)]
    if TRAJ_SHOTS:   # strikes the touch-based finder missed (no clean touch at the kick): add if not already there
        keep += [x for x in trajectory_shots(df, segs, E.dead_intervals(goal_list, df), sides)
                 if not any(abs(x["t"] - k["t"]) < SHOT_TOL_DEDUPE_S for k in keep)]
    return sorted(keep, key=lambda x: x["t"])


TRAJ_SHOTS = True
TRAJ_S = 1.2           # the ball's path is followed this long...
TRAJ_RMS_M = 0.5       # ...and must be a straight line (rms off the fitted line)...
TRAJ_MIN_MS = 8.0      # ...this fast...
TRAJ_FROM_M = 30.0     # ...starting within this distance of the goal...
# ...ending inside the penalty box (P.MARK box_d / box_w)...
TRAJ_AIM_M = 7.0       # ...on a line that crosses the goal line this close to the goal centre
TRAJ_TOUCH_S = 3.0     # the attacking team touched the ball last, at most this long before
SHOT_TOL_DEDUPE_S = 3.0
GOAL_STRIKE_S = 6.0       # a goal's shot is the scoring team's last touch this long before the ball reached the goal
BLOCK_SHOTS = False   # with END_SHOTS its kicker->blocker lines added only false shots (Sunday/Rangers: 0 real, 4 false)
BLOCK_GAP_S = 0.5         # an opponent touches the ball this soon after the kick...
BLOCK_FROM_M = 20.0       # ...kicked from within this distance of the goal...
BLOCK_AIM_M = 3.0         # ...on a line (kicker -> blocker) that crosses the goal line this close to the goal centre


def trajectory_shots(df, segs, dead, sides):
    """Shots from the ball path alone: right after the attacking team had the ball, it travels fast in a straight
    line towards the other goal and into the box. Catches strikes where the kick itself was not seen as a touch.
    On the benchmark: Brazil v Korea 5/14 -> 7/14 real shots found (6 -> 9 flagged), Spain v France unchanged."""
    from .pitch import L, W
    b = real_balls(df).drop_duplicates("frame").sort_values("t")
    t, x, y = b.t.values, b.px.values, b.py.values
    dead = np.array(dead, float).reshape(-1, 2)
    seg_t1 = np.array([s["t1"] for s in segs])
    out = []
    for i in range(len(t)):
        if out and out[-1]["t"] + SAME_ATTACK_S >= t[i]:
            continue   # one per attack
        j = np.searchsorted(t, t[i] + TRAJ_S, side="right")
        if j - i < 4 or ((dead[:, 0] <= t[i]) & (t[i] <= dead[:, 1])).any():
            continue
        tt, xx, yy = t[i:j] - t[i], x[i:j], y[i:j]
        if np.diff(tt).max() > 0.5:
            continue
        (vx, ax), (vy, ay) = np.polyfit(tt, xx, 1), np.polyfit(tt, yy, 1)
        if abs(vx) < 1 or np.hypot(vx, vy) < TRAJ_MIN_MS:
            continue
        if np.sqrt(np.mean((xx - (vx * tt + ax)) ** 2 + (yy - (vy * tt + ay)) ** 2)) > TRAJ_RMS_M:
            continue
        gx = L if vx > 0 else 0.0
        d0, dl = np.hypot(gx - x[i], W / 2 - y[i]), abs(gx - xx[-1])
        yc = ay + vy * (gx - ax) / vx
        if d0 > TRAJ_FROM_M or dl > P.MARK["box_d"] or abs(yy[-1] - W / 2) > P.MARK["box_w"] / 2 or d0 - dl < 4 or abs(yc - W / 2) > TRAJ_AIM_M:
            continue
        att = [k for k, g in sides(t[i]).items() if g != gx]
        k = np.searchsorted(seg_t1, t[i], side="right") - 1
        if not att or k < 0 or t[i] - seg_t1[k] >= TRAJ_TOUCH_S or segs[k]["team"] != att[0]:
            continue
        s = segs[k]
        out.append(dict(t=float(t[i]), team=att[0], player=s["id"], speed=round(float(np.hypot(vx, vy)), 1),
                        outcome="off target" if abs(yc - W / 2) > P.MARK["goal_w"] / 2 + 0.5 else "on target / unclear",
                        u=s["x1"], v=s["y1"], x=float(x[i]), y=float(y[i]), end_y=round(float(yc), 1)))
    return out


# Expected goals from shot distance and goal-mouth angle: logistic fit on 2,694 non-penalty shots from StatsBomb open
# data (Euro 2024 + World Cup 2022, the two benchmark matches excluded). Cross-validated AUC 0.74 (StatsBomb's own
# xG, which also knows body part, defenders and situation: 0.81); average xG = goal rate.
XG_COEF = (-1.7876, -0.0852, 1.153)   # intercept, per metre of distance, per radian of angle


def xg(x, y, goal_x):
    """xG of a shot from (x, y) metres at the goal on the line x = goal_x."""
    from .pitch import W
    dx, dy = np.abs(goal_x - np.asarray(x, float)), np.asarray(y, float) - W / 2
    g = P.MARK["goal_w"]
    ang = np.arctan2(g * dx, dx ** 2 + dy ** 2 - g ** 2 / 4)
    ang = np.where(ang < 0, ang + np.pi, ang)
    b0, b1, b2 = XG_COEF
    return 1 / (1 + np.exp(-(b0 + b1 * np.hypot(dx, dy) + b2 * ang)))


def blocked_shots(segs, dead, sides):
    """Shots stopped at once: an attacker's touch within range of goal, then an opponent touches the ball within
    BLOCK_GAP_S, nearer the goal and on a line from the kicker that points at the goal (passes into the box aim
    across it). The other team's keeper touching it = saved, anyone else = blocked."""
    from .pitch import L, W
    dead = np.array(dead, float).reshape(-1, 2)
    out = []
    for a, b in zip(segs, segs[1:]):
        if a.get("keeper") or b["team"] == a["team"] or a["team"] < 0 or b["t0"] - a["t1"] > BLOCK_GAP_S:
            continue
        if ((dead[:, 0] <= a["t1"]) & (a["t1"] <= dead[:, 1])).any():
            continue
        if out and out[-1]["team"] == a["team"] and a["t1"] - out[-1]["t"] <= SAME_ATTACK_S:
            continue
        x0, y0, x1, y1 = a.get("mx1", np.nan), a.get("my1", np.nan), b.get("mx0", np.nan), b.get("my0", np.nan)
        own = sides(a["t1"]).get(a["team"])
        if np.isnan([x0, y0, x1, y1]).any() or own is None:
            continue
        gx = L - own
        if np.hypot(gx - x0, W / 2 - y0) > BLOCK_FROM_M or abs(gx - x1) >= abs(gx - x0) - 1 or abs(x1 - x0) < 0.5:
            continue
        yc = y0 + (y1 - y0) * (gx - x0) / (x1 - x0)
        if abs(yc - W / 2) > BLOCK_AIM_M:
            continue
        out.append(dict(t=float(a["t1"]), team=a["team"], player=a["id"], speed=None,
                        outcome="saved" if b.get("keeper") else "blocked", u=a["x1"], v=a["y1"], x=float(x0), y=float(y0),
                        end_y=round(float(yc), 1)))
    return out


END_SHOTS = True
END_WIDE_M = 12.0     # a shot ends at the goal line within this distance of the goal centre (in, saved, wide, over)...
END_BACK_S = 2.5      # ...(keeper touches as ends: 8 of 9 false on Sunday/Rangers); the strike is the attacking team's last touch this long before
END_FROM_M = 30.0     # ...from within this distance of the goal...
END_CENTRAL_M = 20.0  # ...not from out wide (that's a cross)
END_FROM_ON_M, END_CENTRAL_ON_M = 35.0, 30.0   # ...looser for balls arriving between the posts (Sunday 6:06 tight-angle save: +1 real, +1 false)
END_CLOSER_M = 2.0    # ...and the ball got this much nearer the goal on the way
END_MIN_DT_S = 0.1     # kick -> goal line at least this long...
END_MIN_MS = 10.0      # ...closing on the goal at least this fast (and below SHOT_MAX_MS)
END_REACH = True       # ...ignoring touches far upfield of the kick (see end_shots)
END_REACH_M = 5.0
END_KEEPER_MS = 5.0    # ...or this fast when the defending keeper plays it there (a parry slows the ball before the line)
END_SAME_ATTACK_S = 5.0  # a second arrival by the same team this soon is the same attack (user-reviewed: 3 false of 3)
END_ENTRY_GAP_S = 0.3  # ball out of the goal-line zone this long, then back = a new arrival
END_LATE_S = 0.3      # opponent "touches" this close before the end are the ball arriving at the keeper/defender


def end_shots(df, segs, dead, sides, cam_C=None):
    """Shots found from where they end, then traced back to the kick: the ball reaches the goal line near the goal
    (in, wide, over: balls in the air judged along the camera ray) or the defending keeper, and the attacking team
    kicked it there within END_BACK_S with no opponent touching it on the way. The end is easier to see than the kick:
    in a crowded box the touches flip team and the ball's first frames in the air give the wrong speed."""
    from .pitch import L, W
    b = real_balls(df).drop_duplicates("frame").sort_values("t")
    dead = np.array(dead, float).reshape(-1, 2)
    is_dead = lambda t: ((dead[:, 0] <= t) & (t <= dead[:, 1])).any()
    wide = (b.px < GOAL_MOUTH_M) | (b.px > L - GOAL_MOUTH_M)
    if cam_C is not None:   # where the camera->ball line meets the goal line (a ball in the air lands behind it)
        gx = np.where(b.px < L / 2, 0.0, L)
        yc = np.where((b.px < 0) | (b.px > L), cam_C[1] + (b.py - cam_C[1]) * (gx - cam_C[0]) / (b.px - cam_C[0]), b.py)
    else:
        yc = b.py.values
    line = b[wide.values & (np.abs(yc - W / 2) < END_WIDE_M)].assign(yc=yc[(wide & (np.abs(yc - W / 2) < END_WIDE_M)).values])
    entry = line.t.diff().fillna(1.0).values > END_ENTRY_GAP_S   # every arrival: one long visit can hold a rebound shot
    ends = [(float(r.t), 0.0 if r.px < L / 2 else L, float(r.yc), "line") for r in line[entry].itertuples()]
    out = []
    for te, goal, y_end, how in sorted(ends):
        if goal is None:
            continue
        att = [tm for tm, g in sides(te).items() if g != goal]
        if not att:
            continue
        to_goal = lambda o, k="mx1": np.hypot(goal - o.get(k, np.nan), W / 2 - o.get(k.replace("x", "y"), np.nan))
        mine = [s for s in segs if te - END_BACK_S <= s["t1"] <= te and s["team"] == att[0] and not s.get("keeper")]
        if END_REACH:   # touches further from this goal than any shot are the ball path on something else for a moment
            mine = [s for s in mine if to_goal(s) <= END_FROM_ON_M]
        if not mine:
            continue
        s = mine[-1]
        # an opponent played it on the way (a clearance, a pass): touches just before the end are noise, and so are
        # "touches" further from the goal than the kick (the path briefly on a boot or head upfield)
        if is_dead(s["t1"]) or any(o["team"] != att[0] and s["t1"] < o["t0"] < te - END_LATE_S
                                   and not (END_REACH and to_goal(o, "mx0") > to_goal(s) + END_REACH_M)
                                   for o in segs if not o.get("keeper")):
            continue
        x0, y0 = s.get("mx1", np.nan), s.get("my1", np.nan)
        if np.isnan([x0, y0]).any():
            continue
        d0 = np.hypot(goal - x0, W / 2 - y0)
        w = b[(b.t >= te - 0.3) & (b.t <= te)]
        d1 = np.hypot(goal - w.px.median(), W / 2 - w.py.median()) if len(w) else 0.0
        on = abs(y_end - W / 2) < P.MARK["goal_w"] / 2 + 0.5
        far, wide_kick = (END_FROM_ON_M, END_CENTRAL_ON_M) if on else (END_FROM_M, END_CENTRAL_M)
        if d0 > far or abs(y0 - W / 2) > wide_kick or d0 - d1 < END_CLOSER_M:
            continue
        keeper = any(o.get("keeper") and o["team"] != att[0] and te - END_LATE_S <= o["t0"] <= te + 1.0 for o in segs)
        dt, closing = te - s["t1"], (d0 - d1) / max(te - s["t1"], 1e-3)
        if dt < END_MIN_DT_S or not (END_KEEPER_MS if keeper else END_MIN_MS) <= closing <= SHOT_MAX_MS:
            continue   # arrived at once or impossibly fast: the "kick" was someone else's touch; slow: a roll, not a shot
        if out and out[-1]["team"] == att[0] and s["t1"] - out[-1]["t"] < END_SAME_ATTACK_S:
            continue
        out.append(dict(t=float(s["t1"]), team=att[0], player=s["id"], speed=round(float(closing), 1),
                        outcome="saved" if keeper else ("on target / unclear" if on else "off target"),
                        u=s["x1"], v=s["y1"], x=float(x0), y=float(y0), end_y=None if np.isnan(y_end) else round(y_end, 1)))
    return out
