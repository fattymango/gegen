"""Synthetic check: A1 -> A2 -> A3 (passes) -> B1 (turnover) -> B2 -> B3. Each team needs 3 touches in a row to have possession."""
import pandas as pd

from gegen import events as E


def rows():
    out = []
    players = {1: (0, 100), 2: (0, 400), 3: (0, 700), 4: (1, 1000), 5: (1, 1300), 6: (1, 1600)}  # id: (team, x)
    holder_by_frame = {f: pid for i, pid in enumerate(players) for f in range(12 * i, 12 * i + 10)}
    for f in range(72):
        for pid, (team, x) in players.items():
            out.append(dict(frame=f, t=f / 10, kind="player", id=pid, team=team, x=x, y=500, x0=x - 20, y0=400, x1=x + 20, y1=500))
        if f in holder_by_frame:
            x = players[holder_by_frame[f]][1]
            out.append(dict(frame=f, t=f / 10, kind="ball", id=-1, team=-1, x=x, y=495, x0=x - 5, y0=490, x1=x + 5, y1=500))
    return pd.DataFrame(out)


def test_pass_then_turnover():
    segs = E.touches(rows())
    assert [s["id"] for s in segs] == [1, 2, 3, 4, 5, 6]
    ev = E.events(segs)
    assert list(ev.kind) == ["pass", "pass", "turnover", "pass", "pass"]
    assert (ev.frm.tolist(), ev.to.tolist()) == ([1, 2, 3, 4, 5], [2, 3, 4, 5, 6])
    assert [E.turnover_kind(m) for m in (1.0, 5.0, 20.0)] == ["tackle", "turnover", "interception"]
    poss = E.possession_timeline(segs, 7.2)
    assert set(poss.team) == {0, 1}




def test_goal_from_kickoff():
    import numpy as np
    from gegen import goals as G
    # fake motion: intense play until t=65, calm afterwards (celebration), kickoff at 100
    G_motion = G.motion
    t = np.arange(0, 110, 1 / 15)
    G.motion = lambda df: pd.Series(np.where(t < 65, 1.0 + t / 100, 0.1), index=t)
    try:
        seg = lambda t, team, pid: dict(id=pid, team=team, t0=t, t1=t + 0.3)
        segs = [seg(40, 0, 1)] + [seg(t, 1, 7) for t in range(45, 66, 4)] + [seg(64.5, 0, 3)]  # deflection by team 0 last
        goals = G.goals([dict(t0=100, t1=104)], segs, None)
        assert [g["team"] for g in goals] == [1] and abs(goals[0]["t"] - 65) < 0.2
        assert G.goals([dict(t0=2, t1=8)], segs, None) == []  # opening kickoff: no play before
    finally:
        G.motion = G_motion


if __name__ == "__main__":
    test_pass_then_turnover()
    test_goal_from_kickoff()
    print("ok")


def test_ball_jump_is_not_a_pass():
    from gegen import events as E
    seg = lambda pid, t, x: dict(id=pid, team=0, t0=t, t1=t + 0.5, n=5, x0=x, y0=0, x1=x, y1=0, h=10, keeper=False, kink=False)
    # player 1 → teleport 2000 px to player 9 for one frame → back to player 2 next to him
    segs = [seg(1, 0, 0), dict(seg(9, 0.6, 2000), t1=0.6), seg(2, 1.0, 50)]
    ev = E.events(segs)
    assert list(ev.kind) == ["pass"] and ev.iloc[0].to == 2


def test_split_by_kit():
    """A track that switches from team-0 colours to team-1 colours for longer than KIT_MIN_RUN gets a new id
    for the switched stretch; a short flicker does not."""
    import numpy as np
    centers = np.array([[50.0, 150.0, 150.0], [200.0, 128.0, 128.0]])   # dark red kit, white kit
    n = 3 * E.KIT_MIN_RUN
    lab = [centers[0]] * E.KIT_MIN_RUN + [centers[1]] * (2 * E.KIT_MIN_RUN)        # swap after a third
    flick = [centers[0]] * (n // 2) + [centers[1]] * 3 + [centers[0]] * (n - n // 2 - 3)   # 3-frame flicker
    df = pd.DataFrame([dict(frame=f, kind="player", id=i, L=c[0], A=c[1], B=c[2])
                       for i, cols in ((1, lab), (2, flick)) for f, c in enumerate(cols)])
    out = E.split_by_kit(df, centers)
    assert out[df.id == 1].id.nunique() == 2 and out[df.id == 1].id.iloc[0] == 1
    assert out[df.id == 2].id.nunique() == 1


def test_xg_shape():
    """Closer and more central shots are worth more; a 6-yard-box shot is a big chance, a 30 m shot is not."""
    from gegen import goals as G
    near, spot, far, wide = G.xg([100.0, 94.0, 75.0, 94.0], [34.0, 34.0, 34.0, 10.0], 105.0)
    assert near > spot > far and spot > wide
    assert near > 0.3 and far < 0.05
    assert abs(G.xg(5.0, 34.0, 0.0) - near) < 1e-9   # same shot at the other goal


def test_trajectory_shot():
    """Team 0 touches the ball, then it flies straight at the right-hand goal: one shot. Flying away from it: none."""
    import numpy as np
    import pandas as pd
    from gegen import goals as G
    t = np.arange(0, 2.0, 0.08)
    def balls(direction):
        x = 80 + direction * 15 * np.clip(t - 0.5, 0, None)   # still at the feet for 0.5 s, then 15 m/s
        return pd.DataFrame(dict(frame=np.arange(len(t)), t=t, kind="ball", px=x, py=34.0, decoy=False))
    segs = [dict(t0=0.0, t1=0.5, team=0, id=7, x1=0.0, y1=0.0)]
    sides = lambda when: {0: 0.0, 1: 105.0}   # team 0 defends x = 0, attacks x = 105
    shots = G.trajectory_shots(balls(+1), segs, [], sides)
    assert len(shots) == 1 and shots[0]["team"] == 0 and shots[0]["player"] == 7
    assert G.trajectory_shots(balls(-1), segs, [], sides) == []


def test_blocked_shot():
    """Attacker kicks from 15 m straight at goal and a defender touches it at once nearer the goal: blocked shot.
    Same kick going sideways (a pass across the box): not a shot."""
    from gegen import goals as G
    sides = lambda when: {0: 0.0, 1: 105.0}
    kick = dict(id=9, team=0, t0=0.0, t1=1.0, mx1=90.0, my1=34.0, x1=0, y1=0)
    at_goal = [kick, dict(id=4, team=1, t0=1.3, t1=1.5, mx0=95.0, my0=34.5, keeper=False)]
    across = [kick, dict(id=4, team=1, t0=1.3, t1=1.5, mx0=92.0, my0=44.0, keeper=False)]
    shots = G.blocked_shots(at_goal, [], sides)
    assert len(shots) == 1 and shots[0]["outcome"] == "blocked" and shots[0]["player"] == 9
    assert G.blocked_shots(across, [], sides) == []


def test_goal_visit_reached_by_a_jump_is_not_the_goal():
    from gegen.goals import _jumped_in
    path = pd.DataFrame(dict(t=[0.0, 0.1, 0.2, 0.3], px=[60.0, 61.0, 101.0, 104.5], py=[34.0] * 4))
    jump = pd.DataFrame(dict(t=[0.2], px=[104.5], py=[34.0]))        # 61 m -> goal line in one step
    assert _jumped_in(path.iloc[:2], jump)
    shot = pd.DataFrame(dict(t=[0.3], px=[104.5], py=[34.0]))        # 101 m -> goal line: a shot arriving
    assert not _jumped_in(path.iloc[:3], shot)


def test_kickoff_seen_from_the_ball():
    """Ball resting on the centre spot with the teams in opposite halves = a kickoff, even if nobody stood still.
    Ball on the spot with the teams mixed (play passing through midfield): not one."""
    import numpy as np
    from gegen import goals as G, pitch as P
    P.set_pitch(105, 68)
    t = np.arange(0, 3.0, 0.1)
    ball = [dict(frame=i, t=x, kind="ball", px=52.5, py=34.0, team=-1, keeper=False) for i, x in enumerate(t)]
    def players(gap):
        return [dict(frame=i, t=x, kind="player", px=52.5 + side * gap + k, py=20.0 + k, team=int(side > 0), keeper=False)
                for i, x in enumerate(t) for side in (-1, 1) for k in range(3)]
    split, mixed = pd.DataFrame(ball + players(10)), pd.DataFrame(ball + players(0))
    assert len(G.ball_on_spot(split)) == 1 and G.ball_on_spot(mixed) == []


def test_ball_up_in_the_net_counts_as_in_the_goal():
    """Seen from a camera on the far touchline, a ball high in the net lands on the grass behind the goal and off
    to the side; the camera->ball line still crosses the goal line between the posts."""
    from gegen import goals as G, pitch as P
    P.set_pitch(105, 68)
    C = (52.5, 90.0)
    b = pd.DataFrame(dict(px=[-10.0, -10.0], py=[20.0, 34.0]))   # in the net (projected), a ball wide of the post
    y_cross = C[1] + (20.0 - C[1]) * (0 - C[0]) / (-10.0 - C[0])
    assert abs(y_cross - 34) < 4                                   # sanity: the first one is behind the goal mouth
    assert list(G.in_goal_mouth(b, C)) == [True, True]
    assert list(G.in_goal_mouth(pd.DataFrame(dict(px=[-10.0], py=[60.0])), C)) == [False]


def test_shot_found_from_where_it_ends():
    """Team 0 kicks from 15 m and the ball reaches the goal line inside the posts: one shot, on target.
    The same kick but a defender plays it on the way: no shot. A roll that dribbles to the line: no shot."""
    import numpy as np
    from gegen import goals as G, pitch as P
    P.set_pitch(105, 68)
    sides = lambda when: {0: 0.0, 1: 105.0}   # team 0 attacks x = 105
    def balls(speed):
        t = np.arange(0, 3.0, 1 / 15)
        x = np.minimum(90 + speed * np.clip(t - 0.5, 0, None), 105.5)
        return pd.DataFrame(dict(frame=np.arange(len(t)), t=t, kind="ball", px=x, py=34.0, decoy=False))
    kick = dict(id=9, team=0, t0=0.0, t1=0.5, mx1=90.0, my1=34.0, x1=0, y1=0)
    shots = G.end_shots(balls(20.0), [kick], [], sides)
    assert len(shots) == 1 and shots[0]["player"] == 9 and shots[0]["outcome"] == "on target / unclear"
    cleared = [kick, dict(id=4, team=1, t0=0.7, t1=0.8, mx1=95.0, my1=34.0, x1=0, y1=0)]
    assert G.end_shots(balls(20.0), cleared, [], sides) == []
    assert G.end_shots(balls(6.0), [kick], [], sides) == []
