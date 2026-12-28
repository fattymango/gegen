"""Off-camera filling: a player gone for 20 s while his team moves upfield moves with it, and comes back to where he
reappears; seen frames keep their own positions; distance splits into seen and estimated."""
import numpy as np
import pandas as pd

from gegen import offcam as O


def test_gap_follows_team_and_meets_sightings():
    t = np.round(np.arange(0, 40, 0.5), 2)
    rows = []
    for k, tt in enumerate(t):
        shift = min(max(tt - 10, 0), 20)              # whole team walks 20 m upfield between t = 10 and 30
        for person, base in ((100, 30.0), (101, 40.0), (102, 50.0)):
            hidden = person == 100 and 10 <= tt < 30   # person 100 off camera for 20 s
            if not hidden:
                rows.append(dict(t=tt, frame=k, kind="player", person=person, team=1, role_frame=person - 100,
                                 px=base + shift, py=30.0))
    df = pd.DataFrame(rows)
    tl = O.timeline(df)
    me = tl[tl.person == 100].set_index("t")
    assert not me.seen[20.0] and me.seen[5.0]
    assert abs(me.px[20.0] - 40.0) < 4                # mid-gap: his usual spot behind the team, which moved +10 m
    assert abs(me.px[29.5] - 50.0) < 4                # just before he reappears at 50
    d = O.distances(tl).set_index("person")
    assert d.km_estimated[100] > 0.01 and d.km_estimated[101] == 0



def test_unassigned_visible_player_is_claimed_by_off_camera_teammate():
    t = np.round(np.arange(0, 40, 0.5), 2)
    rows = []
    for k, tt in enumerate(t):
        for person, base, pid in ((100, 30.0, 1), (101, 60.0, 2)):
            gone = person == 100 and 10 <= tt < 30
            rows.append(dict(t=tt, frame=k, kind="player", team=1, role_frame=0, px=base, py=30.0,
                             person=-1 if gone else person, id=3 if gone else pid))   # piece 3: identity missed him
    df = pd.DataFrame(rows)
    df2, tl = O.timeline_claimed(df)
    assert (df2[df2.id == 3].person == 100).all()
    me = tl[tl.person == 100].set_index("t")
    assert me.seen.all() and abs(me.px[20.0] - 30.0) < 0.5



def test_mapping_gap_inside_a_piece_is_bridged():
    df = pd.DataFrame(dict(t=[0.0, 1.0, 2.0, 3.0, 30.0], kind="player", id=7, person=100, team=1,
                           px=[10.0, np.nan, np.nan, 13.0, np.nan], py=30.0))
    b = O.bridge_mapping_gaps(df)
    assert np.allclose(b.px[:4], [10, 11, 12, 13]) and np.isnan(b.px[4])   # inside bridged, trailing gap left



def test_estimate_inside_the_picture_is_moved_out_of_view():
    from gegen import pitch as P
    cam = P.Camera([52.5, -30.0, 15.0])
    R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])        # looking straight across the pitch (+y), level
    import cv2
    tilt = cv2.Rodrigues(np.array([0.35, 0, 0]))[0] @ R          # tilted down onto the pitch
    rv = cv2.Rodrigues(tilt)[0].ravel()
    cam_df = pd.DataFrame(dict(t=[0.0, 10.0], rx=rv[0], ry=rv[1], rz=rv[2], f=1500.0, cost=0.0))
    t = np.arange(0, 5.01, 0.5)                                    # 5 s gap: long enough to be moved out of view
    tl = pd.concat([pd.DataFrame(dict(t=t, person=100, team=1, px=52.5, py=34.0, seen=False)),
                    pd.DataFrame(dict(t=t, person=101, team=1, px=52.5, py=34.0, seen=True))], ignore_index=True)
    uv, ok = cam.project(np.r_[rv, 1500.0], np.array([[52.5, 34.0]]))
    u, v = uv[:, 0], uv[:, 1]
    assert ok[0] and 0 < u[0] < 1920 and 0 < v[0] < 1080            # the set-up really sees the centre spot
    out = O.keep_out_of_view(tl, cam_df, np.array([52.5, -30.0, 15.0]))
    assert (out[out.person == 101].px == 52.5).all()               # seen positions untouched
    uv, ok = cam.project(np.r_[rv, 1500.0], out[(out.person == 100) & (out.t == 5.0)][["px", "py"]].values)
    u, v = uv[:, 0], uv[:, 1]
    assert not (ok[0] and 0.03 * 1920 < u[0] < 0.97 * 1920 and 0.03 * 1080 < v[0] < 0.97 * 1080)


def test_guess_in_plain_view_is_never_solid():
    import cv2
    rv = cv2.Rodrigues(cv2.Rodrigues(np.array([0.35, 0, 0]))[0] @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]]))[0].ravel()
    cam_df = pd.DataFrame(dict(t=[0.0, 10.0], rx=rv[0], ry=rv[1], rz=rv[2], f=1500.0, cost=0.0))
    t = np.round(np.arange(0, 2.01, 1 / 15), 4)                    # lost for 2 s at the centre spot, in plain view
    tl = pd.DataFrame(dict(t=t, person=100, team=1, px=52.5, py=34.0, seen=(t < 0.1) | (t > 1.9)))
    out = O.keep_out_of_view(tl, cam_df, np.array([52.5, -30.0, 15.0]))
    assert not out[out.t.between(0.5, 1.5)].seen.any()            # the camera shows nobody there: dashed


def test_only_boxes_on_camera_are_drawn():
    t = np.round(np.arange(30) / 15, 4)
    tl = pd.DataFrame(dict(t=t, frame=np.arange(30), person=100, team=1, role=3, px=50.0, py=30.0, seen=t < 1, piece=-1))
    have = (t < 1) | (t > 1.3)                                                  # piece 7: missed 0.33 s, then back
    df = pd.concat([pd.DataFrame(dict(t=t[have], frame=np.arange(30)[have], kind="player", team=1, person=100, id=7, px=50.0, py=30.0)),
                    pd.DataFrame(dict(t=t[:10], frame=np.arange(10), kind="player", team=1, person=100, id=8, px=20.0, py=30.0)),
                    pd.DataFrame(dict(t=t[:10], frame=np.arange(10), kind="player", team=0, person=-1, id=9, px=50.0, py=75.0))])  # off the pitch
    out = O.drawn(df, tl)
    d = out[out.drawn]
    assert out[~out.drawn].hide.all() and not d.hide.any() and d.seen.all()       # guesses never drawn
    n = d.groupby("piece").size()
    assert sorted(n) == [10, 30]                                                # short miss inside the piece: held
    assert (d[d.person >= 0].groupby("t").size() == 1).all()                    # one name per frame: the longer piece
    assert (d[d.piece == n.idxmax()].role == 3).all() and (d[d.piece == n.idxmin()].person == -1).all()
    jump = df[df.id == 7].assign(px=np.where(df[df.id == 7].t > 1.5, 80.0, 50.0))   # tracker moves piece 7 onto someone 30 m away
    d = O.drawn(jump, tl)
    d = d[d.drawn]
    assert d.piece.nunique() == 2 and set(d.px.round()) == {50, 80}            # two dots, nothing slides in between
    kit = lambda f, **k: f.assign(L=k["L"], A=k["A"], B=k["B"])
    ref = pd.concat([kit(df[df.id == 7], L=130, A=135, B=185), kit(df[df.id == 8], L=40, A=126, B=132),   # 8 wears the referee's kit
                     kit(df[df.id == 9].assign(team=-1, official=True), L=35, A=126, B=132),
                     kit(df[df.id == 9].assign(team=0, id=10, py=40.0), L=80, A=165, B=158)])
    d = O.drawn(ref.assign(official=ref.official.fillna(False).astype(bool)), tl)
    assert 20 not in set(d[d.drawn].px.round()) and 50 in set(d[d.drawn].px.round())   # no dot on the referee


def test_whole_pitch_staff_by_the_line_lose_a_name_that_jumped_onto_them():
    t = np.round(np.arange(60) / 15, 4)
    tl = pd.DataFrame(dict(t=t, frame=np.arange(60), person=100, team=0, role=4, px=70.0, py=30.0, seen=True, piece=-1))
    fill = [pd.DataFrame(dict(t=t, frame=np.arange(60), kind="player", team=k % 2, person=-1, id=k, px=20.0 + 3 * k, py=20.0))
            for k in range(20)]   # the whole pitch in view
    jump = pd.DataFrame(dict(t=t, frame=np.arange(60), kind="player", team=0, person=100, id=50,
                             px=np.where(t < 2, 70.0, 104.0), py=np.where(t < 2, 30.0, 60.0)))   # leaps onto a coach
    flag = jump.assign(id=53, person=103, py=np.where(t < 2, 30.0, 67.5))                        # ...or at the corner flag
    walk = pd.DataFrame(dict(t=t, frame=np.arange(60), kind="player", team=1, person=101, id=51,
                             px=np.minimum(90 + 7 * t, 104.0), py=67.0))                         # walks to take a corner
    wing = jump.assign(id=52, person=102, team=1, px=np.where(t < 2, 40.0, 50.0), py=np.where(t < 2, 20.0, 1.0))  # winger
    d = O.drawn(pd.concat(fill + [jump, walk, wing, flag]),
                pd.concat([tl, tl.assign(person=101, team=1), tl.assign(person=102, team=1), tl.assign(person=103)]))
    d = d[d.drawn]
    assert not ((d.px > 100) & (d.py.between(55, 65))).any()   # no dot on the coach
    assert not ((d.person == 103) & (d.px > 100)).any()       # no dot on the coach at the flag
    assert ((d.px > 100) & (d.py > 65)).any()                  # the corner taker keeps his
    assert (d[d.py < 2].person == 102).any()                   # a winger's piece that jumped along the touchline too
    t = np.round(np.arange(300) / 15, 4)   # 20 s
    tl = pd.DataFrame(dict(t=t, frame=np.arange(300), person=100, team=0, role=4, px=40.0, py=2.0, seen=True, piece=-1))
    fill = [pd.DataFrame(dict(t=t, frame=np.arange(300), kind="player", team=k % 2, person=-1, id=k, px=20.0 + 3 * k, py=20.0))
            for k in range(20)]
    coach = pd.DataFrame(dict(t=t, frame=np.arange(300), kind="player", team=0, person=100, id=60,
                              px=40 + 0.5 * np.sin(t), py=2.0))                   # a name on a coach at the bench
    wing = coach.assign(id=61, person=101, team=1, px=30 + 2 * t)                 # a winger running down the line
    coach2 = coach.assign(id=62, person=-1, px=45.0)                              # the other bench
    wait = coach.assign(id=63, person=102, team=1, px=60.0, py=66.0)             # a player waiting on the other touchline
    d = O.drawn(pd.concat(fill + [coach, wing, coach2, wait]),
                pd.concat([tl, tl.assign(person=101, team=1), tl.assign(person=102, team=1)]))
    d = d[d.drawn]
    assert not (d.person == 100).any() and (d.person == 101).any() and (d.person == 102).any()


def test_glide_moves_guesses_never_seen_dots():
    i = np.arange(61)
    tl = pd.DataFrame(dict(t=i * 0.1, person=100, team=1, seen=(i < 20) | (i > 40),
                           px=np.where(i < 30, 10.0, 30.0), py=30.0))   # guess jumps 20 m mid-gap
    g = O.glide(tl, vmax=12.0)
    assert np.abs(np.diff(g.px)).max() <= 1.2 + 1e-6 and g.px.iloc[0] == 10 and g.px.iloc[-1] == 30
    seen = tl.assign(seen=True)                                          # wrong join while seen: stays on the box
    assert (O.glide(seen, vmax=12.0).px.values == seen.px.values).all()



def test_piece_carried_through_dropped_detections():
    box = dict(y0=480.0, y1=580.0)   # feet near the picture centre: on the pitch
    df = pd.DataFrame([dict(frame=0, t=0.0, kind="player", id=5, team=1, person=101, x0=900.0, x1=940.0, x=920.0, y=580.0, px=1.0, py=1.0, **box)])
    dets = pd.DataFrame([dict(frame=f, t=f / 15, kind="player", x0=900.0 + 3 * f, x1=940.0 + 3 * f, conf=0.9, **box) for f in range(0, 4)] +
                        [dict(frame=3, t=0.2, kind="player", x0=1400.0, x1=1440.0, conf=0.9, **box)])   # someone far away
    import cv2
    rv = cv2.Rodrigues(cv2.Rodrigues(np.array([0.35, 0, 0]))[0] @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]]))[0].ravel()
    cam_df = pd.DataFrame(dict(t=[0.0, 1.0], rx=rv[0], ry=rv[1], rz=rv[2], f=1500.0, cost=0.0))
    out = O.extend_pieces(df, dets, cam_df, np.array([52.5, -30.0, 15.0]))
    me = out[out.id == 5]
    assert sorted(me.frame) == [0, 1, 2, 3] and me.x0.max() == 909.0 and (me.person == 101).all()
    assert me.px.notna().all()


def test_dashed_only_out_of_sight_never_doubled_never_sliding():
    import cv2
    rv = cv2.Rodrigues(cv2.Rodrigues(np.array([0.35, 0, 0]))[0] @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]]))[0].ravel()
    cam_df = pd.DataFrame(dict(t=[0.0, 10.0], rx=rv[0], ry=rv[1], rz=rv[2], f=1500.0, cost=0.0))
    C = np.array([52.5, -30.0, 15.0])
    t = np.round(np.arange(0, 2.01, 1 / 15), 4)
    off = (52.5, -25.0)                                              # under the camera: out of the picture
    from gegen import pitch as P
    c, prm, _ = P.cam_at([0.0], cam_df, C)
    assert not O._inside(c.H(prm[0]), np.array([off]), c.w, c.h, 0.0)[0] and O._inside(c.H(prm[0]), np.array([[52.5, 34.0]]), c.w, c.h, 0.0)[0]
    g = lambda person, px, py, **k: pd.DataFrame(dict(t=t, person=person, team=1, px=px, py=py, seen=False, drawn=False, hide=True, piece=-1, **k))
    tl = pd.concat([g(100, 52.5, 34.0),                              # guess in plain view: never drawn
                    g(101, *off),                                    # out of sight: drawn dashed, one dot
                    g(102, *off),                                    # out of sight but his solid dot is on camera
                    g(102, 20.0, 34.0).assign(seen=True, drawn=True, hide=False, piece=O.DOT_ID0),
                    g(103, np.where(t < 1, 40.0, 70.0), -25.0),     # jumps 30 m: two dots, no slide
                    g(104, *off)], ignore_index=True)                # never seen within 5 s: made up, not drawn
    seen = lambda person: pd.DataFrame(dict(t=[2.5], person=person, team=1, px=20.0, py=34.0, seen=True, drawn=True,
                                            hide=False, piece=O.DOT_ID0 + person))   # his solid dot, shortly after
    tl = pd.concat([tl, seen(101), seen(103), g(104, *off).assign(t=t + 20)], ignore_index=True)
    d = O.dashed(tl, cam_df, C)
    d = d[d.drawn & ~d.seen]
    assert set(d.person) == {101, 103} and d[d.person == 101].piece.nunique() == 1 and d[d.person == 103].piece.nunique() == 2
    assert not d.piece.isin(tl.piece).any()                          # own ids: the app never glides one into a solid dot


if __name__ == "__main__":
    test_gap_follows_team_and_meets_sightings()
    test_unassigned_visible_player_is_claimed_by_off_camera_teammate()
    test_mapping_gap_inside_a_piece_is_bridged()
    test_estimate_inside_the_picture_is_moved_out_of_view()
    test_guess_in_plain_view_is_never_solid()
    test_only_boxes_on_camera_are_drawn()
    test_whole_pitch_staff_by_the_line_lose_a_name_that_jumped_onto_them()
    test_glide_moves_guesses_never_seen_dots()
    test_piece_carried_through_dropped_detections()
    test_dashed_only_out_of_sight_never_doubled_never_sliding()
    print("ok")
