"""Web API for the match history: matches, teams, players, events, videos and per-player maps.

Usage: python -m gegen.api   (http://127.0.0.1:8000; serves the built web app from web/dist when present)
Dev:   uvicorn gegen.api:app --reload, plus `npm run dev` in web/ (proxies /api to port 8000)
"""
import json
from functools import lru_cache
from typing import Literal
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import db
from .db import Drawing, Event, Match, Player, Shot, engine
from .events import TURNOVER_KINDS

app = FastAPI(title="gegen")
db.init()


def _match(s, match_id):
    m = s.get(Match, match_id)
    if not m:
        raise HTTPException(404, "match not found")
    return m


def _player(p):
    return dict(id=p.id, side=p.side, role=p.role, position=p.position, name=p.name, number=p.number,
                x=p.x, y=p.y, stats=p.stats)


def _media(m):
    run = Path(m.run_dir)
    have = dict(review=(run / "review.mp4").exists(),   # gegen.review: pitch lines, players, ball over the video
                original=bool(m.video and Path(m.video).exists()), annotated=(run / "annotated.mp4").exists(),
                tactical=(run / "tracks.parquet").exists())   # drawn live in the browser from the tracking data
    return [k for k, v in have.items() if v]


def camera_view(fit):
    """Camera height and distance back from the near touchline, from a stitched-view pitch fit (gegen.panofit:
    h = camera height, Y = distance to the pitch's long axis, metres). A low or far-back camera squashes the far
    side: far players and the ball become a few pixels. Judged on what the user can change (raise it, move it
    closer), not the viewing angle alone, which a big pitch keeps low even with a full mast.
    level: low (< 5 m high or > 20 m back), limited (< 6.5 m or > 12 m), else good."""
    if not fit or not all(k in fit for k in ("h", "Y", "W")):
        return None
    h, back = float(fit["h"]), float(fit["Y"] - fit["W"] / 2)
    level = "low" if h < 5 or back > 20 else "limited" if h < 6.5 or back > 12 else "good"
    return dict(height=round(h, 1), behind=round(back, 1), level=level)


def _camera(run):
    run = Path(run)
    if (run / "pitch_paint.json").exists():   # measured on the paint: camera foot in pitch metres, height
        C, pz = np.load(run / "camera_C.npy"), json.loads((run / "pitch.json").read_text())
        back = max(C[1] - pz["W"], -C[1], 0.0)
        return camera_view(dict(h=-C[2], Y=back + pz["W"] / 2, W=pz["W"]))
    for f, key in (("pitchmap_used.json", "fit"), ("pitchmap_fit.json", None)):
        if (run / f).exists():
            d = json.loads((run / f).read_text())
            return camera_view(d[key] if key else d)
    if (run / "camera_C.npy").exists() and (run / "pitch.json").exists():   # any other fitted camera (gegen.steady, by hand)
        C, pz = np.load(run / "camera_C.npy"), json.loads((run / "pitch.json").read_text())
        if len(C) >= 3 and abs(C[2]) > 0.5:   # zeros: an image-only follow with no camera position
            back = max(C[1] - pz["W"], -C[1], 0.0)
            return camera_view(dict(h=abs(C[2]), Y=back + pz["W"] / 2, W=pz["W"]))
    return None


@app.get("/api/matches")
def matches():
    with Session(engine) as s:
        return [dict(id=m.id, title=m.title, played_on=m.played_on, duration_min=m.duration_min,
                     to_review=sum(sh.review is None for sh in m.shots),
                     teams=[dict(side=t.side, name=t.name, color=t.color, goals=db.shot_totals(m.shots, t.side)["goals"]) for t in m.teams])
                for m in s.scalars(select(Match).order_by(Match.played_on.desc(), Match.id.desc()))]


@app.get("/api/matches/{match_id}")
def match(match_id: int):
    with Session(engine) as s:
        m = _match(s, match_id)
        def live(p):   # shot numbers follow the review: rejected shots don't count
            d = _player(p)
            tot = db.shot_totals(m.shots, p.side, p.role)
            d["stats"] = d["stats"] | dict(shots=tot["shots"], goals=tot["goals"], xg=tot["xg"])
            return d
        return dict(id=m.id, title=m.title, played_on=m.played_on, duration_min=m.duration_min, media=_media(m), camera=_camera(m.run_dir),
                    pitch=[m.pitch_l, m.pitch_w], fixed_camera=_is_rig(Path(m.run_dir)),
                    teams=[dict(side=t.side, name=t.name, color=t.color,
                                stats=t.stats | {k: v for k, v in db.shot_totals(m.shots, t.side).items() if k in ("shots", "shots_on_target", "goals")})
                           for t in m.teams],
                    players=[live(p) for p in m.players],
                    shots=[_shot(x) for x in sorted(m.shots, key=lambda x: x.t)])


@app.get("/api/matches/{match_id}/report.{kind}")
def report(match_id: int, kind: Literal["pdf", "xlsx"]):
    """The match stats as a PDF report or an Excel workbook."""
    from . import export
    m = match(match_id)
    if kind == "pdf":
        evs = [e for e in events(match_id) if e["kind"] in PASS_KINDS + TURNOVER_KINDS and e["x0"] is not None and e["x1"] is not None]
        maps = {p["id"]: dict(heat=player_heat(p["id"], 42, 28)["cells"],   # the dashboard's 2.5 m zones
                              passes=[e for e in evs if e["side"] == p["side"] and e["from_role"] == p["role"]])
                for p in m["players"]} if "tactical" in m["media"] else {}
        body = export.pdf(m, maps)
    else:
        body = export.xlsx(m)
    mime = "application/pdf" if kind == "pdf" else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    return Response(body, media_type=mime, headers={"Content-Disposition": f'attachment; filename="gegen-match-{match_id}.{kind}"'})


def _shot(x):
    return dict(id=x.id, t=x.t, side=x.side, role=x.role, outcome=x.outcome, x=x.x, y=x.y, xg=x.xg, source=x.source, review=x.review,
                edited=bool(x.original))


def _forget_shot_map(s, x):
    m = s.get(Match, x.match_id)
    (Path(m.run_dir) / "platform" / f"{x.side}_{x.role}_shots.png").unlink(missing_ok=True)


Outcome = Literal["goal", "saved", "blocked", "off target", "on target / unclear"]


class ShotEdit(BaseModel):
    """Only the fields sent are changed. review None clears the verdict."""
    review: Literal["confirmed", "rejected"] | None = None
    t: float | None = Field(None, ge=0)
    side: Literal[0, 1] | None = None
    role: int | None = Field(None, ge=-1, le=10)
    outcome: Outcome | None = None
    reset: bool = False   # back to what the detector said, unreviewed


@app.patch("/api/shots/{shot_id}")
def edit_shot(shot_id: int, body: ShotEdit):
    """A person's verdict on a shot, or a correction of its time, team, player or outcome (which also confirms it)."""
    sent = body.model_fields_set
    with Session(engine) as s:
        x = s.get(Shot, shot_id)
        if not x:
            raise HTTPException(404, "shot not found")
        m = s.get(Match, x.match_id)
        if body.t is not None and body.t > m.duration_min * 60 + 60:
            raise HTTPException(422, "time is past the end of the video")
        fix = {k: getattr(body, k) for k in ("t", "side", "role", "outcome") if k in sent and getattr(body, k) is not None}
        _forget_shot_map(s, x)
        if body.reset:
            if x.original:
                for k, v in x.original.items():
                    setattr(x, k, v)
            x.original, x.review = None, None
            _forget_shot_map(s, x)
            s.commit()
            return _shot(x)
        if fix:
            if x.source != "human" and not x.original:   # keep what the detector said, to find the shot again on re-import
                x.original = dict(t=x.t, side=x.side, role=x.role, outcome=x.outcome)
            if "side" in fix and "role" not in fix:
                fix["role"] = -1   # a player of the old team can't be the shooter for the new one
            for k, v in fix.items():
                setattr(x, k, v)
            x.review = "confirmed"
        if "review" in sent:
            x.review = body.review
        _forget_shot_map(s, x)
        s.commit()
        return _shot(x)


class NewShot(BaseModel):
    t: float = Field(ge=0)
    side: Literal[0, 1]
    role: int = Field(ge=-1, le=10)
    outcome: Outcome


@app.post("/api/matches/{match_id}/shots")
def add_shot(match_id: int, body: NewShot):
    """A shot the detector missed, added by a person at a video time."""
    with Session(engine) as s:
        m = _match(s, match_id)
        if body.t > m.duration_min * 60 + 60:
            raise HTTPException(422, "time is past the end of the video")
        x = Shot(match_id=m.id, t=body.t, side=body.side, role=body.role, outcome=body.outcome, source="human", review="confirmed")
        spot = _shot_spot(m.id, body.t, body.side)
        if spot:   # where the ball was, so the shot lands on the maps; shooter = nearest team-mate unless the person chose one
            x.x, x.y, x.xg = spot["x"], spot["y"], spot["xg"]
            if x.role < 0:
                x.role = spot["role"]
        s.add(x)
        s.flush()
        _forget_shot_map(s, x)
        s.commit()
        return _shot(x)


SPOT_BEFORE_S, SPOT_AFTER_S = 1.5, 0.5   # ball sighting accepted this long around the time a person gave
SHOOTER_MAX_M = 5.0   # nearest team-mate counts as the shooter only within this distance of the ball


def _shot_spot(match_id, t, side):
    """Ball position, likely shooter and xG at video time t, from the tracking; None when the ball wasn't seen."""
    from . import goals as G, pitch as P
    try:
        frames = tracking(match_id, max(0.0, t - 60), t + 60)["frames"]
    except (FileNotFoundError, HTTPException):
        return None
    near = [f for f in frames if t - SPOT_BEFORE_S <= f[0] <= t + SPOT_AFTER_S and f[2]]
    if not near:
        return None
    ft, rows, (bx, by) = min(near, key=lambda f: abs(f[0] - t))
    mates = [r for r in rows if r[1] == side and r[2] >= 0 and not r[5]]
    d, role = min(((np.hypot(r[3] - bx, r[4] - by), r[2]) for r in mates), default=(np.inf, -1))
    xs = [[r[3] for f in frames for r in f[1] if r[1] == k and not r[5]] for k in (0, 1)]
    with Session(engine) as s:
        m = s.get(Match, match_id)
        pl, pw = m.pitch_l, m.pitch_w
    if not all(xs):
        return dict(x=bx, y=by, xg=None, role=role if d <= SHOOTER_MAX_M else -1)
    goal_x = pl if np.median(xs[side]) < np.median(xs[1 - side]) else 0.0   # a team attacks away from where its shape sits
    xg = float(G.xg(bx, by - pw / 2 + P.W / 2, goal_x))   # xg() measures y from the default pitch's middle
    return dict(x=bx, y=by, xg=round(xg, 3), role=role if d <= SHOOTER_MAX_M else -1)


@app.delete("/api/shots/{shot_id}")
def delete_shot(shot_id: int):
    """Only shots a person added can be deleted; detected ones are rejected instead (so re-imports remember)."""
    with Session(engine) as s:
        x = s.get(Shot, shot_id)
        if not x:
            raise HTTPException(404, "shot not found")
        if x.source != "human":
            raise HTTPException(409, "detected shots can't be deleted: reject them instead")
        _forget_shot_map(s, x)
        s.delete(x)
        s.commit()
        return {"deleted": shot_id}


@app.get("/api/matches/{match_id}/events")
def events(match_id: int, kind: str | None = None):
    with Session(engine) as s:
        q = select(Event).where(Event.match_id == match_id).order_by(Event.t)
        if kind:
            q = q.where(Event.kind == kind)
        return [_event(e) for e in s.scalars(q)]


def _event(e):
    return dict(id=e.id, t=e.t, kind=e.kind, side=e.side, from_role=e.from_role, to_role=e.to_role,
                x0=e.x0, y0=e.y0, x1=e.x1, y1=e.y1)


# detected: pass; tackle, interception, turnover (= lost ball; side = the team that lost it); contested (touch noise,
# hidden in the app); the rest a person sets
EventKind = Literal["pass", "through ball", "cross", "turnover", "tackle", "interception", "contested", "clearance", "save", "foul"]
PASS_KINDS = ("pass", "through ball", "cross")


class EventEdit(BaseModel):
    t: float | None = Field(None, ge=0)
    kind: EventKind | None = None
    side: Literal[0, 1] | None = None


def _forget_pass_map(m, e):
    if m.run_dir:
        (Path(m.run_dir) / "platform" / f"{e.side}_{e.from_role}_passes.png").unlink(missing_ok=True)


@app.patch("/api/events/{event_id}")
def edit_event(event_id: int, body: EventEdit):
    """A person's correction of an event's time, kind or team (events have no review: they show as found)."""
    with Session(engine) as s:
        e = s.get(Event, event_id)
        if not e:
            raise HTTPException(404, "event not found")
        m = s.get(Match, e.match_id)
        if body.t is not None and body.t > m.duration_min * 60 + 60:
            raise HTTPException(422, "time is past the end of the video")
        _forget_pass_map(m, e)
        for k in ("t", "kind", "side"):
            if getattr(body, k) is not None:
                setattr(e, k, getattr(body, k))
        if body.side is not None:
            e.from_role = e.to_role = -1   # the players were of the other team
        s.commit()
        return _event(e)


class NewEvent(BaseModel):
    t: float = Field(ge=0)
    kind: EventKind
    side: Literal[0, 1]


@app.post("/api/matches/{match_id}/events")
def add_event(match_id: int, body: NewEvent):
    with Session(engine) as s:
        m = _match(s, match_id)
        if body.t > m.duration_min * 60 + 60:
            raise HTTPException(422, "time is past the end of the video")
        e = Event(match_id=m.id, t=body.t, kind=body.kind, side=body.side, from_role=-1, to_role=-1)
        s.add(e)
        s.commit()
        return _event(e)


@app.delete("/api/events/{event_id}")
def delete_event(event_id: int):
    with Session(engine) as s:
        e = s.get(Event, event_id)
        if not e:
            raise HTTPException(404, "event not found")
        _forget_pass_map(s.get(Match, e.match_id), e)
        s.delete(e)
        s.commit()
        return {"deleted": event_id}


@app.get("/api/matches/{match_id}/video/{which}")
def video(match_id: int, which: str):
    """Original upload, annotated (boxes, ball, possession) or tactical (2D pitch) video; supports seeking."""
    with Session(engine) as s:
        m = _match(s, match_id)
        path = {"original": m.video and Path(m.video), "annotated": Path(m.run_dir) / "annotated.mp4", "review": Path(m.run_dir) / "review.mp4",
                "tactical": Path(m.run_dir) / "tactical.mp4"}.get(which)
    if not path or not path.exists():
        raise HTTPException(404, "no such video")
    return FileResponse(path, media_type="video/mp4")


@app.get("/api/players/{player_id}")
def player(player_id: int):
    with Session(engine) as s:
        p = s.get(Player, player_id)
        if not p:
            raise HTTPException(404, "player not found")
        shots = s.scalars(select(Shot).where(Shot.match_id == p.match_id, Shot.side == p.side, Shot.role == p.role).order_by(Shot.t))
        return _player(p) | dict(match_id=p.match_id, shots=[_shot(x) for x in shots])


class PlayerEdit(BaseModel):
    name: str | None = None
    number: int | None = None


@app.patch("/api/players/{player_id}")
def edit_player(player_id: int, body: PlayerEdit):
    with Session(engine) as s:
        p = s.get(Player, player_id)
        if not p:
            raise HTTPException(404, "player not found")
        p.name = (body.name or "").strip() or None
        p.number = body.number
        s.commit()
        return _player(p)


def _positions(run_dir):
    f = Path(run_dir) / "tracks.parquet"
    return _positions_at(str(f), f.stat().st_mtime)   # re-read when the match is re-processed


@lru_cache(maxsize=2)
def _positions_at(path, mtime):
    t = pd.read_parquet(path, columns=["kind", "team", "role", "role_frame", "px", "py"])
    return db.player_rows(t)


TRACK_WINDOW_S = 120   # longest stretch of tracking one request may ask for


def _tracking(run_dir):
    f, q = Path(run_dir) / "tracks.parquet", Path(run_dir) / "people.parquet"
    return _tracking_at(str(f), (f.stat().st_mtime, q.stat().st_mtime if q.exists() else 0))   # re-read on re-processing


@lru_cache(maxsize=2)
def _tracking_at(path, mtimes):
    run_dir = Path(path).parent
    t = pd.read_parquet(Path(run_dir) / "tracks.parquet", columns=["t", "kind", "team", "role_frame", "id", "px", "py", "decoy"])
    t = t[t.px.notna() & t.px.between(-10, 130) & t.py.between(-10, 95)]   # any pitch size up to 120 x 90
    real = ~t.decoy.astype("boolean").fillna(False).astype(bool)
    t = t[(t.kind == "player") | ((t.kind == "ball") & real)].sort_values("t").reset_index(drop=True)
    b = t[t.kind == "ball"].drop_duplicates("t")
    t = t.drop(b.index[~steady_ball(b.t.values, b.px.values, b.py.values)])
    t["est"] = False
    people = Path(run_dir) / "people.parquet"   # every player all match, off-camera stretches estimated (gegen.people)
    if people.exists():
        q = pd.read_parquet(people)
        if "hide" in q:   # only what the camera sees is drawn (gegen.offcam.drawn); guesses are kept for distances
            q = q[~q.hide]
        # dot id = tracker piece: a dot stays on one box; when the name moves to another box only the label moves
        pid = np.where(q.drawn, 200_000 + q.piece, np.where(q.person >= 0, q.person, 200_000 + q.piece)) if "drawn" in q \
            else np.where(q.person >= 0, q.person, 200_000 + q.piece) if "piece" in q else q.person
        q = pd.DataFrame(dict(t=q.t, kind="player", team=q.team, role_frame=q.role, id=pid, px=q.px, py=q.py,
                              decoy=False, est=~q.seen))
        rest = t[(t.kind == "ball") | (t.team < 0)]                # officials and unteamed people still from tracking,
        rest = rest.assign(id=rest.id + 100_000)                   # ...their tracker ids moved off the people ids (0..199)
        t = pd.concat([rest, q])
    return t.sort_values("t", kind="stable").reset_index(drop=True)


def steady_ball(t, x, y, gap=0.5, speed=20.0, slack=1.5, min_run=4, hold=1.0):
    """True for ball positions in a steady run: >= min_run detections in a row, each within slack + speed*dt metres
    of the one before and at most gap s later. Lone jumps (boots, bottles picked as the ball) are dropped. When two
    steady runs disagree (the next starts within hold s of the last, too far away to reach), only the longer stays:
    a still bottle or boot also makes steady runs, in between the real ball's."""
    keep = np.zeros(len(t), bool)
    if len(t) == 0:
        return keep
    dt = np.diff(t)
    link = (dt <= gap) & (np.hypot(np.diff(x), np.diff(y)) <= slack + speed * dt)
    run = np.r_[0, np.cumsum(~link)]
    size = np.bincount(run)
    acc = []   # (first, last) index of each kept run
    for r in np.where(size >= min_run)[0]:
        i, j = np.searchsorted(run, r), np.searchsorted(run, r, "right") - 1
        if acc:
            a, b = acc[-1]; g = t[i] - t[b]
            if g < hold and np.hypot(x[i] - x[b], y[i] - y[b]) > 2 * slack + 1.5 * speed * g:
                if j - i > b - a:
                    acc[-1] = (i, j)
                continue
        acc.append((i, j))
    for i, j in acc:
        keep[i:j + 1] = True
    return keep


@app.get("/api/matches/{match_id}/tracking")
def tracking(match_id: int, t0: float = Query(0, ge=0), t1: float = Query(60, ge=0)):
    """Pitch positions for video time [t0, t1): per analysed frame [t, players, ball], each player
    [track id, team (-1 = none), role (-1 = none), x, y, estimated (1 = off camera, position guessed)] in metres,
    ball [x, y] or null. With a people.parquet players come from it: one dot per box on camera, the label from the
    whole-match person (role)."""
    if not 0 < t1 - t0 <= TRACK_WINDOW_S:
        raise HTTPException(422, f"window must be 0–{TRACK_WINDOW_S} s")
    with Session(engine) as s:
        run = _match(s, match_id).run_dir
    import numpy as np
    d = _tracking(run)
    w = d.iloc[d.t.searchsorted(t0):d.t.searchsorted(t1)]
    p = w[w.kind == "player"].drop_duplicates(["t", "id"])
    b = w[w.kind == "ball"].drop_duplicates("t")
    ts = np.unique(w.t.values)
    rows = np.column_stack([p.id, p.team.fillna(-1), p.role_frame.fillna(-1), p.px.round(1), p.py.round(1), p.est]).tolist()
    rows = [[int(r[0]), int(r[1]), int(r[2]), r[3], r[4], int(r[5])] for r in rows]
    cut = np.searchsorted(p.t.values, ts).tolist() + [len(rows)]   # p is sorted by t like w
    ball = {t: [round(float(x), 1), round(float(y), 1)] for t, x, y in zip(b.t.values, b.px.values, b.py.values)}
    frames = [[round(float(t), 2), rows[cut[k]:cut[k + 1]], ball.get(t)] for k, t in enumerate(ts)]
    return dict(t0=t0, t1=t1, frames=frames)


FOCUS_VERSION = 5   # bump when gegen.follow changes: cached focus.json files are recomputed


@app.get("/api/matches/{match_id}/focus")
def focus(match_id: int):
    """Where the play is in the picture, for the Follow view of a camera that never moves (gegen.follow): per step
    [t, x, y] as shares of the video's width and height."""
    import cv2
    from . import follow
    with Session(engine) as s:
        m = _match(s, match_id)
        run, video = Path(m.run_dir), m.video
    if not _is_rig(run):
        raise HTTPException(404, "only for a camera that never moves")
    cache = run / "focus.json"
    pano = _pano_angles(run)
    if cache.exists() and cache.stat().st_mtime >= (run / "tracks.parquet").stat().st_mtime:
        got = json.loads(cache.read_text())
        if got.get("version") == FOCUS_VERSION:
            return {**got, "pano": pano}
    cap = cv2.VideoCapture(str(video))
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    df = pd.read_parquet(run / "tracks.parquet", columns=["t", "kind", "team", "x0", "y0", "x1", "y1", "px", "py"])
    out = dict(version=FOCUS_VERSION, step=follow.STEP_S, points=follow.track(df, w, h))
    cache.write_text(json.dumps(out))
    return {**out, "pano": pano}


def _pano_angles(run):
    """The panorama's angles, for drawing a straight (pinhole) view of it: radians across its width and height and
    the angle below the horizon of its top row (gegen.rig.Pano). None for a camera that isn't such a panorama."""
    import numpy as np
    from . import rig as R
    f = run / "camera_C.npy"
    if not f.exists():
        return None
    p = R.Pano(np.load(f))
    return dict(across=p.w / p.f, down=p.h / p.f, top=p.el0)


@app.get("/api/players/{player_id}/heat")
def player_heat(player_id: int, nx: int = Query(21, ge=4, le=105), ny: int = Query(14, ge=4, le=68)):
    """Where a player was: share of their on-camera time per pitch cell (nx by ny over the match's pitch)."""
    import numpy as np
    with Session(engine) as s:
        p = s.get(Player, player_id)
        if not p:
            raise HTTPException(404, "player not found")
        mt = s.get(Match, p.match_id)
        run, side, role, pl, pw = mt.run_dir, p.side, p.role, mt.pitch_l, mt.pitch_w
    rows = _positions(run)
    r = rows[(rows.team == side) & (rows.role == role)]
    h, _, _ = np.histogram2d(r.px, r.py, bins=(nx, ny), range=((0, pl), (0, pw)))
    total = h.sum()
    return dict(nx=nx, ny=ny, cells=(h / total).round(4).T.tolist() if total else [[0] * nx] * ny)


@app.get("/api/players/{player_id}/map/{kind}.png")
def player_map(player_id: int, kind: str):
    """Heat map, pass map or shot map for one player, rendered once and cached in the run folder."""
    if kind not in ("heat", "passes", "shots"):
        raise HTTPException(404, "unknown map")
    with Session(engine) as s:
        p = s.get(Player, player_id)
        if not p:
            raise HTTPException(404, "player not found")
        m = s.get(Match, p.match_id)
        run, color = Path(m.run_dir), m.teams[p.side].color
        cache = run / "platform" / f"{p.side}_{p.role}_{kind}.png"
        if cache.exists():
            return FileResponse(cache)
        ev = s.scalars(select(Event).where(Event.match_id == p.match_id, Event.side == p.side, Event.from_role == p.role,
                                           Event.kind.in_(PASS_KINDS + TURNOVER_KINDS), Event.x0.is_not(None), Event.x1.is_not(None)))
        passes = pd.DataFrame([dict(x0=e.x0, y0=e.y0, x1=e.x1, y1=e.y1, complete=e.kind in PASS_KINDS) for e in ev],
                              columns=["x0", "y0", "x1", "y1", "complete"])
        shots = pd.DataFrame([dict(x=x.x, y=x.y, outcome=x.outcome, xg=x.xg) for x in
                              s.scalars(select(Shot).where(Shot.match_id == p.match_id, Shot.side == p.side, Shot.role == p.role, Shot.x.is_not(None),
                                                                   Shot.review.is_distinct_from("rejected")))],
                             columns=["x", "y", "outcome", "xg"])
        side, role = p.side, p.role
    import matplotlib.pyplot as plt
    from . import maps
    fig, ax = plt.subplots(figsize=(6, 4), facecolor="#111")
    if kind == "heat":
        rows = _positions(str(run))
        maps.heatmap(ax, rows[(rows.team == side) & (rows.role == role)][["px", "py"]].values[::3], color)
    elif kind == "passes":
        maps.passmap(ax, passes, color)
    else:
        maps.shotmap(ax, shots)
    fig.tight_layout()
    cache.parent.mkdir(exist_ok=True)
    fig.savefig(cache, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    return FileResponse(cache)


MAX_SHAPES, MAX_POINTS = 300, 4000   # per drawing / per shape: plenty for hand drawing, bounded for the database


class ShapeIn(BaseModel):
    tool: Literal["pen", "arrow", "line", "circle", "ellipse", "rect"]   # circle = old centre+radius drawings
    color: str = Field(max_length=40)
    pts: list[tuple[float, float]] = Field(min_length=1, max_length=MAX_POINTS)


class DrawingIn(BaseModel):
    t: float | None = Field(None, ge=0)
    shapes: list[ShapeIn] | None = Field(None, max_length=MAX_SHAPES)
    visible: bool | None = None
    duration: float | None = Field(None, ge=1, le=24 * 3600)   # seconds on the board; long enough = rest of the match


DRAWING_DEFAULT_S = 20.0


def _drawing(d):
    return dict(id=d.id, t=d.t, shapes=d.shapes, visible=d.visible, duration=d.duration or DRAWING_DEFAULT_S)


@app.get("/api/matches/{match_id}/drawings")
def drawings(match_id: int):
    with Session(engine) as s:
        return [_drawing(d) for d in s.scalars(select(Drawing).where(Drawing.match_id == match_id).order_by(Drawing.t))]


@app.post("/api/matches/{match_id}/drawings")
def add_drawing(match_id: int, body: DrawingIn):
    """A new drawn moment: shapes on the tactical board at video time t."""
    if body.t is None or not body.shapes:
        raise HTTPException(422, "t and at least one shape are required")
    with Session(engine) as s:
        _match(s, match_id)
        from datetime import datetime
        d = Drawing(match_id=match_id, t=body.t, shapes=[x.model_dump() for x in body.shapes], visible=True,
                    duration=body.duration or DRAWING_DEFAULT_S,
                    created_at=datetime.now().isoformat(timespec="seconds"))
        s.add(d)
        s.commit()
        return _drawing(d)


@app.patch("/api/drawings/{drawing_id}")
def edit_drawing(drawing_id: int, body: DrawingIn):
    with Session(engine) as s:
        d = s.get(Drawing, drawing_id)
        if not d:
            raise HTTPException(404, "drawing not found")
        if body.shapes is not None:
            d.shapes = [x.model_dump() for x in body.shapes]
        if body.visible is not None:
            d.visible = body.visible
        if body.t is not None:
            d.t = body.t
        if body.duration is not None:
            d.duration = body.duration
        s.commit()
        return _drawing(d)


@app.delete("/api/drawings/{drawing_id}")
def delete_drawing(drawing_id: int):
    with Session(engine) as s:
        d = s.get(Drawing, drawing_id)
        if not d:
            raise HTTPException(404, "drawing not found")
        s.delete(d)
        s.commit()
        return {"deleted": drawing_id}


CALIB_SUGGEST = (0.1, 0.35, 0.65, 0.9)   # suggested frames, as shares of the video


def _calib_status(m):
    """Is this match's pitch mapped, and how well? Plus any background re-calibration job."""
    from .pitch import RELOC_COST
    run = Path(m.run_dir)
    job = json.loads((run / "calib_job.json").read_text()) if (run / "calib_job.json").exists() else None
    if job and job.get("state") == "running":
        from .process import alive
        if not alive(job.get("pid", 0)):
            job = dict(job, state="failed", step="the calibration process stopped unexpectedly")
    cam = run / "camera.parquet"
    lost = float((pd.read_parquet(cam, columns=["cost"]).cost > RELOC_COST).mean()) if cam.exists() else 1.0
    status = ("running" if job and job["state"] == "running" else "missing" if not cam.exists()
              else "poor" if lost > CALIB_POOR_SHARE else "ok")
    lm = json.loads((run / "landmarks.json").read_text()) if (run / "landmarks.json").exists() else None
    end = m.duration_min * 60
    report = json.loads((run / "calibration_report.json").read_text()) if (run / "calibration_report.json").exists() else None
    return dict(status=status, lost_share=round(lost, 3), pitch=[m.pitch_l, m.pitch_w], job=job, landmarks=lm, auto_report=report,
                suggested=[round(end * f) for f in CALIB_SUGGEST], has_video=bool(m.video and Path(m.video).exists()))


CALIB_POOR_SHARE = 0.25   # more of the video than this without a pitch mapping: ask for points


@app.get("/api/matches/{match_id}/calibration")
def calibration(match_id: int):
    with Session(engine) as s:
        return _calib_status(_match(s, match_id))


@app.get("/api/matches/{match_id}/frame")
def frame(match_id: int, t: float = Query(0, ge=0)):
    """One frame of the original video as JPEG (for marking pitch points)."""
    import cv2
    with Session(engine) as s:
        m = _match(s, match_id)
        path = m.video if m.video and Path(m.video).exists() else str(Path(m.run_dir) / "annotated.mp4")
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise HTTPException(404, "no frame at that time")
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"X-Frame-Size": f"{img.shape[1]}x{img.shape[0]}"})


class CalibFrame(BaseModel):
    t: float = Field(ge=0)
    points: list[tuple[float, float, float, float]] = Field(min_length=4, max_length=40)   # pitch x, y (m), image u, v (px)


class CalibIn(BaseModel):
    pitch: tuple[float, float] | Literal["auto"]   # "auto": size and markings measured from the spots
    frames: list[CalibFrame] = Field(min_length=1, max_length=12)


@app.post("/api/matches/{match_id}/calibration")
def set_calibration(match_id: int, body: CalibIn):
    """Save the user's pitch points and re-calibrate the match in the background."""
    import cv2, subprocess, sys
    import numpy as np
    auto = body.pitch == "auto"
    L, W = (105.0, 68.0) if auto else body.pitch   # auto: spots are named on the standard diagram
    if not (45 <= L <= 120 and 25 <= W <= 90 and W < L):
        raise HTTPException(422, "pitch size must be 45-120 m long and 25-90 m wide, longer than wide")
    for k, f in enumerate(body.frames):
        p = np.float32(f.points)
        if (p[:, 0] < -5).any() or (p[:, 0] > L + 5).any() or (p[:, 1] < -5).any() or (p[:, 1] > W + 5).any():
            raise HTTPException(422, f"frame {k + 1}: a pitch point is outside the pitch")
        H, _ = cv2.findHomography(p[:, :2], p[:, 2:])
        if H is None:
            raise HTTPException(422, f"frame {k + 1}: these points don't define the pitch; spread them out, not all on one line")
        err = np.hypot(*(cv2.perspectiveTransform(p[None, :, :2], H)[0] - p[:, 2:]).T)
        if err.max() > 40:
            raise HTTPException(422, f"frame {k + 1}: point {int(err.argmax()) + 1} doesn't fit the others; check it was matched to the right spot")
    with Session(engine) as s:
        m = _match(s, match_id)
        st = _calib_status(m)
        if st["status"] == "running":
            raise HTTPException(409, "a calibration is already running for this match")
        if not st["has_video"]:
            raise HTTPException(422, "the original video file is not available")
        run = Path(m.run_dir)
    (run / "landmarks.json").write_text(json.dumps(dict(pitch="auto" if auto else f"{L:g}x{W:g}", frames=[f.model_dump() for f in body.frames]), indent=1))
    (run / "calib_job.json").write_text(json.dumps(dict(state="running", step="starting", pid=0)))
    proc = subprocess.Popen([sys.executable, "-m", "gegen.recalibrate", str(match_id)], cwd=db.ROOT, start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    (run / "calib_job.json").write_text(json.dumps(dict(state="running", step="starting", pid=proc.pid)))
    return _calib_status_by_id(match_id)


def _pitchmap_status(run):
    """Stitched-view pitch check: job state + the current fit drawn in picture pixels."""
    from . import panofit as PF
    job = json.loads((run / "pitchmap_job.json").read_text()) if (run / "pitchmap_job.json").exists() else None
    if job and job.get("state") == "running":
        from .process import alive
        if not alive(job.get("pid", 0)):
            job = dict(job, state="failed", step="the process stopped unexpectedly")
    cur = PF.current(run) if (run / "pitchmap.npz").exists() else None
    out = dict(job=job, ready=cur is not None)
    if cur is not None and not (job and job.get("state") == "running"):
        f = PF.fitter(run)
        out.update(f.drawing(cur[0]), pins=[dict(p, u=p["u"] - f.crop[0], v=p["v"] - f.crop[1]) for p in cur[1]])
    return out


def _run_of(match_id):
    with Session(engine) as s:
        m = _match(s, match_id)
        return Path(m.run_dir), bool(m.video and Path(m.video).exists())


def _start_pitchmap_job(match_id, run, what):
    import subprocess, sys
    (run / "pitchmap_job.json").write_text(json.dumps(dict(state="running", step="starting", pid=0)))
    proc = subprocess.Popen([sys.executable, "-m", "gegen.panofit", str(match_id), what], cwd=db.ROOT, start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    (run / "pitchmap_job.json").write_text(json.dumps(dict(state="running", step="starting", pid=proc.pid)))


def _is_rig(run):
    return (run / "camera.parquet").exists() and "rig" in pd.read_parquet(run / "camera.parquet").columns


@app.get("/api/matches/{match_id}/pitchmap")
def pitchmap(match_id: int):
    run = _run_of(match_id)[0]
    if _is_rig(run):   # two lenses on a fixed mast: one pitch map for the whole match, nothing to stitch
        pz = json.loads((run / "pitch.json").read_text())
        return dict(job=None, ready=False, rig=dict(L=pz["L"], W=pz["W"]))
    return _pitchmap_status(run)


@app.get("/api/matches/{match_id}/rigcheck.jpg")
def rig_check_image(match_id: int, t: float | None = None):
    """A two-lens match's panorama at time t (default: mid-match) with its fitted pitch lines drawn on it."""
    import cv2
    from . import rig as R
    run = _run_of(match_id)[0]
    if not _is_rig(run):
        raise HTTPException(404, "not a two-lens match")
    with Session(engine) as s:
        m = _match(s, match_id)
        video, dur = m.video, m.duration_min * 60
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * (dur / 2 if t is None else t))
    ok, im = cap.read()
    cap.release()
    if not ok:
        raise HTTPException(404, "the panorama video can't be read")
    pz = json.loads((run / "pitch.json").read_text())
    pano = R.Pano(np.load(run / "camera_C.npy"))
    R.draw_lines(im, lambda X: pano.project(None, X[:, :2]), pz["L"], pz["W"], color=(0, 230, 255), width=2)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(buf.tobytes(), media_type="image/jpeg")


@app.get("/api/matches/{match_id}/pitchmap.jpg")
def pitchmap_image(match_id: int, stretch: bool = False):
    """The stitched picture; stretch=1: rows stretched as the dialog shows them (Fitter.rows: far end taller)."""
    run = _run_of(match_id)[0]
    if not (run / "pitchmap.jpg").exists():
        raise HTTPException(404, "no stitched view yet")
    from . import panofit as PF
    cur = PF.current(run) if stretch and (run / "pitchmap.npz").exists() else None
    if not cur:
        return FileResponse(run / "pitchmap.jpg", media_type="image/jpeg")
    import cv2
    import numpy as np
    ys, yd = PF.fitter(run).rows(cur[0])
    img = cv2.imread(str(run / "pitchmap.jpg"))
    h = int(round(yd[-1]))
    src_y = np.interp(np.arange(h, dtype=np.float32), yd, ys).astype(np.float32)
    mx, my = np.meshgrid(np.arange(img.shape[1], dtype=np.float32), src_y)
    ok, buf = cv2.imencode(".jpg", cv2.remap(img, mx, my, cv2.INTER_LINEAR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Response(buf.tobytes(), media_type="image/jpeg")



def _not_busy(run):
    st = _pitchmap_status(run)
    if st["job"] and st["job"].get("state") == "running":
        raise HTTPException(409, "the pitch check is busy for this match")
    return st


@app.post("/api/matches/{match_id}/pitchmap/build")
def pitchmap_build(match_id: int):
    """Stitch the whole match into one picture and find the pitch on it (background, minutes)."""
    run, has_video = _run_of(match_id)
    if _is_rig(run):
        raise HTTPException(422, "a two-lens match has one fixed pitch map: nothing to stitch")
    _not_busy(run)
    if not has_video:
        raise HTTPException(422, "the original video file is not available")
    if not (run / "camera.parquet").exists() or not (run / "players_tracked.parquet").exists():
        raise HTTPException(422, "this match has no camera track yet: set pitch points first")
    _start_pitchmap_job(match_id, run, "build")
    return _pitchmap_status(run)


class Pin(BaseModel):
    name: str
    u: float   # picture pixels (the stitched jpg)
    v: float


class PinsIn(BaseModel):
    pins: list[Pin] = Field(max_length=40)


class FrameViewIn(PinsIn):
    t: float = Field(ge=0)


@app.post("/api/matches/{match_id}/pitchmap/frame")
def pitchmap_frame(match_id: int, body: FrameViewIn):
    """The pitch (bent through the given, unsaved dots) and its dots drawn into the video frame at time t, so dots
    can be placed on a sharp frame instead of the stitched picture."""
    from . import panofit as PF
    run = _run_of(match_id)[0]
    cur = _not_busy(run)
    if not cur["ready"]:
        raise HTTPException(409, "no stitched view yet")
    f = PF.fitter(run)
    st, _ = PF.current(run)
    v = f.frame_view(st, [dict(name=p.name, u=p.u + f.crop[0], v=p.v + f.crop[1]) for p in body.pins], body.t)
    if v is None:
        raise HTTPException(422, "gegen lost the camera at this moment: pick another time")
    return v


class FramePointIn(BaseModel):
    t: float = Field(ge=0)
    x: float   # frame pixels
    y: float


@app.post("/api/matches/{match_id}/pitchmap/to-picture")
def pitchmap_to_picture(match_id: int, body: FramePointIn):
    """A spot in the video frame at time t -> the same spot on the stitched picture (picture pixels)."""
    from . import panofit as PF
    run = _run_of(match_id)[0]
    if not (run / "pitchmap.npz").exists():
        raise HTTPException(409, "no stitched view yet")
    uv = PF.fitter(run).frame_to_picture(body.t, [[body.x, body.y]])
    if uv is None:
        raise HTTPException(422, "gegen lost the camera at this moment: pick another time")
    return dict(u=round(float(uv[0, 0]), 2), v=round(float(uv[0, 1]), 2))


@app.post("/api/matches/{match_id}/pitchmap/save")
def pitchmap_save(match_id: int, body: PinsIn):
    """Use the shown pitch, bent through the user's dots, for this match: new cameras, players re-placed, stats
    rebuilt (background, a few minutes)."""
    from . import panofit as PF
    run, has_video = _run_of(match_id)
    if not _not_busy(run)["ready"]:
        raise HTTPException(409, "no stitched view yet")
    if not has_video:
        raise HTTPException(422, "the original video file is not available")
    names = set(PF.handles(100, 60))
    if any(p.name not in names for p in body.pins):
        raise HTTPException(422, "unknown dot")
    f = PF.fitter(run)
    (run / "pitchmap_edit.json").write_text(json.dumps(dict(pins=[dict(name=p.name, u=p.u + f.crop[0], v=p.v + f.crop[1]) for p in body.pins])))
    _start_pitchmap_job(match_id, run, "save")
    return _pitchmap_status(run)


@app.get("/api/label/ball")
def ball_labels():
    """Frames to label for the ball detector (gegen.ball_label), with gegen's guess and any saved answer."""
    from . import ball_label as BL
    items = BL.load()
    return dict(items=[dict(it, key=i) for i, it in enumerate(items)], done=sum(it["label"] is not None for it in items))


@app.get("/api/label/ball/{key}/image.jpg")
def ball_label_image(key: int):
    """Saved picture of a mined frame (gegen.ball_mine): its video may not be an imported match."""
    from . import ball_label as BL
    items = BL.load()
    if not 0 <= key < len(items) or not items[key].get("image"):
        raise HTTPException(404, "no picture for this frame")
    return FileResponse(BL.FRAMES / Path(items[key]["image"]).name, media_type="image/jpeg")


class BallLabelIn(BaseModel):
    label: list[float] | Literal["none"] | None = None   # [x, y, w, h] in video pixels, "none" = no ball visible, None = undo


@app.put("/api/label/ball/{key}")
def set_ball_label(key: int, body: BallLabelIn):
    from . import ball_label as BL
    items = BL.load()
    if not 0 <= key < len(items):
        raise HTTPException(404, "no such frame")
    if isinstance(body.label, list) and (len(body.label) != 4 or body.label[2] <= 0 or body.label[3] <= 0):
        raise HTTPException(422, "a ball box is [x, y, width, height]")
    items[key]["label"] = body.label
    BL.save(items)
    return dict(items[key], key=key)


def _frame_stem(key):
    from . import frame_label as FL
    if not key.replace("_", "").replace("-", "").isalnum() or not (FL.OUT / f"{key}.json").exists():
        raise HTTPException(404, "no such frame")
    return FL


@app.get("/api/label/frames")
def frame_labels():
    """Video frames to draw the pitch on (gegen.frame_label), oldest first."""
    from . import frame_label as FL
    its = FL.items()
    return dict(items=its, done=sum(i["status"] is not None for i in its))


@app.get("/api/label/frames/{key}")
def frame_label(key: str):
    return _frame_stem(key).item(key)


@app.get("/api/label/frames/{key}/image.jpg")
def frame_label_image(key: str):
    return FileResponse(_frame_stem(key).OUT / f"{key}.jpg", media_type="image/jpeg")


class FrameLabelIn(BaseModel):
    status: Literal["good", "skip"] | None = None   # None = undo
    H: list[list[float]] | None = None              # pitch metres -> 960x540 px, for "good"
    kp: list[list[float]] | None = None             # the 57 dots in 960x540 px (-1 = not in view), part by part
    M: dict[str, list[list[float]]] | None = None   # older labels: each part's picture move on top of H
    Mw: dict[str, list[list[float]]] | None = None  # each part's move on the ground (metres) under H (to reopen the edit)


@app.put("/api/label/frames/{key}")
def set_frame_label(key: str, body: FrameLabelIn):
    import numpy as np
    FL = _frame_stem(key)
    if body.status == "good" and (body.H is None or np.shape(body.H) != (3, 3) or not np.isfinite(body.H).all()):
        raise HTTPException(422, "a good frame needs the pitch (3x3 H)")
    if body.kp is not None and (np.shape(body.kp) != (57, 2) or not np.isfinite(body.kp).all()):
        raise HTTPException(422, "kp is 57 [x, y] points")
    FL.save_label(key, dict(status=body.status, H=body.H, kp=body.kp, M=body.M, Mw=body.Mw) if body.status else None)
    return dict(key=key, status=body.status)


def _pitch_label(name, lab):
    from . import pitchlabel as PL
    pts, user, lines = PL.shown(name, lab)
    f = PL.trusted_fit(name, lab)
    src = json.loads((PL.DIR / name / "source.json").read_text()) if (PL.DIR / name / "source.json").exists() else {}
    return dict(name=name, points=lab.get("points", {}), shown=pts, user=sorted(user), bad=bool(lab.get("bad")),
                confirmed=bool(lab.get("confirmed")), source=src.get("url") or src.get("video"),
                lines=lines, err={k: round(v, 3) for k, v in f["err_deg"].items()} if f else {})


@app.get("/api/label/pitches")
def pitch_labels():
    """Stitched pitch pictures to label (gegen.pitchlabel), with the saved points of each."""
    from . import pitchlabel as PL
    labs = PL.load()
    return dict(items=[dict(name=n, bad=bool(labs.get(n, {}).get("bad")), confirmed=bool(labs.get(n, {}).get("confirmed")))
                       for n in PL.pitches()],
                order=PL.ORDER)


@app.get("/api/label/pitches/{name}")
def pitch_label(name: str):
    from . import pitchlabel as PL
    if name not in PL.pitches():
        raise HTTPException(404, "no such pitch")
    return _pitch_label(name, PL.load().get(name, {}))


@app.get("/api/label/pitches/{name}/image.jpg")
def pitch_label_image(name: str):
    from . import pitchlabel as PL
    if name not in PL.pitches():
        raise HTTPException(404, "no such pitch")
    return FileResponse(PL.DIR / name / "pitchmap.jpg", media_type="image/jpeg")


class PitchLabelIn(BaseModel):
    points: dict[str, tuple[float, float] | None] = {}   # pitchmap.jpg px; None = not visible / not on this pitch
    bad: bool = False                                     # picture unusable (stitch broken, not a pitch)
    confirmed: bool = False                               # the user checked the whole pitch (exported for training)
    moved: list[str] | None = None                        # dots set by hand (on confirm); else worked out from the change


@app.put("/api/label/pitches/{name}")
def set_pitch_label(name: str, body: PitchLabelIn):
    from . import pitchlabel as PL
    if name not in PL.pitches():
        raise HTTPException(404, "no such pitch")
    if set(body.points) - set(PL.ORDER):
        raise HTTPException(422, "unknown pitch point")
    labs = PL.load()
    prev = labs.get(name, {})
    pts = {k: (list(v) if v else None) for k, v in body.points.items()}
    # the user's dots: the ones they had, plus any this save changes (accepted guesses only arrive with `moved`)
    mv = body.moved if body.moved is not None else [k for k in pts if k in PL.moved(prev) or pts[k] != prev.get("points", {}).get(k)]
    labs[name] = dict(points=pts, moved=sorted(set(mv) & set(pts)), bad=body.bad, confirmed=body.confirmed)
    PL.save(labs)
    return _pitch_label(name, labs[name])


def _calib_status_by_id(match_id):
    with Session(engine) as s:
        return _calib_status(_match(s, match_id))


@app.get("/api/health")
def health():
    return Response("ok")


# ---- uploads and automatic processing (gegen/process.py) ----

def _job(job_id):
    from . import process as PR
    try:
        job = PR.load(job_id)
    except ValueError:
        job = None
    if not job:
        raise HTTPException(404, "no such job")
    return job


@app.put("/api/uploads")
async def upload(request: Request, filename: str = Query(..., max_length=200), title: str | None = Query(None, max_length=120),
                 played_on: str | None = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"), kind: Literal["pano"] | None = None):
    """The video is the raw request body, streamed to disk (no multipart: that would buffer in /tmp).
    kind=pano: a panorama or other camera that never moves (the user marks the pitch once, gegen.panocal)."""
    from . import process as PR
    try:
        job = PR.new_job(filename, title, played_on, kind)
    except ValueError as e:
        raise HTTPException(400, str(e))
    dest = db.ROOT / job["video"]
    size = 0
    try:
        with open(dest, "wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
                size += len(chunk)
    except Exception:   # the browser went away mid-upload: leave nothing half-made behind
        dest.unlink(missing_ok=True)
        PR._path(job["id"]).unlink(missing_ok=True)
        raise
    if size == 0:
        dest.unlink(missing_ok=True)
        PR._path(job["id"]).unlink(missing_ok=True)
        raise HTTPException(400, "the file was empty")
    job.update(state="queued", size=size, message="Waiting to start")
    PR.save(job)
    PR.ensure_worker()
    return job


class RigUpload(BaseModel):
    left: list[str] = Field(min_length=1, max_length=20)
    right: list[str] = Field(min_length=1, max_length=20)
    title: str | None = Field(None, max_length=120)
    played_on: str | None = Field(None, pattern=r"^\d{4}-\d{2}-\d{2}$")


@app.post("/api/uploads/rig")
def new_rig_upload(body: RigUpload):
    """A two-lens match: names its files (each lens's in recording order); each is then sent to its slot."""
    from . import process as PR
    try:
        return PR.new_rig_job(dict(left=body.left, right=body.right), body.title, body.played_on)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.put("/api/uploads/{job_id}/{lens}/{index}")
async def rig_upload_file(job_id: str, lens: Literal["left", "right"], index: int, request: Request):
    """One lens file of a two-lens match, as the raw request body (streamed to disk)."""
    from . import process as PR
    job = _job(job_id)
    if job.get("kind") != "rig" or job["state"] != "uploading":
        raise HTTPException(409, "this match isn't waiting for files")
    if not 0 <= index < len(job["lenses"][lens]):
        raise HTTPException(404, "no such file slot")
    slot = job["lenses"][lens][index]
    dest = db.ROOT / slot["path"]
    size = 0
    try:
        with open(dest, "wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
                size += len(chunk)
    except Exception:   # the browser went away mid-upload
        dest.unlink(missing_ok=True)
        raise
    if size == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, "the file was empty")
    job = _job(job_id)   # re-read: other files may have arrived meanwhile
    job["lenses"][lens][index].update(size=size, done=True)
    job["size"] = sum(f["size"] for k in job["lenses"] for f in job["lenses"][k])
    PR.save(job)
    return job


@app.post("/api/uploads/{job_id}/start")
def rig_upload_start(job_id: str):
    """All lens files are in: queue the match."""
    from . import process as PR
    job = _job(job_id)
    if job.get("kind") != "rig" or job["state"] != "uploading":
        raise HTTPException(409, "this match isn't waiting to start")
    missing = [f["name"] for k in job["lenses"] for f in job["lenses"][k] if not f["done"]]
    if missing:
        raise HTTPException(400, f"still missing: {', '.join(missing)}")
    job.update(state="queued", message="Waiting to start")
    PR.save(job)
    PR.ensure_worker()
    return job


@app.get("/api/jobs")
def jobs():
    from . import process as PR
    return PR.all_jobs()


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    from . import process as PR
    job = _job(job_id)
    if job["state"] == "running":
        PR.cancel_flag(job_id).touch()   # the worker stops the current step and marks the job
    elif job["state"] in ("queued", "uploading", "needs_pitch"):
        job.update(state="cancelled", message="Cancelled")
        PR.save(job)
    return _job(job_id)


@app.post("/api/jobs/{job_id}/retry")
def retry_job(job_id: str):
    """Start again; finished steps are cached in the run folder, so it picks up roughly where it stopped."""
    from . import process as PR
    job = _job(job_id)
    if job["state"] not in ("failed", "cancelled"):
        raise HTTPException(409, "only a stopped job can be retried")
    for s in job["stages"]:
        s.update(state="pending", progress=0.0)
        s.pop("started", None), s.pop("finished", None)
    job.update(state="queued", progress=0.0, error=None, eta_s=None, message="Waiting to start", warnings=[], log=[])
    PR.save(job)
    PR.ensure_worker()
    return job


@app.get("/api/jobs/{job_id}/frame.jpg")
def job_frame(job_id: str, t: float | None = Query(None, ge=0)):
    """A still of an uploaded video (default: a third of the way in) for marking the pitch."""
    import cv2
    job = _job(job_id)
    cap = cv2.VideoCapture(str(db.ROOT / job["video"]))
    dur = job.get("video_info", {}).get("duration_s", 0)
    cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * (dur / 3 if t is None else t))
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise HTTPException(404, "no frame at that time")
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Response(buf.tobytes(), media_type="image/jpeg")


class PanoPoints(BaseModel):
    pitch: tuple[float, float] | Literal["auto"]
    points: list[tuple[str, float, float]] = Field(min_length=4, max_length=40)   # pitch spot name (gegen.rig), u, v (px)


def _pano_fit(job, body):
    from . import panocal
    info = job.get("video_info")
    if job.get("kind") != "pano" or not info:
        raise HTTPException(409, "this job doesn't take pitch spots")
    pitch = "auto" if body.pitch == "auto" else f"{body.pitch[0]:g}x{body.pitch[1]:g}"
    try:
        fitted, errs = panocal.fit(dict(size=[info["width"], info["height"]], pitch=pitch, points=[list(p) for p in body.points]), log=lambda _: None)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return fitted, errs


@app.post("/api/jobs/{job_id}/pitchfit")
def job_pitch_preview(job_id: str, body: PanoPoints):
    """Fit the pitch to the spots marked so far: the lines to draw over the still, each spot's error and the size."""
    from . import panocal
    fitted, errs = _pano_fit(_job(job_id), body)
    return dict(lines=panocal.overlay(fitted), errors=[round(e, 1) for e in errs], L=round(fitted["L"], 1), W=round(fitted["W"], 1))


@app.post("/api/jobs/{job_id}/pitch")
def job_pitch(job_id: str, body: PanoPoints):
    """Save the pitch from the marked spots and carry on processing."""
    from . import process as PR
    job = _job(job_id)
    if job["state"] != "needs_pitch":
        raise HTTPException(409, "this match isn't waiting for its pitch")
    fitted, errs = _pano_fit(job, body)
    run = db.ROOT / job["run"]
    run.mkdir(parents=True, exist_ok=True)
    (run / "pano_fit.json").write_text(json.dumps(dict(fitted, points=[list(p) for p in body.points], errors=errs), indent=1))
    for st in job["stages"]:   # timings start again: the wait for the user isn't processing time
        st.pop("started", None), st.pop("finished", None)
    job.update(state="queued", message="Waiting to start", warnings=[])   # check runs again and re-adds its own
    PR.save(job)
    PR.ensure_worker()
    return job


@app.delete("/api/jobs/{job_id}")
def dismiss_job(job_id: str):
    """Hide a finished or stopped job from the list. The video and results stay on disk."""
    from . import process as PR
    job = _job(job_id)
    if job["state"] in ("running", "queued", "uploading"):
        raise HTTPException(409, "cancel it first")
    PR._path(job_id).unlink(missing_ok=True)
    return dict(dismissed=job_id)


# ---- moving processed matches between installs (gegen/archive.py) ----

@app.get("/api/matches/{match_id}/export")
def export_match(match_id: int, video: bool = True):
    """The match as one compressed .gegen file (rows, reviews, drawings, run folder; the original video unless video=false)."""
    import re
    from uuid import uuid4
    from starlette.background import BackgroundTask
    from . import archive
    with Session(engine) as s:
        title = _match(s, match_id).title
    folder = db.ROOT / "data" / "exports"
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{uuid4().hex}.gegen"
    try:
        archive.export_match(match_id, out, video=video)
    except Exception:
        out.unlink(missing_ok=True)
        raise
    name = re.sub(r'[^\w .,()-]+', "", title).strip() or f"match-{match_id}"
    return FileResponse(out, media_type="application/zip", filename=f"{name}.gegen", background=BackgroundTask(out.unlink, missing_ok=True))


@app.put("/api/matches/import")
async def import_match(request: Request):
    """A .gegen file as the raw request body (streamed to disk, as uploads are), added as a new match."""
    from uuid import uuid4
    from starlette.concurrency import run_in_threadpool
    from . import archive
    folder = db.ROOT / "data" / "imports"
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{uuid4().hex}.gegen"
    try:
        with open(tmp, "wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
        try:
            match_id = await run_in_threadpool(archive.import_match, tmp)
        except (ValueError, KeyError, TypeError, __import__("zipfile").BadZipFile, json.JSONDecodeError) as e:
            raise HTTPException(400, f"could not import this file: {e}")
    finally:
        tmp.unlink(missing_ok=True)
    return dict(id=match_id)


dist = db.ROOT / "web" / "dist"
if dist.exists():
    app.mount("/", StaticFiles(directory=dist, html=True), name="web")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
