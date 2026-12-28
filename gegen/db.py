"""Match history database: one row per analysed match, its teams, players (formation roles), events and shots.

Big files (videos, parquet caches) stay in the run folder; the database stores where they are.
Usage: python -m gegen.db import RUN_DIR --title "Brazil v South Korea" --light Brazil --dark "South Korea"
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import JSON, Float, ForeignKey, Integer, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship

from .events import TURNOVER_KINDS

ROOT = Path(__file__).resolve().parent.parent
DB_URL = f"sqlite:///{ROOT / 'data' / 'gegen.db'}"   # swap for a postgresql:// URL when needed
engine = create_engine(DB_URL)


class Base(DeclarativeBase):
    pass


class Match(Base):
    __tablename__ = "match"
    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String)
    played_on: Mapped[str | None] = mapped_column(String, nullable=True)
    imported_at: Mapped[str] = mapped_column(String)
    run_dir: Mapped[str] = mapped_column(String, unique=True)
    video: Mapped[str | None] = mapped_column(String, nullable=True)   # original upload
    duration_min: Mapped[float] = mapped_column(Float)
    pitch_l: Mapped[float] = mapped_column(Float, default=105.0)   # metres (amateur pitches are often smaller)
    pitch_w: Mapped[float] = mapped_column(Float, default=68.0)
    teams: Mapped[list["Team"]] = relationship(back_populates="match", cascade="all, delete-orphan", order_by="Team.side")
    players: Mapped[list["Player"]] = relationship(cascade="all, delete-orphan")
    events: Mapped[list["Event"]] = relationship(cascade="all, delete-orphan")
    shots: Mapped[list["Shot"]] = relationship(cascade="all, delete-orphan")


class Team(Base):
    __tablename__ = "team"
    id: Mapped[int] = mapped_column(primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.id"))
    side: Mapped[int] = mapped_column(Integer)          # the pipeline's team 0 / 1
    name: Mapped[str] = mapped_column(String)
    color: Mapped[str] = mapped_column(String)
    stats: Mapped[dict] = mapped_column(JSON)
    match: Mapped[Match] = relationship(back_populates="teams")


class Player(Base):
    """One formation role of one team in one match: the pipeline's stable identity for a player."""
    __tablename__ = "player"
    id: Mapped[int] = mapped_column(primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.id"))
    side: Mapped[int] = mapped_column(Integer)
    role: Mapped[int] = mapped_column(Integer)          # 10 = goalkeeper
    position: Mapped[str] = mapped_column(String)       # "left back", "centre mid", ...
    name: Mapped[str | None] = mapped_column(String, nullable=True)     # entered by the user
    number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    x: Mapped[float] = mapped_column(Float)             # average position, pitch metres
    y: Mapped[float] = mapped_column(Float)
    stats: Mapped[dict] = mapped_column(JSON)


class Event(Base):
    __tablename__ = "event"
    id: Mapped[int] = mapped_column(primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.id"))
    t: Mapped[float] = mapped_column(Float)             # seconds into the video
    kind: Mapped[str] = mapped_column(String)
    side: Mapped[int] = mapped_column(Integer)
    from_role: Mapped[int] = mapped_column(Integer)
    to_role: Mapped[int] = mapped_column(Integer)
    x0: Mapped[float | None] = mapped_column(Float, nullable=True)
    y0: Mapped[float | None] = mapped_column(Float, nullable=True)
    x1: Mapped[float | None] = mapped_column(Float, nullable=True)
    y1: Mapped[float | None] = mapped_column(Float, nullable=True)


class Shot(Base):
    __tablename__ = "shot"
    id: Mapped[int] = mapped_column(primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.id"))
    t: Mapped[float] = mapped_column(Float)
    side: Mapped[int] = mapped_column(Integer)
    role: Mapped[int] = mapped_column(Integer)
    outcome: Mapped[str] = mapped_column(String)
    x: Mapped[float | None] = mapped_column(Float, nullable=True)
    y: Mapped[float | None] = mapped_column(Float, nullable=True)
    xg: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String, default="detector")   # "detector" or "human" (added in the web app)
    review: Mapped[str | None] = mapped_column(String, nullable=True)  # None = unreviewed, "confirmed", "rejected"
    original: Mapped[dict | None] = mapped_column(JSON, nullable=True)  # detector's t/side/role/outcome before a person edited it


class Drawing(Base):
    """Shapes a coach drew on the tactical board at one moment of a match (pitch metres; see web/src/Draw.tsx).
    Not tied to the match row's lifetime: re-importing a match keeps its id, so its drawings stay."""
    __tablename__ = "drawing"
    id: Mapped[int] = mapped_column(primary_key=True)
    match_id: Mapped[int] = mapped_column(Integer, index=True)
    t: Mapped[float] = mapped_column(Float)              # video seconds
    shapes: Mapped[list] = mapped_column(JSON)
    visible: Mapped[bool] = mapped_column(default=True)
    duration: Mapped[float] = mapped_column(Float, default=20.0)   # seconds it stays on the board after t
    created_at: Mapped[str] = mapped_column(String)


ON_TARGET = ("goal", "saved", "on target / unclear")
REVIEW_MATCH_S = 3.0   # a review carries over to a re-detected shot of the same team this close in time
GOAL_MATCH_S = 30.0    # ...and a goal to a re-detected goal this close (goal times can be ~10 s off; a team can't score
                       # twice this fast, there is a kickoff in between)


def init():
    (ROOT / "data").mkdir(exist_ok=True)
    Base.metadata.create_all(engine)
    with engine.begin() as c:   # databases made by earlier versions: add the newer columns
        mcols = {r[1] for r in c.exec_driver_sql("PRAGMA table_info(match)")}
        for col, default in (("pitch_l", 105.0), ("pitch_w", 68.0)):
            if col not in mcols:
                c.exec_driver_sql(f"ALTER TABLE match ADD COLUMN {col} FLOAT DEFAULT {default}")
        if c.exec_driver_sql("SELECT name FROM sqlite_master WHERE name='drawing'").first():
            if "duration" not in {r[1] for r in c.exec_driver_sql("PRAGMA table_info(drawing)")}:
                c.exec_driver_sql("ALTER TABLE drawing ADD COLUMN duration FLOAT DEFAULT 20.0")
        cols = {r[1] for r in c.exec_driver_sql("PRAGMA table_info(shot)")}
        if "source" not in cols:
            c.exec_driver_sql("ALTER TABLE shot ADD COLUMN source VARCHAR DEFAULT 'detector'")
        if "review" not in cols:
            c.exec_driver_sql("ALTER TABLE shot ADD COLUMN review VARCHAR")
        if "original" not in cols:
            c.exec_driver_sql("ALTER TABLE shot ADD COLUMN original JSON")
        if c.exec_driver_sql("PRAGMA user_version").scalar() < 1:   # turnovers split into tackles and interceptions
            from .events import INTERCEPT_M, TACKLE_M
            d = "((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0))"
            c.exec_driver_sql(f"UPDATE event SET kind = 'tackle' WHERE kind = 'turnover' AND x1 IS NOT NULL AND {d} < {TACKLE_M ** 2}")
            c.exec_driver_sql(f"UPDATE event SET kind = 'interception' WHERE kind = 'turnover' AND x1 IS NOT NULL AND {d} >= {INTERCEPT_M ** 2}")
            c.exec_driver_sql("PRAGMA user_version = 1")


def shot_totals(shots, side=None, role=None):
    """Shot counts from the database rows, leaving out shots a person rejected."""
    k = [x for x in shots if x.review != "rejected" and (side is None or x.side == side) and (role is None or x.role == role)]
    return dict(shots=len(k), shots_on_target=sum(x.outcome in ON_TARGET for x in k), goals=sum(x.outcome == "goal" for x in k),
                xg=round(sum(x.xg or 0 for x in k), 2))


def _num(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)


def player_rows(tracks):
    """Pitch-located player rows that belong to a formation role (per-frame role, as the events use)."""
    if "role_frame" in tracks:
        tracks = tracks.assign(role=tracks.role_frame)
    if "role" not in tracks or "px" not in tracks:   # pitch not mapped yet: no roles, no positions
        return tracks.iloc[:0]
    return tracks[(tracks.kind == "player") & (tracks.role >= 0) & (tracks.team >= 0) & tracks.px.notna()]


def player_stats(rows, ev, shots, side, role, dt):
    """Counting stats for one role, from the run's events.csv / shots.csv and its pitch positions."""
    from .maps import running
    mine = (ev.team == side) & (ev.frm_role == role)
    passes = int(((ev.kind == "pass") & mine).sum())
    lost = int((ev.kind.isin(TURNOVER_KINDS) & mine).sum())
    received = int(((ev.kind == "pass") & (ev.team == side) & (ev.to_role == role)).sum())
    sh = shots[(shots.team == side) & (shots.role == role)] if "role" in shots else shots.iloc[:0]
    km, top = running(rows)
    return dict(passes=passes, passes_attempted=passes + lost, received=received, lost=lost,
                pass_completion_pct=round(100 * passes / (passes + lost), 1) if passes + lost else None,
                touches=passes + lost + received, shots=len(sh), goals=int((sh.outcome == "goal").sum()),
                xg=round(float(sh.xg.fillna(0).sum()), 2) if "xg" in sh else None,
                distance_km=round(float(km), 2), top_speed_kmh=None if np.isnan(top) else round(float(top), 1),
                minutes_on_camera=round(rows.t.nunique() * dt / 60, 1))


def import_run(run_dir, title=None, light="Team B", dark="Team A", played_on=None):
    """Add (or replace) one analysed run folder in the database. Returns the match id."""
    from .goals import own_goals
    from .maps import role_name
    run = Path(run_dir).resolve()
    stats = json.loads((run / "stats.json").read_text())
    names = stats.get("team_names") or [dark, light]
    tracks = pd.read_parquet(run / "tracks.parquet")
    ev = pd.read_csv(run / "events.csv")
    shots = pd.read_csv(run / "shots.csv") if (run / "shots.csv").stat().st_size > 1 else pd.DataFrame(columns=["t", "team", "role", "outcome", "x", "y", "xg"])
    meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
    video = meta.get("video", "").replace("\\", "/")
    video = str((ROOT / video).resolve()) if video and (ROOT / video).exists() else None
    init()
    with Session(engine) as s:
        old = s.scalar(select(Match).where(Match.run_dir == str(run)))
        kept = {(p.side, p.role): (p.name, p.number) for p in old.players} if old else {}   # keep typed names and the id on re-import
        human = [dict(t=x.t, side=x.side, role=x.role, outcome=x.outcome, x=x.x, y=x.y, xg=x.xg, review=x.review)
                 for x in old.shots if x.source == "human"] if old else []
        reviewed = [dict(review=x.review, original=x.original, t=x.t, side=x.side, role=x.role, outcome=x.outcome)
                    for x in old.shots if x.source != "human" and (x.review or x.original)] if old else []
        old_id = old.id if old else None
        if old:
            s.delete(old)
            s.flush()
        m = Match(id=old_id, title=title or f"{names[0]} v {names[1]}", played_on=played_on, imported_at=datetime.now().isoformat(timespec="seconds"),
                  run_dir=str(run), video=video, duration_min=stats["duration_min"],
                  pitch_l=float(stats.get("pitch", [105, 68])[0]), pitch_w=float(stats.get("pitch", [105, 68])[1]))
        s.add(m)
        for k in (0, 1):
            m.teams.append(Team(side=k, name=names[k], color=stats["team_colors"][k], stats=stats["teams"][str(k)] if str(k) in stats["teams"] else stats["teams"][k]))
        p = player_rows(tracks)
        dt = float(np.median(np.diff(np.unique(tracks.t))))   # seconds per analysed frame
        sides = own_goals(tracks) if not p.empty else (lambda when: {})
        for side in (0, 1):
            tp = p[p.team == side]
            if tp.empty:
                continue
            attack = 1 if sides(tp.t.median()).get(side, 0.0) == 0.0 else -1
            centre = (tp.px.median(), tp.py.median())
            for role, rows in tp.groupby("role"):
                xy = (rows.px.median(), rows.py.median())
                name, number = kept.get((side, int(role)), (None, None))
                m.players.append(Player(side=side, role=int(role), x=float(xy[0]), y=float(xy[1]), name=name, number=number,
                                        position="goalkeeper" if role == 10 else role_name(centre, xy, attack),
                                        stats=player_stats(rows, ev, shots, side, role, dt)))
        for r in ev.itertuples():
            m.events.append(Event(t=float(r.t), kind=r.kind, side=int(r.team), from_role=int(getattr(r, "frm_role", -1)),
                                  to_role=int(getattr(r, "to_role", -1)), x0=_num(getattr(r, "x0", None)), y0=_num(getattr(r, "y0", None)),
                                  x1=_num(getattr(r, "x1", None)), y1=_num(getattr(r, "y1", None))))
        for r in shots.itertuples():
            win = lambda x: GOAL_MATCH_S if x["outcome"] == r.outcome == "goal" else REVIEW_MATCH_S
            near = lambda xs: any(x["side"] == int(r.team) and abs(x["t"] - float(r.t)) <= win(x) for x in xs)
            if near(human) and not near([x["original"] or x for x in reviewed]):
                continue   # a shot the person added by hand, now found by the detector too: keep theirs only
            m.shots.append(Shot(t=float(r.t), side=int(r.team), role=int(r.role) if "role" in shots and not pd.isna(r.role) else -1,
                                outcome=r.outcome, x=_num(r.x), y=_num(r.y), xg=_num(getattr(r, "xg", None))))
        for r in reviewed:   # a person's verdict and edits carry over to the same shot found again
            t, side = (r["original"]["t"], r["original"]["side"]) if r["original"] else (r["t"], r["side"])
            out = r["original"]["outcome"] if r["original"] else r["outcome"]
            near = [x for x in m.shots if x.side == side and x.review is None and not x.original
                    and abs(x.t - t) <= (GOAL_MATCH_S if out == x.outcome == "goal" else REVIEW_MATCH_S)]
            if near:
                x = min(near, key=lambda x: abs(x.t - t))
                x.review = r["review"]
                if r["original"]:   # edited: keep the person's values, remember the fresh detector values
                    x.original = dict(t=x.t, side=x.side, role=x.role, outcome=x.outcome)
                    x.t, x.side, x.role, x.outcome = r["t"], r["side"], r["role"], r["outcome"]
        m.shots += [Shot(source="human", **h) for h in human]
        s.commit()
        return m.id


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("import", help="add an analysed run folder to the match history")
    i.add_argument("run", type=Path)
    i.add_argument("--title")
    i.add_argument("--date", help="match date, e.g. 2022-12-05")
    i.add_argument("--light", default="Team B")
    i.add_argument("--dark", default="Team A")
    a = ap.parse_args()
    print("match id", import_run(a.run, a.title, a.light, a.dark, a.date))


if __name__ == "__main__":
    main()
