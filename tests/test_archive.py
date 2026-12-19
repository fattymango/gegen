"""gegen.archive: a match exported to a .gegen file comes back as a new match with the same rows (names, shot
reviews, drawings), its run folder and its video; files trying to escape the unpack folder are refused."""
import json
import tempfile
import zipfile
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from gegen import archive as A
from gegen import db

tmp = Path(tempfile.mkdtemp(dir=Path(__file__).resolve().parent.parent / ".scratch" if (Path(__file__).resolve().parent.parent / ".scratch").exists() else None))
eng = create_engine(f"sqlite:///{tmp / 'test.db'}")
db.Base.metadata.create_all(eng)
run = tmp / "runs" / "m1"
(run / "platform").mkdir(parents=True)
(run / "stats.json").write_text('{"a": 1}')
(run / "tracks.parquet").write_bytes(b"x" * 10000)
(run / "review.mp4").write_bytes(b"v" * 500)
(run / "platform" / "0_1_heat.png").write_bytes(b"cache")
video = tmp / "raw" / "match.mp4"
video.parent.mkdir()
video.write_bytes(b"o" * 2000)
with Session(eng) as s:
    m = db.Match(title="Test v Match", played_on="2026-11-18", imported_at="x", run_dir=str(run), video=str(video), duration_min=5.0, pitch_l=100.0, pitch_w=60.0)
    m.teams = [db.Team(side=0, name="A", color="#fff", stats={"passes": 3}), db.Team(side=1, name="B", color="#000", stats={})]
    m.players = [db.Player(side=0, role=1, position="left back", name="Sam", number=4, x=10.0, y=20.0, stats={"touches": 5})]
    m.events = [db.Event(t=1.0, kind="pass", side=0, from_role=1, to_role=2, x0=1.0, y0=2.0, x1=3.0, y1=4.0)]
    m.shots = [db.Shot(t=9.5, side=1, role=-1, outcome="goal", source="human", review="confirmed", original=None)]
    s.add(m)
    s.flush()
    s.add(db.Drawing(match_id=m.id, t=3.0, shapes=[{"kind": "arrow"}], created_at="y"))
    s.commit()
    mid = m.id

out = A.export_match(mid, tmp / "m.gegen", engine=eng)
with zipfile.ZipFile(out) as z:
    names = set(z.namelist())
    info = {i.filename: i for i in z.infolist()}
assert {"match.json", "run/stats.json", "run/tracks.parquet", "run/review.mp4", "video/match.mp4"} == names, names   # no cache
assert info["run/tracks.parquet"].compress_type == zipfile.ZIP_DEFLATED and info["run/tracks.parquet"].compress_size < 1000
assert info["video/match.mp4"].compress_type == zipfile.ZIP_STORED

new = A.import_match(out, engine=eng, runs_dir=tmp / "imported", video_dir=tmp / "videos")
with Session(eng) as s:
    a, b = s.get(db.Match, mid), s.get(db.Match, new)
    assert new != mid and b.title == a.title and b.run_dir != a.run_dir
    assert (Path(b.run_dir) / "stats.json").read_text() == '{"a": 1}' and Path(b.video).read_bytes() == video.read_bytes()
    assert [p.name for p in b.players] == ["Sam"] and b.shots[0].review == "confirmed" and b.teams[0].stats == {"passes": 3}
    assert len(b.events) == 1 and s.scalars(select(db.Drawing).where(db.Drawing.match_id == new)).one().shapes == [{"kind": "arrow"}]

no_vid = A.export_match(mid, tmp / "nv.gegen", video=False, engine=eng)
assert "video/match.mp4" not in zipfile.ZipFile(no_vid).namelist()

# a file that would unpack outside its folder is refused, and nothing is left behind
bad = tmp / "bad.gegen"
with zipfile.ZipFile(bad, "w") as z:
    z.writestr("match.json", json.dumps(dict(format=A.FORMAT, version=1, match={"title": "x"})))
    z.writestr("run/../../evil.txt", "no")
try:
    A.import_match(bad, engine=eng, runs_dir=tmp / "imported2")
    raise AssertionError("accepted a path outside the run folder")
except ValueError:
    pass
assert not (tmp / "imported2").exists() and not (tmp / "evil.txt").exists()
eng.dispose()
import shutil
shutil.rmtree(tmp)
print("ok")
