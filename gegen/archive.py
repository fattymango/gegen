"""Processed matches as single files, to move them between Gegen installs: export one match to a `.gegen` file
(a zip: the match's database rows with names, shot reviews and drawings, its run folder, and optionally the original
video) and import such a file as a new match. Data is deflate-compressed; videos and pictures are stored as they are
(they are compressed already, deflate gains ~nothing on them and costs minutes).

usage: python -m gegen.archive export MATCH_ID OUT.gegen [--no-video]
       python -m gegen.archive import FILE.gegen
"""
import argparse
import json
import re
import shutil
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath

from sqlalchemy.orm import Session

from . import db

FORMAT, VERSION = "gegen-match", 1
SKIP_DIRS = {"platform"}                 # per-player map pictures: a cache the app rebuilds
STORED = {".mp4", ".mov", ".mkv", ".m4v", ".webm", ".avi", ".jpg", ".jpeg", ".png", ".npz", ".zip"}   # already compressed


def _row(x, drop=("id", "match_id")):
    return {c.name: getattr(x, c.name) for c in x.__table__.columns if c.name not in drop}


def _add(z, path, name):
    z.write(path, name, compress_type=zipfile.ZIP_STORED if path.suffix.lower() in STORED else zipfile.ZIP_DEFLATED)


def export_match(match_id, out, video=True, engine=None):
    """Write match match_id to out (a .gegen file). video: include the original video (often most of the size)."""
    from sqlalchemy import select
    out = Path(out)
    with Session(engine or db.engine) as s:
        m = s.get(db.Match, match_id)
        if m is None:
            raise ValueError(f"no match {match_id}")
        run = Path(m.run_dir)
        vid = Path(m.video) if m.video and Path(m.video).exists() else None
        in_run = vid is not None and run in vid.resolve().parents
        meta = dict(format=FORMAT, version=VERSION, exported_at=datetime.now().isoformat(timespec="seconds"),
                    match=_row(m, ("id", "run_dir", "video", "imported_at")),
                    video=(f"run/{vid.resolve().relative_to(run).as_posix()}" if in_run else f"video/{vid.name}") if vid and video else None,
                    teams=[_row(t) for t in m.teams], players=[_row(p) for p in m.players],
                    events=[_row(e) for e in m.events], shots=[_row(x) for x in m.shots],
                    drawings=[_row(d) for d in s.scalars(select(db.Drawing).where(db.Drawing.match_id == m.id))])
    tmp = out.with_name(out.name + ".part")
    with zipfile.ZipFile(tmp, "w", compresslevel=6) as z:
        z.writestr("match.json", json.dumps(meta, indent=1), compress_type=zipfile.ZIP_DEFLATED)
        for f in sorted(run.rglob("*")):
            rel = f.relative_to(run)
            if not f.is_file() or rel.parts[0] in SKIP_DIRS or f.suffix == ".part":
                continue
            if in_run and not video and vid.resolve() == f.resolve():
                continue
            _add(z, f, f"run/{rel.as_posix()}")
        if vid and video and not in_run:
            _add(z, vid, f"video/{vid.name}")
    tmp.replace(out)
    return out


def _safe(name):
    """A member name that stays inside where it is unpacked: no absolute paths, no '..', only our folders."""
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name or not p.parts or p.parts[0] not in ("run", "video", "match.json"):
        raise ValueError(f"unexpected file in the archive: {name}")
    return p


def import_match(path, engine=None, runs_dir=None, video_dir=None):
    """Add the match in a .gegen file as a new match. Returns its id. Nothing is left behind if it fails."""
    runs_dir = Path(runs_dir or db.ROOT / "runs" / "imported")
    video_dir = Path(video_dir or db.ROOT / "data" / "raw" / "imported")
    with zipfile.ZipFile(path) as z:
        names = [i.filename for i in z.infolist() if not i.is_dir()]
        for n in names:
            _safe(n)
        if "match.json" not in names:
            raise ValueError("not a Gegen match file (no match.json)")
        meta = json.loads(z.read("match.json"))
        if meta.get("format") != FORMAT:
            raise ValueError("not a Gegen match file")
        if meta.get("version", 0) > VERSION:
            raise ValueError("this match file was made by a newer Gegen: update Gegen to import it")
        need = sum(i.file_size for i in z.infolist())
        free = shutil.disk_usage(runs_dir.parent if runs_dir.parent.exists() else db.ROOT).free
        if need > free:
            raise ValueError(f"not enough disk space: the match needs {need / 1e9:.1f} GB, {free / 1e9:.1f} GB free")
        slug = re.sub(r"[^a-z0-9]+", "-", meta["match"]["title"].lower()).strip("-")[:40] or "match"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run = runs_dir / f"{slug}-{stamp}"
        k = 1
        while run.exists():
            k += 1
            run = runs_dir / f"{slug}-{stamp}-{k}"
        made = []
        try:
            run.mkdir(parents=True)
            made.append(run)
            video = None
            for n in names:
                p = _safe(n)
                if p.parts[0] == "run" and len(p.parts) > 1:
                    dest = run.joinpath(*p.parts[1:])
                elif p.parts[0] == "video" and len(p.parts) == 2:
                    video_dir.mkdir(parents=True, exist_ok=True)
                    dest = video_dir / f"{slug}-{stamp}-{p.name}"
                    made.append(dest)
                else:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(n) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
                if n == meta.get("video"):
                    video = dest
            db.init() if engine is None else db.Base.metadata.create_all(engine)
            with Session(engine or db.engine) as s:
                m = db.Match(**meta["match"], run_dir=str(run.resolve()), video=str(video.resolve()) if video else None,
                             imported_at=datetime.now().isoformat(timespec="seconds"))
                m.teams = [db.Team(**t) for t in meta["teams"]]
                m.players = [db.Player(**p) for p in meta["players"]]
                m.events = [db.Event(**e) for e in meta["events"]]
                m.shots = [db.Shot(**x) for x in meta["shots"]]
                s.add(m)
                s.flush()
                s.add_all(db.Drawing(match_id=m.id, **d) for d in meta.get("drawings", []))
                s.commit()
                return m.id
        except BaseException:
            for p in made:
                shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
            raise


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("match_id", type=int)
    e.add_argument("out", type=Path)
    e.add_argument("--no-video", action="store_true", help="leave the original video out")
    i = sub.add_parser("import")
    i.add_argument("file", type=Path)
    a = ap.parse_args()
    if a.cmd == "export":
        out = export_match(a.match_id, a.out, video=not a.no_video)
        print(f"{out}: {out.stat().st_size / 1e6:.0f} MB")
    else:
        print("match", import_match(a.file))


if __name__ == "__main__":
    main()
