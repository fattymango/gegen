"""Self-check for the upload/processing job logic (gegen/process.py). Run: PYTHONPATH=. .venv/bin/python tests/test_process.py"""
import tempfile
from pathlib import Path

import gegen.process as PR

# progress counters from tqdm output (carriage-return updates, last one wins)
assert PR.tqdm_fraction("  0%| | 0/600 [00:00\r 10%|# | 60/600 [00:05\r 50%|#### | 300/600 [00:25") == 0.5
assert PR.tqdm_fraction("no counter here") is None
assert PR.tqdm_fraction("5/0 [") is None
# time estimates rise but never claim to be finished
assert PR.estimate(0, 100) == 0 and PR.estimate(50, 100) == 0.45 and PR.estimate(10_000, 100) == 0.95

# jobs: weighted overall progress, file round trip, bad names and ids refused
with tempfile.TemporaryDirectory() as d:
    PR.JOBS, PR.UPLOADS = Path(d) / "jobs", Path(d) / "uploads"
    PR.db.ROOT = Path(d)
    job = PR.new_job("My Match_2026.MOV", None, None)
    assert job["title"] == "My Match 2026" and job["state"] == "uploading" and job["video"].endswith("My_Match_2026.MOV")
    assert PR.overall(job) == 0
    for s in job["stages"]:
        s["state"] = "done"
    assert PR.overall(job) == 1.0
    PR.save(job)
    assert PR.load(job["id"])["stages"][0]["state"] == "done"
    # two lenses: a slot per file, each lens's files in order, safe names; a lens without files or a non-video refused
    rig = PR.new_rig_job({"left": ["DJI_0004.MP4", "DJI_0005.MP4"], "right": ["../x/DJI 0008.MP4"]}, None, "2026-11-18")
    assert rig["kind"] == "rig" and [len(rig["lenses"][k]) for k in ("left", "right")] == [2, 1]
    paths = [f["path"] for k in ("left", "right") for f in rig["lenses"][k]]
    assert all(Path(x).parent.name == rig["id"] and ".." not in x and " " not in x for x in paths), paths
    assert paths[0].endswith("left_00_DJI_0004.MP4") and paths[1].endswith("left_01_DJI_0005.MP4")
    assert [st["key"] for st in rig["stages"]][:5] == ["check", "sync", "pitch", "detect", "zoom"] and PR.overall(rig) == 0
    rig["stages"][3]["state"] = rig["stages"][4]["state"] = "done"
    assert 0.6 < PR.overall(rig) < 0.8   # the GPU passes (all frames, then the goal areas enlarged) are most of a two-lens job
    for bad in ({"left": ["a.mp4"], "right": []}, {"left": ["a.mp4"], "right": ["b.txt"]}, {"left": ["a.mp4"]}):
        try:
            PR.new_rig_job(bad)
            raise SystemExit(f"accepted {bad}")
        except ValueError:
            pass
    # panorama / fixed camera: its own stages; with no pitch spots yet the job stops and waits for them
    pano = PR.new_job("pano.mp4", None, None, "pano")
    assert pano["kind"] == "pano" and [st["key"] for st in pano["stages"]][:3] == ["check", "pitch", "detect"]
    r = PR.Runner(pano)
    r.run_dir.mkdir(parents=True)
    try:
        r.pano_pitch()
        raise SystemExit("ran on without pitch spots")
    except PR.NeedsPitch:
        pass
    for bad in ("../../etc/passwd", "x.txt"):
        try:
            PR.new_job(bad) if bad.endswith(".txt") else PR.load(bad)
            raise SystemExit(f"accepted {bad}")
        except ValueError:
            pass
print("ok")
