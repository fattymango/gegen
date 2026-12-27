"""Events can be corrected in the dashboard: relabelled, moved to the other team, re-timed, added and deleted."""
import tempfile
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy import create_engine

from gegen import api, db
from test_db import _fake_run

with tempfile.TemporaryDirectory() as tmp:
    run = Path(tmp) / "run"
    run.mkdir()
    _fake_run(run)
    db.engine = api.engine = create_engine(f"sqlite:///{tmp}/t.db")
    mid = db.import_run(run, "Reds v Whites")
    ev = api.events(mid)
    assert [e["kind"] for e in ev] == ["pass", "turnover"] and all("id" in e for e in ev)
    e = api.edit_event(ev[0]["id"], api.EventEdit(kind="through ball"))
    assert e["kind"] == "through ball" and e["side"] == 0 and e["from_role"] == 0   # role kept: still that player's pass
    e = api.edit_event(ev[0]["id"], api.EventEdit(side=1, t=1.5))
    assert (e["side"], e["t"], e["from_role"]) == (1, 1.5, -1)   # other team: not that player any more
    new = api.add_event(mid, api.NewEvent(t=3.0, kind="save", side=1))
    assert [x["kind"] for x in api.events(mid)] == ["through ball", "turnover", "save"]
    api.delete_event(new["id"])
    assert len(api.events(mid)) == 2
    try:
        api.edit_event(ev[1]["id"], api.EventEdit(t=9999))
        raise AssertionError("past the end of the video")
    except HTTPException as x:
        assert x.status_code == 422
    with db.engine.begin() as c:   # an older database: its turnovers become tackles / interceptions by distance
        c.exec_driver_sql("PRAGMA user_version = 0")
        for x1 in (32.0, 36.0, 45.0):
            c.exec_driver_sql(f"INSERT INTO event (match_id, t, kind, side, from_role, to_role, x0, y0, x1, y1) VALUES ({mid}, 5, 'turnover', 0, -1, -1, 30, 34, {x1}, 34)")
    db.init()
    assert [e["kind"] for e in api.events(mid) if e["t"] == 5] == ["tackle", "turnover", "interception"]
    db.engine.dispose()
print("ok")
