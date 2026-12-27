"""End to end: video in → tracks, events, stats.json, report.html, annotated.mp4 out.

Usage: python -m gegen.run VIDEO --out runs/NAME [--stride 2] [--no-video] [--summary]
"""
import argparse
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pandas as pd

from . import events as E
from . import report as R


SHAPE_MIN_COVER = 0.3   # share of the match the team-shape possession must cover, else use touches
CAND_SPOT_CONF = 0.2    # raw ball candidates this sure count for "ball resting on the centre spot" (goals.ball_on_spot)
ZOOM_CONF = 0.3        # gegen.goalzoom ball candidates this sure join the ball path used for shots
SHAPE_MAX_GAP = 15.0    # points: team shape and touches this far apart on the split = shape has broken down (a 5-min
                        # two-lens clip: shape 90/10, touches and passes ~45/55; Vole 1st half: shape 37, touches 58,
                        # Veo 54, passes 278 v 135), so go by touches. Sunday / Rangers: 5.3 / 1.7 apart


def _share0(poss):
    """Team 0's share of possession time, in percent."""
    d = (poss.t1 - poss.t0).astype(float).groupby(poss.team.astype(int)).sum().reindex([0, 1], fill_value=0.0)
    return 100 * d.loc[0] / max(d.sum(), 1e-9)

OUTSIDE_M = 1.0       # a track more than this far outside the lines...
OUTSIDE_SHARE = 0.5   # ...for this share of its rows is a coach or substitute by the bench, not a player


def lives_outside(players, cam_df, C):
    """Tracker ids that spend most of their time outside the pitch (players only step out briefly: throw-ins, a ball
    running out)."""
    from . import pitch as P
    xy = P.to_metres(players.t.values, players.x.values, players.y1.values, cam_df, C)
    out = np.maximum.reduce([-xy[:, 0], xy[:, 0] - P.L, -xy[:, 1], xy[:, 1] - P.W, np.zeros(len(xy))])
    share = pd.Series(out > OUTSIDE_M, index=players.index).groupby(players.id).mean()
    return share.index[share > OUTSIDE_SHARE]


def build_tracks(dets, players, cam_df=None, C=None):
    """Cached detections + player tracks -> one frame-by-frame table: ball path, teams, keepers, pitch metres, roles."""
    from . import ball
    if cam_df is not None:   # pitch known: people on other pitches / in the crowd and balls off our pitch are not the match
        from .pitch import on_pitch
        players = players[on_pitch(players.t.values, players.x.values, players.y1.values, cam_df, C)]
        if "rig" in cam_df.columns:   # whole pitch in view: coaches and subs stand by the line all match
            players = players[~players.id.isin(lives_outside(players, cam_df, C))]
        dets = ball.drop_decoys(dets, cam_df, C)
    balls = ball.path(dets, players)
    if cam_df is not None:
        balls["decoy"] = False   # fixed ball-like objects were removed before the path was chosen
    df = pd.concat([players, balls], ignore_index=True).sort_values(["frame", "kind"]).reset_index(drop=True)
    df, centers = E.assign_teams(df)
    # a fixed camera's tracker already weighs shirt colour every frame: cutting tracks by kit only split one player in
    # two (two-lens half: 6 of 6 cuts checked were the same player, striped shirts reading as the other kit; 857 -> 206 tracks)
    if E.KIT_SPLIT and not (cam_df is not None and "rig" in cam_df.columns):
        df, centers = E.assign_teams(E.split_by_kit(df, centers))
    df = E.stitch(df)
    df = E.assign_keepers(df)
    if cam_df is not None:
        from . import pitch as P, roles as RO
        # whole pitch from a low mast: far feet wobble a metre per pixel of height, so a longer median (0.7 s)
        df = RO.assign_roles(P.add_pitch(df, cam_df, C, smooth=9 if "rig" in cam_df.columns else 5))
    return df, centers


def analyse(df, cam_df, C, colors, out, light="Team B", dark="Team A", video=None, no_shots=True, cands=None, shot_df=None):
    """The cheap stage: touches, goals, events, possession, shots, stats. Writes events.csv, shots.csv, stats.json.
    shot_df: the same table with a ball path that also saw the zoomed goal areas (gegen.goalzoom), for shots only."""
    from . import pitch as P, roles as RO
    from . import goals as G
    segs = E.touches(df)
    goal_list = G.goals(G.kickoffs(df, cands), segs, df, C)
    segs = E.live(segs, goal_list, df)
    ev = E.events(segs)
    end_t = df.t.max()
    dead = E.dead_intervals(goal_list, df)
    poss = E.possession_by_shape(df, dead) if cam_df is not None else None
    # shape needs 6+ outfield players per team in view: small-sided games and tight cameras rarely have that
    touch_poss = E.possession_timeline(segs, end_t, dead)
    if poss is None or (poss.t1 - poss.t0).sum() < SHAPE_MIN_COVER * end_t or abs(_share0(poss) - _share0(touch_poss)) > SHAPE_MAX_GAP:
        poss = touch_poss
    ev.to_csv(out / "events.csv", index=False)
    if cam_df is not None:   # pitch coordinates: shots from geometry, no goal detector needed
        if shot_df is None:
            shot_list = G.shots_metres(df, segs, goal_list, cam_df, C)
        else:
            shot_list = G.shots_metres(shot_df, E.live(E.touches(shot_df), goal_list, shot_df), goal_list, cam_df, C)
        ev = E.keep_in_possession(P.event_metres(ev, cam_df, C), df)
        ev["frm_role"] = RO.role_at(df, ev.frm.values, ev.t.values)
        ev["to_role"] = RO.role_at(df, ev.to.values, ev.t_end.fillna(ev.t).values)
        ev.to_csv(out / "events.csv", index=False)
    else:
        shot_list = [] if no_shots else G.shots(video, df, segs, goal_list)
    shots_df = pd.DataFrame(shot_list, columns=["t", "team", "player", "speed", "outcome", "u", "v", "x", "y", "end_y"])
    if cam_df is not None and len(shots_df):
        shots_df["role"] = RO.role_at(df, shots_df.player.fillna(-1).astype(int).values, shots_df.t.values)
        sides = G.own_goals(df)   # each shot aims at the goal its team does not defend
        gx = [P.L - sides(t).get(int(tm), 0.0) for t, tm in zip(shots_df.t, shots_df.team)]
        shots_df["xg"] = G.xg(shots_df.x.values, shots_df.y.values, np.array(gx)).round(3)
    shots_df.to_csv(out / "shots.csv", index=False)
    stats = R.compute_stats(df, segs, ev, poss, end_t, goal_list, shot_list)
    stats["team_colors"] = colors
    stats["pitch"] = [P.L, P.W]   # metres; 105 x 68 unless GEGEN_PITCH or the pitch mapping says otherwise
    stats["pitch_marks"] = P.MARK
    from .benchmark import team_names
    tn = team_names(stats, (light, dark))
    names = [tn[0], tn[1]]
    stats["team_names"] = names
    for k, z in E.zone_passes(ev, df).items():
        stats["teams"][k].update(z)
    if cam_df is not None:
        pr = [tm for _, tm in E.pressures(df, segs)]
        for k in (0, 1):
            stats["teams"][k]["pressures"] = pr.count(k)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats, segs, ev, poss, shots_df, end_t, names


DEFAULT_WEIGHTS = str(Path(__file__).resolve().parent.parent / "models/football/gegen-detector.pth")  # see README: hf download fattymango/gegen-detector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=2, help="analyse every Nth frame")
    ap.add_argument("--no-video", action="store_true", help="skip the annotated video")
    ap.add_argument("--no-shots", action="store_true", help="skip shot detection (needs the OWLv2 goal detector)")
    ap.add_argument("--resolution", type=int, default=None, help="detector input size (default 1344 with the football detector, 576 without)")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS if Path(DEFAULT_WEIGHTS).exists() else None,
                    help="fine-tuned detector checkpoint (default: the football detector from Hugging Face, if downloaded)")
    ap.add_argument("--dark-team", default="Team A", help="name of the team in the darker kit (for the report)")
    ap.add_argument("--light-team", default="Team B", help="name of the team in the lighter kit")
    ap.add_argument("--fast", action="store_true", help="half-precision compiled detector (~3.7x faster on GPU)")
    ap.add_argument("--tiles", type=int, default=1, help="detect in this many side-by-side tiles (wide panoramas: gegen.rig)")
    ap.add_argument("--retrack", action="store_true", help="re-run player tracking instead of using the cache")
    ap.add_argument("--detect-only", action="store_true", help="stop after detection + tracking (GPU machine)")
    ap.add_argument("--summary", action="store_true", help="write an AI match summary (needs ANTHROPIC_API_KEY)")
    ap.add_argument("--calib-mode", default="homography", choices=["homography", "camera"],
                    help="homography: robust to cropped/re-framed uploads (slower); camera: fixed PTZ camera (faster)")
    ap.add_argument("--no-auto-calib", action="store_true", help="don't try to find the pitch automatically when no --landmarks")
    ap.add_argument("--landmarks", type=Path, default=None,
                    help='JSON {"t": sec, "points": [[pitch_x, pitch_y, u, v], ...]}: one calibrated frame -> pitch maps')
    a = ap.parse_args()
    if a.weights and a.resolution is None:
        a.resolution = 1344   # the size the test matches were run at: the ball is often only a few pixels
    a.out.mkdir(parents=True, exist_ok=True)

    # detection is the slow GPU step: cache it so tracking/events can be re-run in seconds
    det_path, meta_path = a.out / "detections.parquet", a.out / "meta.json"
    if det_path.exists():
        dets = pd.read_parquet(det_path)
        meta = json.loads(meta_path.read_text())
    else:
        from .track import detect
        dets, fps, motion = detect(a.video, stride=a.stride, resolution=a.resolution, weights=a.weights, fast=a.fast, tiles=a.tiles)
        dets.to_parquet(det_path)
        np.save(a.out / "motion.npy", motion)
        meta = {"fps": fps, "stride": a.stride, "video": str(a.video), "resolution": a.resolution, "weights": a.weights, "tiles": a.tiles}
        meta_path.write_text(json.dumps(meta))
    # older caches have no motion.npy: tracking then decodes the whole video again, so cache it too
    trk_path = a.out / "players_tracked.parquet"
    if trk_path.exists() and not a.retrack:
        players = pd.read_parquet(trk_path)
    elif (a.out / "camera.parquet").exists() and "rig" in pd.read_parquet(a.out / "camera.parquet").columns:
        # two lenses on a mast (gegen.rig): the map is fixed and known before tracking, so track in pitch metres
        # The background pass also gives ball candidates, shirt colours from each player's own pixels, and players the
        # detector missed; and with each spot's expected player height, detections are kept by size for their place
        from . import pitch as P0
        from .fgball import candidates, expected, size_ok
        from .mtrack import track_metres
        from .rig import Pano
        cam0, C0 = pd.read_parquet(a.out / "camera.parquet"), np.load(a.out / "camera_C.npy")
        pz0 = json.loads((a.out / "pitch.json").read_text())
        tm = lambda t, u, v: P0.to_metres(t, u, v, cam0, C0)
        allp = dets[(dets.kind == "player") & dets.ground.astype(bool)]
        files = [a.out / f for f in ("ball_motion.parquet", "shirts_motion.parquet", "people_motion.parquet")]
        if not all(f.exists() for f in files):
            res = candidates(a.video, allp, Pano(C0), pz0["L"], pz0["W"], tm, meta["fps"], meta["stride"], shirts=allp, find_people=True)
            for f, r in zip(files, res):
                r.to_parquet(f)
        shirts = pd.read_parquet(files[1])
        ok = shirts.notna().all(axis=1)
        dets.loc[shirts.index[ok], ["L", "A", "B"]] = shirts[ok].values
        pl = pd.concat([dets.loc[allp.index], pd.read_parquet(files[2])], ignore_index=True)
        _, _, tall = expected(Pano(C0), pz0["L"], pz0["W"])
        pl = pl[size_ok(pl, tall).values].reset_index(drop=True)
        players = track_metres(pl, tm, meta["fps"], meta["stride"])
        players.to_parquet(trk_path)
    else:
        from .track import track
        mo = a.out / "motion.npy"
        players = track(a.video, dets, meta["fps"], meta["stride"], motion=np.load(mo) if mo.exists() else None)
        players.to_parquet(trk_path)
    if a.detect_only:
        return
    cam_df, C = None, None
    cam_path, c_path, pitch_path = a.out / "camera.parquet", a.out / "camera_C.npy", a.out / "pitch.json"
    from . import pitch as P
    if cam_path.exists():
        cam_df, C = pd.read_parquet(cam_path), np.load(c_path)
        if pitch_path.exists():   # the size (and markings) this calibration was made with
            pz = json.loads(pitch_path.read_text())
            P.set_pitch(pz["L"], pz["W"], pz.get("marks"))
        if (a.out / "pitchmap_edit.json").exists() or (a.out / "pitch_paint.json").exists():   # dots / pitch measured on the paint
            from .panofit import bend_for
            P.BEND = bend_for(a.out)
    else:
        landmarks = json.loads(a.landmarks.read_text()) if a.landmarks else None
        if landmarks is None and not a.no_auto_calib:   # try to find the pitch without hand-marked points
            from .autocalib import auto_landmarks
            landmarks, report = auto_landmarks(a.video, players.t.max(), log=print)
            if landmarks is None:   # not broadcast-like: fit a pitch of unknown size and format (amateur footage)
                from .anysize import auto_landmarks as any_size
                landmarks, report2 = any_size(a.video, players, log=print)
                report = dict(broadcast=report, any_size=report2, reason=report2.get("reason"))
            (a.out / "calibration_report.json").write_text(json.dumps(report, indent=1))
            if landmarks:
                (a.out / "landmarks_auto.json").write_text(json.dumps(landmarks, indent=1))
            else:
                print(f"pitch not mapped automatically: {report.get('reason')}. Set pitch points in the dashboard (Pitch map).")
        if landmarks and str(landmarks.get("pitch")).lower() == "auto":   # points marked, size unknown: fit it
            from .anysize import from_clicks
            landmarks = from_clicks(landmarks, players)
            (a.out / "landmarks_sized.json").write_text(json.dumps(landmarks, indent=1))
        if landmarks and not landmarks.get("frames", [landmarks])[0:1]:
            print("pitch mapping gave no anchor frames: no pitch map")
            landmarks = None
        if landmarks:
            if landmarks.get("pitch"):
                Lp, Wp = (float(v) for v in str(landmarks["pitch"]).lower().split("x"))
                P.set_pitch(Lp, Wp, landmarks.get("marks"))
            pitch_path.write_text(json.dumps(dict(L=P.L, W=P.W, marks=P.MARK)))
            cam_df, C = P.calibrate_video(a.video, landmarks, players.t.max(), log=print, mode=a.calib_mode)
            cam_df.to_parquet(cam_path)
            np.save(c_path, C)
    if cam_df is not None and (a.out / "ball_motion.parquet").exists():   # fixed camera: small moving blobs are ball candidates too
        from .fgball import ball_sized, expected
        from .rig import Pano
        size, on, _ = expected(Pano(C), P.L, P.W)
        is_c = dets.kind == "ball_cand"   # ...and the detector's own ball guesses must be a ball's size for where they are
        dets = pd.concat([dets[~is_c], ball_sized(dets[is_c], size, on), pd.read_parquet(a.out / "ball_motion.parquet")], ignore_index=True)
    df, centers = build_tracks(dets, players, cam_df, C)
    df.to_parquet(a.out / "tracks.parquet")
    shot_df = None
    zoom = a.out / "ball_zoom.parquet"
    if cam_df is not None and zoom.exists() and (a.out / "ball_motion.parquet").exists():   # gegen.goalzoom: the goal areas enlarged. Their balls find shots only: in the
        # ball path for everything, they moved touches near the goals enough to swing possession (Vole half: 61% -> 38-62%)
        z = pd.read_parquet(zoom)
        z = z[z.conf >= ZOOM_CONF]
        dz, _ = build_tracks(pd.concat([dets, ball_sized(z, size, on)], ignore_index=True), players, cam_df, C)
        shot_df = pd.concat([df[df.kind != "ball"], dz[dz.kind == "ball"]]).sort_values(["frame", "kind"]).reset_index(drop=True)
    colors = [R.lab_to_hex(c) for c in centers]
    cands = None
    if cam_df is not None:   # the detector's own ball guesses, in metres: kickoffs see a ball resting on the spot by them
        c = dets[(dets.kind == "ball_cand") & (dets.source.ne("motion") if "source" in dets else True)]   # not the motion
        # pass's blobs: near the spot they chain all through open play and swallow the kickoff's resting ball
        c = c if "t" in c else c.assign(t=c.frame / meta["fps"])
        c = c[c.conf >= CAND_SPOT_CONF] if "conf" in c else c
        xy = P.to_metres(c.t.values, ((c.x0 + c.x1) / 2).values, ((c.y0 + c.y1) / 2).values, cam_df, C)
        cands = pd.DataFrame(dict(t=c.t.values, px=xy[:, 0], py=xy[:, 1]))
    stats, segs, ev, poss, shots_df, end_t, names = analyse(df, cam_df, C, colors, a.out, a.light_team, a.dark_team, a.video,
                                                            a.no_shots, cands, shot_df)

    summary = None
    if a.summary:
        from .summary import summarise
        summary = summarise(stats, ev)
        (a.out / "summary.md").write_text(summary, encoding="utf-8")

    video_name = "annotated.mp4" if (a.out / "annotated.mp4").exists() else None   # keep linking an earlier render
    if not a.no_video:
        from .render import render
        raw = a.out / "annotated_raw.mp4"
        render(a.video, df, segs, poss, colors, raw)
        # browsers can't play mp4v; re-encode to h264
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-i", str(raw), "-c:v", "libx264", "-preset", "fast",
                        "-crf", "26", "-pix_fmt", "yuv420p", str(a.out / "annotated.mp4")], check=True)
        raw.unlink()
        video_name = "annotated.mp4"
        if cam_df is not None:
            from .tactical import render as tactical
            tactical(a.out, a.out / "tactical.mp4")

    imgs = R.charts(ev, poss, end_t, colors, names)
    thumbs = R.thumbnails(a.video, df, [p["id"] for p in stats["players"][:30]])
    cards, team_imgs = [], []
    if cam_df is not None:
        from .maps import player_cards, team_card, pass_network
        cards = player_cards(df, ev, shots_df, colors, names)
        for k in (0, 1):
            pn = pass_network(df, ev, k, colors[k], names[k])
            if pn:
                team_imgs.append(pn)
            tc = team_card(df, poss, k, colors[k], names[k])
            if tc:
                team_imgs.append(tc[0])
                stats["teams"][k]["shape"] = {ph: m for ph, (_, m) in tc[1].items()}
        (a.out / "stats.json").write_text(json.dumps(stats, indent=2))
    R.write_html(a.out / "report.html", stats, imgs, thumbs, colors, summary, video_name, cards, team_imgs)
    print(json.dumps(stats["teams"], indent=2))
    print(f"report: {a.out / 'report.html'}")


if __name__ == "__main__":
    main()
