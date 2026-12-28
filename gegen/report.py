"""Stages 6-7: stats + a self-contained HTML report."""
import base64
import html
import io
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .events import TURNOVER_KINDS


def lab_to_hex(lab):
    bgr = cv2.cvtColor(np.uint8([[lab]]), cv2.COLOR_Lab2BGR)[0, 0]
    return "#%02x%02x%02x" % (bgr[2], bgr[1], bgr[0])


def compute_stats(df, segs, ev, poss, end_t, goal_list=(), shot_list=()):
    poss_s = (poss.t1 - poss.t0).groupby(poss.team).sum().reindex([0, 1], fill_value=0)
    teams = {}
    for k in (0, 1):
        passes = int(((ev.kind == "pass") & (ev.team == k)).sum())
        lost = int((ev.kind.isin(TURNOVER_KINDS) & (ev.team == k)).sum())
        contested = int(((ev.kind == "contested") & (ev.team == k)).sum())
        shots_k = [x for x in shot_list if x["team"] == k]
        teams[k] = dict(
            goals=sum(g["team"] == k for g in goal_list),
            shots=len(shots_k),
            shots_on_target=sum(x["outcome"] in ("goal", "saved", "on target / unclear") for x in shots_k),
            possession_pct=round(100 * poss_s[k] / max(poss_s.sum(), 1e-9), 1),
            passes=passes,
            turnovers=lost,
            contested=contested,
            pass_completion_pct=round(100 * passes / max(passes + lost, 1), 1),
            touches=sum(1 for s in segs if s["team"] == k),
        )
    p = df[(df.kind == "player") & (df.team >= 0)]
    seen = p.groupby("id").t.agg(["min", "max", "count"])
    team_of = p.groupby("id").team.first()
    keeper_ids = set(df.loc[df.keeper, "id"]) if "keeper" in df else set()
    players = []
    for pid in seen.index:
        touches = sum(1 for s in segs if s["id"] == pid)
        made = int(((ev.kind == "pass") & (ev.frm == pid)).sum())
        recv = int(((ev.kind == "pass") & (ev.to == pid)).sum())
        lost = int((ev.kind.isin(TURNOVER_KINDS) & (ev.frm == pid)).sum())
        if touches == 0:
            continue
        players.append(dict(id=int(pid), team=int(team_of[pid]), seconds_tracked=round(seen.loc[pid, "max"] - seen.loc[pid, "min"]),
                            touches=touches, passes=made, received=recv, lost=lost, keeper=pid in keeper_ids))
    players.sort(key=lambda r: -r["touches"])
    ball_seen = df[df.kind == "ball"].frame.nunique() / max(df.frame.nunique(), 1)
    goals_out = [dict(minute=f"{int(g['t'] // 60):02d}:{int(g['t'] % 60):02d}", team=int(g["team"]),
                      player=None if g["player"] is None else int(g["player"])) for g in goal_list]
    return dict(duration_min=round(end_t / 60, 1), ball_detected_pct=round(100 * ball_seen, 1), teams=teams,
                goals=goals_out, players=players)


def fig_png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def charts(ev, poss, end_t, colors, names=("Team A", "Team B")):
    out = {}
    bins = np.arange(0, end_t + 60, 60)
    fig, ax = plt.subplots(figsize=(9, 2.8))
    share = []
    for lo, hi in zip(bins, bins[1:]):
        w = poss.assign(o=(poss.t1.clip(upper=hi) - poss.t0.clip(lower=lo)).clip(lower=0))
        s = w.groupby("team").o.sum().reindex([0, 1], fill_value=0)
        share.append(100 * s[0] / max(s.sum(), 1e-9) if s.sum() else 50)
    mins = bins[:-1] / 60
    ax.fill_between(mins, 50, share, where=np.array(share) >= 50, color=colors[0], step="post", alpha=.8)
    ax.fill_between(mins, 50, share, where=np.array(share) < 50, color=colors[1], step="post", alpha=.8)
    ax.axhline(50, color="#888", lw=.8)
    ax.set_ylim(0, 100); ax.set_xlabel("minute"); ax.set_ylabel(f"{names[0]} possession %")
    ax.set_title("Possession swing (per minute)")
    out["possession"] = fig_png(fig)

    fig, ax = plt.subplots(figsize=(9, 2.8))
    for k in (0, 1):
        e = ev[(ev.kind == "pass") & (ev.team == k)]
        ax.hist(e.t / 60, bins=np.arange(0, end_t / 60 + 1, 1), color=colors[k], alpha=.7, label=names[k])
    ax.set_xlabel("minute"); ax.set_ylabel("passes"); ax.legend(); ax.set_title("Passes per minute")
    out["passes"] = fig_png(fig)
    return out


def thumbnails(video, df, ids):
    """Largest crop of each player track, as base64 jpeg."""
    p = df[(df.kind == "player") & df.id.isin(ids)].copy()
    p["area"] = (p.x1 - p.x0) * (p.y1 - p.y0)
    best = p.loc[p.groupby("id").area.idxmax()]
    cap = cv2.VideoCapture(str(video))
    out = {}
    for _, r in best.sort_values("frame").iterrows():
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame))
        ok, f = cap.read()
        if not ok:
            continue
        crop = f[int(r.y0):int(r.y1), int(r.x0):int(r.x1)]
        if crop.size:
            crop = cv2.resize(crop, (48, int(48 * crop.shape[0] / max(crop.shape[1], 1))))
            out[int(r.id)] = base64.b64encode(cv2.imencode(".jpg", crop)[1]).decode()
    cap.release()
    return out


def write_html(path, stats, imgs, thumbs, colors, summary=None, video_name=None, cards=(), team_imgs=()):
    t = stats["teams"]
    nm = stats.get("team_names", ["Team A", "Team B"])
    rows = "".join(
        f"<tr><td>{name}</td><td>{t[0].get(k, '–')}</td><td>{t[1].get(k, '–')}</td></tr>"
        for k, name in [("goals", "Goals"), ("shots", "Shots"), ("shots_on_target", "Shots on target"), ("possession_pct", "Possession %"), ("passes", "Passes"), ("pass_completion_pct", "Pass completion %"),
                        ("final_third_entries", "Passes into final third"), ("passes_into_box", "Passes into the box"), ("progressive_passes", "Progressive passes (10 m+ forward)"),
                        ("pressures", "Pressures on the ball (approx.)"), ("turnovers", "Turnovers"), ("contested", "Contested / loose balls"), ("touches", "Touches")])
    prow = "".join(
        f"<tr><td>{'<img src=data:image/jpeg;base64,' + thumbs[p['id']] + '>' if p['id'] in thumbs else ''}</td>"
        f"<td>#{p['id']}{' (GK)' if p.get('keeper') else ''}</td><td><span class=dot style='background:{colors[p['team']]}'></span>{html.escape(nm[p['team']])}</td>"
        f"<td>{p['touches']}</td><td>{p['passes']}</td><td>{p['received']}</td><td>{p['lost']}</td><td>{p['seconds_tracked']}s</td></tr>"
        for p in stats["players"][:30])
    summary_html = f"<h2>Match summary</h2><div class=card>{html.escape(summary).replace(chr(10), '<br>')}</div>" if summary else ""
    video_html = f"<h2>Annotated video</h2><video controls width=100% src='{video_name}'></video>" if video_name else ""
    doc = f"""<!doctype html><meta charset=utf-8><title>Match report</title>
<style>body{{font-family:system-ui,sans-serif;max-width:960px;margin:2em auto;padding:0 1em;color:#222}}
table{{border-collapse:collapse;width:100%;margin:1em 0}}td,th{{border-bottom:1px solid #ddd;padding:6px;text-align:left}}
.dot{{display:inline-block;width:12px;height:12px;border-radius:6px;margin-right:6px;vertical-align:middle}}
.card{{background:#f6f6f6;padding:1em;border-radius:8px;line-height:1.5}} img{{max-width:100%}} .note{{color:#666;font-size:.9em}}</style>
<h1>Match report</h1>
<p class=note>{stats['duration_min']} minutes analysed · ball detected in {stats['ball_detected_pct']}% of frames ·
all numbers are automatic estimates (v0, image space)</p>
{summary_html}
<h2>Team stats</h2>
<p>{' · '.join(f"⚽ {g['minute']} {html.escape(nm[g['team']])}" + (f" (player #{g['player']})" if g['player'] is not None else '') for g in stats.get('goals', [])) or 'No goals detected'}</p>
<table><tr><th></th><th><span class=dot style='background:{colors[0]}'></span>{html.escape(nm[0])}</th><th><span class=dot style='background:{colors[1]}'></span>{html.escape(nm[1])}</th></tr>{rows}</table>
<img src="data:image/png;base64,{imgs['possession']}"><img src="data:image/png;base64,{imgs['passes']}">
{video_html}
{"<h2>Team shape</h2><p class=note>Average positions with and without the ball (attacking left to right). Dashed line = average depth of the back four from their own goal.</p>" + "".join(f"<img src='data:image/png;base64,{b}'>" for b in team_imgs) if team_imgs else ""}
{"<h2>Player maps</h2><p class=note>One card per position in the team's shape (tracker fragments merged by formation role). Heat map · passes (red = lost) · shots.</p>" + "".join(f"<h3>{html.escape(t)}</h3><img src='data:image/png;base64,{b}'>" for t, b in cards) if cards else ""}
<h2>Players (by tracker id)</h2>
<p class=note>v0 has no jersey-number recognition: one real player can appear under several ids.</p>
<table><tr><th></th><th>id</th><th>team</th><th>touches</th><th>passes</th><th>received</th><th>lost</th><th>tracked</th></tr>{prow}</table>
"""
    path.write_text(doc, encoding="utf-8")
