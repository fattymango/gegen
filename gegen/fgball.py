"""Ball candidates from a fixed camera (gegen.rig): small moving blobs the detector misses.

Far from a low mast the ball is 4-5 px; the detector rarely fires on it. With the camera fixed, anything moving
stands out against the median of the frames around it. A candidate must be about a ball's size for where it is on
the pitch, roundish, on the pitch, and not on a player (a ball at someone's feet is found through him). Blobs that
form a moving chain over several frames, the way a passed ball does, get a confidence the ball path takes; lone
blobs (flicker, shadow edges) get one below its "no ball" cost, so they can only bridge.
Rig test match, 120-180 s: 81% of the loose balls the detector did find also have a candidate here.
"""
import cv2
import numpy as np
import pandas as pd

DIFF = 22            # grey levels a pixel must differ from the background to be moving
BG_SPAN_S = 20.0     # background: median of the past this many seconds of frames...
BG_STEP_S = 2.0      # ...one per this many seconds
BG_EVERY_S = 4.0     # recomputed this often
SIZE = (0.4, 2.2)    # blob size as a share of a ball's expected size there
CHAIN_MIN = 4        # analysed frames a moving chain must last
CHAIN_MOVE_M = 1.0   # ...and how far it must travel overall (metres)
CHAIN_CONF = 0.3     # confidence given to chained candidates (the detector's own are kept as they are)
LONE_CONF = 0.15     # lone candidates: below the path's 'no ball' cost (~0.2)
MAX_SPEED = 35.0     # m/s between analysed frames
BODY_BALLS = 5       # look this many ball sizes below a blob...
BODY_SHARE = 0.25    # ...if that much of it is moving, the blob is the head of a player the detector missed


def expected(pano, L, W, ball_m=0.22, margin=2.0):
    """Per pixel of the panorama: a ball's size in px there, and whether that ground spot is on (or by) the pitch."""
    vv, uu = np.mgrid[0:pano.h, 0:pano.w]
    xy = pano.to_pitch(uu.ravel(), vv.ravel())
    r = np.hypot(xy[:, 0] - pano.C[0], xy[:, 1] - pano.C[1])
    size = (ball_m / np.hypot(r, pano.C[2]) * pano.f).reshape(pano.h, pano.w)
    on = ((xy[:, 0] > -margin) & (xy[:, 0] < L + margin) & (xy[:, 1] > -margin) & (xy[:, 1] < W + margin))
    return np.nan_to_num(size, nan=0.0), on.reshape(pano.h, pano.w)


def blobs(grey, bg, size, on):
    """Ball-sized moving blobs of one frame: (u, v, w, h)."""
    fg = ((cv2.absdiff(grey, bg) > DIFF) & on).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(fg)
    out = []
    for x, y, w, h, a in st[1:]:
        e = size[min(y + h // 2, size.shape[0] - 1), min(x + w // 2, size.shape[1] - 1)]
        if e > 0 and SIZE[0] * e <= max(w, h) <= SIZE[1] * e + 1 and min(w, h) >= 0.4 * max(w, h) and a >= 0.3 * w * h:
            below = fg[y + h + 1:y + h + 1 + int(BODY_BALLS * e), x:x + w]   # a moving body right under it: a head, not the ball
            if below.size and below.mean() > BODY_SHARE:
                continue
            out.append((x + w / 2, y + h / 2, w, h))
    return out


def off_players(c, players, grow=0.3):
    """Candidates not on a player box (widened a little: arms, legs)."""
    keep = np.ones(len(c), bool)
    by = {f: g[["x0", "y0", "x1", "y1"]].to_numpy() for f, g in players.groupby("frame")}
    for i, (f, u, v) in enumerate(zip(c.frame.values, c.u.values, c.v.values)):
        b = by.get(f)
        if b is None:
            continue
        w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
        keep[i] = not ((u > b[:, 0] - grow * w) & (u < b[:, 2] + grow * w) & (v > b[:, 1] - 0.1 * h) & (v < b[:, 3] + 0.15 * h)).any()
    return c[keep]


def chains(c, to_metres, dt):
    """Link candidates frame to frame (nearest within MAX_SPEED); conf CHAIN_CONF for long moving chains."""
    c = c.sort_values("frame").reset_index(drop=True)
    xy = to_metres(c.t.values, c.u.values, c.v.values)
    c["mx"], c["my"] = xy[:, 0], xy[:, 1]
    chain = np.arange(len(c))
    by = {f: g for f, g in c.groupby("frame")}
    frames = sorted(by)
    for f0, f1 in zip(frames, frames[1:]):
        a, b = by[f0], by[f1]
        d = np.hypot(a.mx.values[:, None] - b.mx.values[None], a.my.values[:, None] - b.my.values[None])
        lim = MAX_SPEED * (b.t.iloc[0] - a.t.iloc[0])
        used = set()
        for i in np.argsort(d.min(1)):
            j = int(d[i].argmin())
            if d[i, j] <= lim and j not in used:
                used.add(j)
                chain[b.index[j]] = chain[a.index[i]]
    c["chain"] = chain
    g = c.groupby("chain")
    n = g.frame.transform("size")
    span = g.mx.transform(lambda s: s.max() - s.min()) ** 2 + g.my.transform(lambda s: s.max() - s.min()) ** 2
    c["conf"] = np.where((n >= CHAIN_MIN) & (span >= CHAIN_MOVE_M ** 2), CHAIN_CONF, LONE_CONF)
    return c


def _median(frames):
    """Per-pixel median of a stack of grey frames (on the GPU when there is one: ~50x faster at 4080 x 912)."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.from_numpy(np.stack(frames)).cuda().median(0).values.cpu().numpy()
    except ImportError:
        pass
    return np.median(np.stack(frames), 0).astype(np.uint8)


SHIRT_DIFF = 15      # a torso pixel this different from the background is the player's own (shirt colours)


def shirt(frame, grey, bg, box):
    """Mean Lab colour of the torso pixels that differ from the background: the player's own pixels, whatever the
    grass colour (yellow shirts sit inside the 'green' range on a floodlit 3G pitch and were thrown away)."""
    x0, y0, x1, y1 = box
    h, w = y1 - y0, x1 - x0
    ys, ye, xs, xe = int(y0 + 0.15 * h), int(y0 + 0.55 * h), int(x0 + 0.2 * w), int(x1 - 0.2 * w)
    if ye - ys < 2 or xe - xs < 2 or ys < 0 or xs < 0:
        return (np.nan,) * 3
    m = cv2.absdiff(grey[ys:ye, xs:xe], bg[ys:ye, xs:xe]) > SHIRT_DIFF
    if m.sum() < 4:
        return (np.nan,) * 3
    return tuple(cv2.cvtColor(frame[ys:ye, xs:xe], cv2.COLOR_BGR2Lab)[m].mean(0))


def candidates(video, players, pano, L, W, to_metres, fps, stride, log=print, shirts=None):
    """Ball candidate rows (kind ball_cand, source motion) for every analysed frame of the panorama video. Streams:
    the background is the median of the past BG_SPAN_S of frames, one per BG_STEP_S (a few frames in memory).
    shirts: detection rows (frame, x0..y1) whose shirt colour to measure against the background as well; their
    Lab colours come back in shirts' order as a second result."""
    from collections import deque
    size, on = expected(pano, L, W)
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ring = deque(maxlen=int(BG_SPAN_S / BG_STEP_S) + 1)
    every, sample = int(round(BG_EVERY_S * fps)), int(round(BG_STEP_S * fps))
    rows, bg = [], None
    want = shirts.groupby("frame").groups if shirts is not None else {}
    lab = {}
    for i in range(n):
        if not cap.grab():
            break
        if i % stride and i % sample:
            continue
        grey = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2GRAY)
        if i % sample == 0:
            ring.append(grey)
        if bg is None or i % every == 0:
            bg = _median(list(ring))
        if i % stride == 0 and len(ring) >= 3:
            rows += [dict(frame=i, u=u, v=v, w=w, h=h) for u, v, w, h in blobs(grey, bg, size, on)]
            if shirts is not None and i in want:
                frame = cap.retrieve()[1]
                for k, b in zip(want[i], shirts.loc[want[i], ["x0", "y0", "x1", "y1"]].to_numpy()):
                    lab[k] = shirt(frame, grey, bg, b)
        if i % 2500 == 0:
            log(f"motion ball candidates: frame {i}/{n}")
    cap.release()
    c = pd.DataFrame(rows, columns=["frame", "u", "v", "w", "h"])
    c["t"] = c.frame / fps
    c = off_players(c, players)
    c = chains(c, to_metres, stride / fps)
    n_an = max(n // stride, 1)
    log(f"motion ball candidates: {len(c) / n_an:.1f} per frame, {(c.conf >= CHAIN_CONF).mean():.0%} in moving chains")
    out = pd.DataFrame(dict(frame=c.frame, kind="ball_cand", conf=c.conf, x0=c.u - c.w / 2, y0=c.v - c.h / 2,
                            x1=c.u + c.w / 2, y1=c.v + c.h / 2, t=c.t, source="motion"))
    if shirts is None:
        return out
    cols = pd.DataFrame([lab.get(k, (np.nan,) * 3) for k in shirts.index], index=shirts.index, columns=["L", "A", "B"])
    log(f"shirt colours from moving pixels: {cols.notna().all(1).mean():.0%} of player detections")
    return out, cols
