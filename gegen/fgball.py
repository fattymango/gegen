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


PLAYER_M = 1.75      # a standing player's height (m): how tall he should look wherever his feet are


def expected(pano, L, W, ball_m=0.22, margin=2.0):
    """Per pixel of the panorama (as a ground point): a ball's size there in px, whether it is on (or by) the pitch,
    and how tall a standing player whose feet are there looks (px; ~30 on the far touchline, 150+ near the mast)."""
    vv, uu = np.mgrid[0:pano.h, 0:pano.w]
    xy = pano.to_pitch(uu.ravel(), vv.ravel())
    r = np.hypot(xy[:, 0] - pano.C[0], xy[:, 1] - pano.C[1])
    size = (ball_m / np.hypot(r, pano.C[2]) * pano.f).reshape(pano.h, pano.w)
    on = ((xy[:, 0] > -margin) & (xy[:, 0] < L + margin) & (xy[:, 1] > -margin) & (xy[:, 1] < W + margin))
    head, _ = pano.project(None, np.nan_to_num(xy), z=-PLAYER_M)
    tall = np.where(np.isfinite(xy).all(1), vv.ravel() - head[:, 1], 0.0).reshape(pano.h, pano.w)
    return np.nan_to_num(size, nan=0.0), on.reshape(pano.h, pano.w), np.clip(tall, 0, None)


SIZE_RANGE = (0.45, 1.7)      # a player box this many times the expected height for where his feet are (crouching
                              # to stretching): outside it the box is not a player standing there
CONF_FAR, CONF_NEAR = 0.2, 0.35   # detection confidence kept: down to 0.2 where players look small...
TALL_FAR, TALL_NEAR = 30, 90      # ...(expected height <= 30 px), the usual 0.35 from 90 px


def at(img, u, v):
    """img values at pixels (u, v), clipped to the picture."""
    h, w = img.shape
    return img[np.clip(np.asarray(v, int), 0, h - 1), np.clip(np.asarray(u, int), 0, w - 1)]


def size_ok(dets, tall):
    """Player detections that fit their place: height within SIZE_RANGE of a player standing there, and confidence
    above a bar that drops where players are small (far side: few pixels, the detector is less sure)."""
    e = at(tall, (dets.x0 + dets.x1) / 2, dets.y1 - 1)
    ratio = (dets.y1 - dets.y0) / np.maximum(e, 1)
    bar = np.interp(e, [TALL_FAR, TALL_NEAR], [CONF_FAR, CONF_NEAR])
    return (e > 0) & (ratio >= SIZE_RANGE[0]) & (ratio <= SIZE_RANGE[1]) & (dets.conf >= bar)


BALL_SIZE_RANGE = (0.5, 3.0)   # detector ball box vs the ball's expected size where it is (boxes run loose)
BALL_FAR_PX = 8                # where the ball is expected this small or smaller...
BALL_FAR_BOOST = 1.5           # ...a right-sized detection's confidence is raised this much (capped at BALL_BOOST_MAX)
BALL_BOOST_MAX = 0.5


def ball_sized(cands, size, on=None):
    """The detector's ball candidates judged by size for their place: wrong-sized ones dropped (a head, a light, a
    ball-like patch far bigger or smaller than a ball there); right-sized ones where the ball is a few pixels get a
    confidence boost, since that is where the detector is least sure. Motion candidates are already size-checked."""
    c = cands.copy()
    e = at(size, (c.x0 + c.x1) / 2, (c.y0 + c.y1) / 2)
    ratio = np.maximum(c.x1 - c.x0, c.y1 - c.y0) / np.maximum(e, 0.5)
    keep = (e > 0) & (ratio >= BALL_SIZE_RANGE[0]) & (ratio <= BALL_SIZE_RANGE[1])
    if on is not None:   # on the pitch (2 m margin): a spectator's bald head by the touchline passed the size test and
        keep &= at(on.astype(np.float32), (c.x0 + c.x1) / 2, (c.y0 + c.y1) / 2) > 0.5   # took the ball path through a shot
    far = keep & (e <= BALL_FAR_PX)
    c.loc[far, "conf"] = np.minimum(c.loc[far, "conf"] * BALL_FAR_BOOST, np.maximum(c.loc[far, "conf"], BALL_BOOST_MAX))
    return c[keep]


PEOPLE_DIFF = 18     # grey levels: moving pixels for whole silhouettes (a little looser than for the ball)
PEOPLE_SIZE = (0.6, 1.5)   # silhouette height vs a standing player there
PEOPLE_ASPECT = (0.15, 0.8)   # width / height: a shadow on the grass is flat and wide, two players side by side too wide
PEOPLE_CONF = 0.4    # confidence given to a silhouette the detector missed
PEOPLE_COVERED = 0.25   # a silhouette overlapping a detection box by this share (of either) is that player already


def people(grey, bg, tall, on, boxes, inside):
    """Player-shaped moving silhouettes no detection covers: (x0, y0, x1, y1)."""
    fg = ((cv2.absdiff(grey, bg) > PEOPLE_DIFF) & on).astype(np.uint8)
    # speckle first: a mast that sways a pixel or two lights up the grass texture, and closing glued that into
    # player-sized blobs on empty grass (ghost players on the two-lens Vole spor clip)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(fg)
    out = []
    for x, y, w, h, a in st[1:]:
        if h < 12:
            continue
        e = at(tall, x + w / 2, y + h - 1)
        if not (e > 0 and PEOPLE_SIZE[0] * e <= h <= PEOPLE_SIZE[1] * e and PEOPLE_ASPECT[0] <= w / h <= PEOPLE_ASPECT[1]
                and a >= 0.25 * w * h):
            continue
        if not inside[min(y + h - 1, inside.shape[0] - 1), min(x + w // 2, inside.shape[1] - 1)]:
            continue   # feet off the pitch: a coach, a substitute, a linesman's flag
        if len(boxes):
            # covered if it overlaps a detection much: a silhouette often carries the player's long floodlight shadow
            # below his feet, so its own 'feet' sit metres nearer the camera than his (a second dot for one player)
            iw = np.clip(np.minimum(boxes[:, 2], x + w) - np.maximum(boxes[:, 0], x), 0, None)
            ih = np.clip(np.minimum(boxes[:, 3], y + h) - np.maximum(boxes[:, 1], y), 0, None)
            inter = iw * ih
            area_b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            if ((inter >= PEOPLE_COVERED * w * h) | (inter >= PEOPLE_COVERED * area_b)).any():
                continue
        out.append((x, y, x + w, y + h))
    return out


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


def _median(frames, masks=None, gpu=True):
    """Per-pixel median of a stack of grey frames, leaving out masked pixels (detected players: one standing still
    for half the span otherwise became 'background', and the grass he left looked like a player for seconds).
    Pixels masked in every frame take the plain median. On the GPU when there is one (~50x faster at 4080 x 912)."""
    try:
        import torch
        if gpu and torch.cuda.is_available():
            x = torch.from_numpy(np.stack(frames)).cuda()
            plain = x.median(0).values
            if masks is None:
                return plain.cpu().numpy()
            xf = x.float()
            xf[torch.from_numpy(np.stack(masks)).cuda()] = float("nan")
            m = xf.nanmedian(0).values
            return torch.where(torch.isnan(m), plain.float(), m).round().byte().cpu().numpy()
    except ImportError:
        pass
    x = np.stack(frames)
    plain = np.median(x, 0)
    if masks is None:
        return plain.astype(np.uint8)
    xf = np.where(np.stack(masks), np.nan, x.astype(np.float32))
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmedian(xf, 0)
    return np.where(np.isnan(m), plain, m).round().astype(np.uint8)


def box_mask(shape, boxes, grow=0.2):
    """Where the detected players are (boxes widened a little: arms, legs, the shadow at their feet)."""
    m = np.zeros(shape, bool)
    for x0, y0, x1, y1 in np.asarray(boxes, float).reshape(-1, 4):
        dw, dh = grow * (x1 - x0), 0.5 * grow * (y1 - y0)
        m[max(0, int(y0 - dh)):int(y1 + dh) + 1, max(0, int(x0 - dw)):int(x1 + dw) + 1] = True
    return m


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


class Scanner:
    """The background pass one frame at a time, in order: frames the pass reads go to step()."""

    def __init__(self, pano_params, L, W, fps, stride, gpu=True):
        from collections import deque
        from .rig import Pano
        pano = Pano(pano_params)
        self.size, self.on, self.tall = expected(pano, L, W)
        self.inside = expected(pano, L, W, margin=-0.3)[1]   # the pitch itself, a little inside the lines: silhouettes' feet
        self.every, self.sample = int(round(BG_EVERY_S * fps)), int(round(BG_STEP_S * fps))
        self.stride = stride
        self.ring = deque(maxlen=int(BG_SPAN_S / BG_STEP_S) + 1)
        self.bg = None
        self.med = lambda fr, ms=None: _median(fr, ms, gpu)

    def wants(self, i):
        return i % self.stride == 0 or i % self.sample == 0

    def step(self, i, grey, frame, ids=(), boxes=None, find_people=False, emit=True):
        """Frame i (grey picture; frame() gives its BGR picture when needed): (ball blob rows, {row id: shirt Lab}
        for the boxes, missed silhouettes). emit=False only warms the background up."""
        if i % self.sample == 0:
            self.ring.append((grey, box_mask(grey.shape, boxes if boxes is not None else np.zeros((0, 4)))))
        if self.ring and (self.bg is None or i % self.every == 0):
            self.bg = self.med([g for g, _ in self.ring], [m for _, m in self.ring])
        rows, lab, found = [], {}, []
        if not emit or i % self.stride or len(self.ring) < 3:
            return rows, lab, found
        bg = self.bg
        rows = [dict(frame=i, u=u, v=v, w=w, h=h) for u, v, w, h in blobs(grey, bg, self.size, self.on)]
        boxes = np.zeros((0, 4)) if boxes is None else boxes
        for k, bx in zip(ids, boxes):
            lab[k] = shirt(frame(), grey, bg, bx)
        if find_people:
            for bx in people(grey, bg, self.tall, self.on, boxes, self.inside):
                found.append(dict(frame=i, x0=bx[0], y0=bx[1], x1=bx[2], y1=bx[3], **dict(zip("LAB", shirt(frame(), grey, bg, bx)))))
        return rows, lab, found


def _scan(video, pano_params, L, W, fps, stride, f0, f1, want, find_people, gpu=True):
    """Frames f0..f1 of the panorama video: ball blobs, shirt colours of the detection boxes in want ({frame:
    (row ids, boxes)}), and missed silhouettes. Starts BG_SPAN_S early so the background is ready at f0."""
    sc = Scanner(pano_params, L, W, fps, stride, gpu)
    start = max(0, f0 - int(BG_SPAN_S * fps))
    start -= start % sc.sample   # on a background sample, as a scan from frame 0 would be
    cap = cv2.VideoCapture(str(video))
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    rows, lab, found = [], {}, []
    for i in range(start, f1):
        if not cap.grab():
            break
        if not sc.wants(i):
            continue
        grey = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2GRAY)
        ids, boxes = want.get(i, ((), np.zeros((0, 4))))
        r, lb, fd = sc.step(i, grey, lambda: cap.retrieve()[1], ids, boxes, find_people, emit=i >= f0)
        rows += r
        lab.update(lb)
        found += fd
    cap.release()
    return rows, lab, found


SCAN_WORKERS = 6   # time ranges scanned side by side (the pass decodes the whole panorama: 32 min on one core for a half)


def candidates(video, players, pano, L, W, to_metres, fps, stride, log=print, shirts=None, find_people=False, workers=None):
    """Ball candidate rows (kind ball_cand, source motion) for every analysed frame of the panorama video. Streams:
    the background is the median of the past BG_SPAN_S of frames, one per BG_STEP_S (a few frames in memory); the
    video is cut into time ranges scanned in parallel processes (each starts BG_SPAN_S early: same result).
    shirts: detection rows (frame, x0..y1) whose shirt colour to measure against the background as well; their
    Lab colours come back in shirts' order as a second result. find_people: also player-shaped moving silhouettes
    none of shirts' boxes cover (third result: player rows, source motion; needs shirts = all player detections)."""
    import os
    from concurrent.futures import ProcessPoolExecutor
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    want = {}
    if shirts is not None:
        for f, idx in shirts.groupby("frame").groups.items():
            want[int(f)] = (np.asarray(idx), shirts.loc[idx, ["x0", "y0", "x1", "y1"]].to_numpy())
    k = max(1, min(workers or SCAN_WORKERS, (os.cpu_count() or 2) - 1, n // int(60 * fps) or 1))
    edges = np.linspace(0, n, k + 1).astype(int)
    edges[1:-1] -= edges[1:-1] % stride   # ranges start on an analysed frame
    jobs = [(str(video), pano.params, L, W, fps, stride, int(a), int(b), {f: v for f, v in want.items() if a <= f < b},
             find_people, k == 1) for a, b in zip(edges[:-1], edges[1:])]
    log(f"motion pass: {n} frames in {k} parallel ranges")
    if k == 1:
        parts = [_scan(*jobs[0])]
    else:
        with ProcessPoolExecutor(max_workers=k) as ex:
            parts = list(ex.map(_scan, *zip(*jobs)))
    rows = [r for part in parts for r in part[0]]
    lab = {key: v for part in parts for key, v in part[1].items()}
    found = [r for part in parts for r in part[2]]
    return finish(rows, lab, found, players, shirts, to_metres, fps, stride, n, find_people, log)


def finish(rows, lab, found, players, shirts, to_metres, fps, stride, n, find_people, log=print):
    """The background pass's per-frame results -> candidates()'s results. n: frames in the video."""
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
    if not find_people:
        return out, cols
    extra = pd.DataFrame(found, columns=["frame", "x0", "y0", "x1", "y1", "L", "A", "B"]).assign(
        kind="player", conf=PEOPLE_CONF, grass=True, ground=True, source="motion")
    extra["t"] = extra.frame / fps
    log(f"players the detector missed, from moving silhouettes: {len(extra) / n_an:.2f} per frame")
    return out, cols, extra
