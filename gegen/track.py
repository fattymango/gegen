"""Stages 1-2.

detect(): RF-DETR on every Nth frame → raw detections + shirt colour + camera motion (slow, GPU; cached as
          detections.parquet and motion.npy).
track():  BoT-SORT with camera-motion compensation over the cached detections (fast; re-run freely).
"""
import cv2
import numpy as np
import pandas as pd
import supervision as sv
from tqdm import tqdm

PERSON, BALL = 1, 37  # COCO ids as used by rfdetr
GREEN_LO, GREEN_HI = (30, 40, 40), (90, 255, 255)


def on_grass(frame, x, y, lo=GREEN_LO, half_w=6, share=0.4):
    """True if the pixels just below (x, y) are mostly pitch green."""
    h, w = frame.shape[:2]
    top = y if half_w == 6 else y - 4
    patch = frame[max(0, top):min(h, y + 8 if half_w == 6 else y + 12), max(0, x - half_w):min(w, x + half_w)]
    if patch.size == 0:
        return False
    return cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), lo, GREEN_HI).mean() > 255 * share


DEFAULT_OK = 0.7   # share of confident players whose ground passes the default band, above which it is kept


def pitch_green(video, dets, n=40):
    """Lower HSV bound of "pitch green" for this video, learned from the ground under confident players.
    Pitches differ: floodlit 3G at night is far less saturated (median S ~33) than grass by day (~160), and sunny
    or dry grass is yellower (hue ~26) than the default band starts (30). The default bound is only ever widened."""
    d = dets[(dets.kind == "player") & (dets.conf > 0.6)]
    cap, samples = cv2.VideoCapture(str(video)), []
    for fr in d.frame.unique()[np.linspace(0, d.frame.nunique() - 1, min(n, d.frame.nunique())).astype(int)]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fr))
        ok, f = cap.read()
        if ok:
            samples.append((f, d[d.frame == fr]))
    cap.release()
    return green_bound(samples)


def green_bound(samples):
    """pitch_green from (frame, confident player rows) pairs."""
    px = []
    for f, rows in samples:
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        for r in rows.itertuples():
            x, y = int((r.x0 + r.x1) / 2), int(r.y1)
            p = hsv[y:y + 8, max(0, x - 6):x + 6].reshape(-1, 3)
            if len(p):
                px.append(np.median(p, 0))
    if len(px) < 50:
        return GREEN_LO
    px = np.array(px)
    ok = ((px >= GREEN_LO) & (px <= GREEN_HI)).all(1).mean()
    if ok >= DEFAULT_OK:   # the default band fits this pitch: keep it (benchmarks unchanged)
        return GREEN_LO
    h, s, v = np.median(px, 0)
    return (int(min(GREEN_LO[0], h - 10)), int(np.clip(0.4 * s, 12, GREEN_LO[1])), int(np.clip(0.4 * v, 20, GREEN_LO[2])))


def on_ground(f, x0, x1, y1, lo):
    """on_grass judged against this video's own green. Floodlit pitches: each player stands on their own dark
    shadow, so look at a patch as wide as the player."""
    if lo[1] >= GREEN_LO[1]:
        return on_grass(f, int((x0 + x1) / 2), int(y1), lo)
    return on_grass(f, int((x0 + x1) / 2), int(y1), lo, half_w=max(6, int(x1 - x0)), share=0.25)


def new_cmc():
    """BoT-SORT's own camera-motion estimator, as BoTSORTTracker builds it by default."""
    from trackers import CMC, CMCConfig
    return CMC(CMCConfig(method="sparseOptFlow", downscale=2))


def torso_color(frame, box):
    """Mean Lab colour of the shirt area, ignoring grass pixels."""
    x0, y0, x1, y1 = box.astype(int)
    h, w = y1 - y0, x1 - x0
    crop = frame[y0 + int(h * 0.2):y0 + int(h * 0.5), x0 + int(w * 0.25):x1 - int(w * 0.25)]
    if crop.size == 0:
        return (np.nan,) * 3
    keep = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), GREEN_LO, GREEN_HI) == 0
    if keep.sum() < 5:
        return (np.nan,) * 3
    return tuple(cv2.cvtColor(crop, cv2.COLOR_BGR2Lab)[keep].mean(axis=0))


def frames(video, stride):
    """Yield (index, frame) for every `stride`-th frame, decoding sequentially (seeking is slow)."""
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for i in tqdm(range(total), unit="f", mininterval=5):
        if not cap.grab():
            break
        if i % stride == 0:
            yield i, cap.retrieve()[1]
    cap.release()


def prefetch(items, n=32):
    """Run a generator in a thread, n items ahead: decoding and camera motion overlap with the GPU."""
    import queue, threading
    q, end = queue.Queue(n), object()

    def fill():
        try:
            for x in items:
                q.put(x)
        except BaseException as e:   # surfaced in the consumer
            q.put(e)
        q.put(end)
    threading.Thread(target=fill, daemon=True).start()
    while (x := q.get()) is not end:
        if isinstance(x, BaseException):
            raise x
        yield x


def spans(w, k, overlap=0.12):
    """k side-by-side tiles (x0, x1) across a picture w px wide, overlapping so a player on a seam is whole in one."""
    if k <= 1:
        return [(0, w)]
    tw = int(w / (k - (k - 1) * overlap))
    return [(int(x), int(x) + tw) for x in np.linspace(0, w - tw, k)]


def merge_regions(parts, w, h, nms=0.5, edge=3):
    """Tile detections [((x0, y0, x1, y1), sv.Detections in tile px)] -> one sv.Detections in picture px (w x h). A box
    touching a tile edge inside the picture is a cut-off player (the next tile has him whole): dropped before the
    overlap NMS."""
    keep = []
    for (x0, y0, x1, y1), d in parts:
        xy = d.xyxy.copy()
        cut = (((xy[:, 0] < edge) & (x0 > 0)) | ((xy[:, 2] > x1 - x0 - edge) & (x1 < w))
               | ((xy[:, 1] < edge) & (y0 > 0)) | ((xy[:, 3] > y1 - y0 - edge) & (y1 < h)))
        xy[:, [0, 2]] += x0
        xy[:, [1, 3]] += y0
        d = d[~cut]
        d.xyxy = xy[~cut]
        d.metadata = {}   # rfdetr attaches each tile's own image: merge() refuses differing metadata
        keep.append(d)
    return sv.Detections.merge(keep).with_nms(threshold=nms, class_agnostic=False)


def detector(batch=4, person_min=0.2, ball_min=0.1, resolution=None, weights=None, fast=False, tiles=1, layout=None):
    """The RF-DETR model as infer(frames) -> one sv.Detections per frame, and its (ball, person) class ids.
    frames: a list of BGR pictures, or GPU frames (B, 3, H, W) RGB 0..255 (gegen.onepass: no trip through the CPU).
    tiles: split each frame into this many side-by-side tiles, each detected at full resolution (wide panoramas).
    layout: instead of tiles, [(region (x0, y0, x1, y1), TensorRT engine path)]: each region resized to its engine's
    input shape (gegen.onepass: the same tiles, ~1.7x faster per tile than compiled PyTorch)."""
    from rfdetr import RFDETRMedium
    import torch
    # fine-tuned football model (classes football=0, player=1) vs. generic COCO (person=1, sports ball=37)
    ids = (0, 1) if weights else (BALL, PERSON)
    if layout:
        return _layout_infer(layout, min(person_min, ball_min)), ids
    kw = {k: v for k, v in dict(resolution=resolution, pretrain_weights=weights).items() if v}
    model = RFDETRMedium(**kw)
    predict = model.predict
    fast = fast and torch.cuda.is_available()   # half precision is a GPU speed-up only
    if fast:   # half precision, compiled for a fixed batch: ~10x faster detection on an RTX 3060 Ti, same boxes (99.9%)
        predict = model.inference(batch_size=batch, dtype=torch.float16).predict

    def infer(frames):
        gpu = isinstance(frames, torch.Tensor)
        w = frames.shape[-1] if gpu else frames[0].shape[1]
        sp = spans(w, tiles)
        if gpu:
            imgs = [(f[:, :, a:b].float() / 255).clamp(0, 1) for f in frames for a, b in sp]
        else:
            imgs = [f[:, a:b, ::-1].copy() for f in frames for a, b in sp]
        out = []
        for k in range(0, len(imgs), batch):
            chunk = imgs[k:k + batch]
            n = len(chunk)
            chunk += [chunk[-1]] * (batch - n) if fast else []   # compiled batch size is fixed: pad the last batch
            dets = predict(chunk, threshold=min(person_min, ball_min), include_source_image=False)
            out += (dets if isinstance(dets, list) else [dets])[:n]
        if len(sp) == 1:
            return out
        h = frames.shape[-2] if gpu else frames[0].shape[0]
        return [merge_regions([((a, 0, b, h), d) for (a, b), d in zip(sp, out[i * len(sp):(i + 1) * len(sp)])], w, h)
                for i in range(len(frames))]
    return infer, ids


def _layout_infer(layout, threshold):
    """detector()'s infer for a region layout (GPU frames only)."""
    from rfdetr import RFDETRInference
    engines = {}
    for _, path in layout:
        if path not in engines:
            engines[path] = RFDETRInference(path)
    batch = {p: e.runtime_info["batch_size"] for p, e in engines.items()}

    def infer(frames):
        h, w = frames.shape[-2:]
        crops = {p: [] for p in engines}   # engine -> [(frame, region index, crop)]
        for i, f in enumerate(frames):
            for r, ((x0, y0, x1, y1), p) in enumerate(layout):
                crops[p].append((i, r, (f[:, y0:y1, x0:x1].float() / 255).clamp(0, 1)))
        got = {}
        for p, items in crops.items():
            b = batch[p]
            for k in range(0, len(items), b):
                chunk = items[k:k + b]
                imgs = [c for _, _, c in chunk]
                imgs += [imgs[-1]] * (b - len(imgs))   # fixed batch engine: pad
                dets = engines[p].predict(imgs, threshold=threshold, include_source_image=False)
                for (i, r, _), d in zip(chunk, dets if isinstance(dets, list) else [dets]):
                    got[i, r] = d
        return [merge_regions([(layout[r][0], got[i, r]) for r in range(len(layout))], w, h) for i in range(len(frames))]
    return infer


def frame_rows(i, f, d, ids, lo, person_min=0.2, max_balls=5):
    """Detection rows of frame i (BGR picture f, sv.Detections d): ball candidates, and players with their shirt
    colour and whether they stand on the pitch (lo: this video's lower green bound)."""
    ball_id, person_id = ids
    rows = []
    balls = d[d.class_id == ball_id]
    for k in np.argsort(-balls.confidence)[:max_balls]:
        x0, y0, x1, y1 = balls.xyxy[k]
        rows.append(dict(frame=i, kind="ball_cand", conf=balls.confidence[k], x0=x0, y0=y0, x1=x1, y1=y1))
    people = d[(d.class_id == person_id) & (d.confidence >= person_min)]
    for box, conf in zip(people.xyxy, people.confidence):
        L, A, B = torso_color(f, box)
        rows.append(dict(frame=i, kind="player", conf=conf, x0=box[0], y0=box[1], x1=box[2], y1=box[3],
                         L=L, A=A, B=B, grass=on_grass(f, int((box[0] + box[2]) / 2), int(box[3])),
                         ground=on_ground(f, box[0], box[2], box[3], lo)))
    return rows


def confident(frames, dets, ids):
    """(frame, confident player rows) pairs for green_bound."""
    return [(f, pd.DataFrame(d.xyxy[(d.class_id == ids[1]) & (d.confidence > 0.6)], columns=["x0", "y0", "x1", "y1"]))
            for f, d in zip(frames, dets)]


def detect(video, stride=2, batch=4, person_min=0.2, ball_min=0.1, max_balls=5, resolution=None, weights=None, fast=False, tiles=1):
    """Store generously (low thresholds, all ball candidates, grass flag) so later stages can be tuned
    from the cache without re-running the GPU. tiles: split each frame into this many side-by-side tiles, each
    detected at full resolution (wide panoramas, gegen.rig)."""
    fps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS)
    infer, ids = detector(batch, person_min, ball_min, resolution, weights, fast, tiles)
    rows, buf, motion, cmc = [], [], [], new_cmc()

    # this video's pitch green, from a first look at frames across the whole match (as pitch_green does)
    cap = cv2.VideoCapture(str(video))
    total, samples = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), []
    for fr in np.unique(np.linspace(0, max(0, total - 1) // stride, 40).astype(int) * stride):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fr))
        ok, f = cap.read()
        if ok:
            samples.append(f)
    cap.release()
    looks = [d for k in range(0, len(samples), batch) for d in infer(samples[k:k + batch])]
    lo = green_bound(confident(samples, looks, ids))
    print(f"pitch colour: lower HSV bound {lo}")

    def flush():
        for (i, f), d in zip(buf, infer([f for _, f in buf])):
            rows.extend(frame_rows(i, f, d, ids, lo, person_min, max_balls))
        buf.clear()

    # the camera follow BoT-SORT needs, so tracking never decodes the video again
    for i, f, m in prefetch((i, f, cmc.estimate(f)) for i, f in frames(video, stride)):
        motion.append(m)
        buf.append((i, f))
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    df = pd.DataFrame(rows)
    df["t"] = df.frame / fps
    return df, fps, np.array(motion, dtype=np.float32)


def grow(xyxy, min_w=0, min_h=0):
    """Boxes widened / heightened about their centre to at least min_w x min_h px. Only for matching: a far player is
    ~12 px wide and moves ~9 px between analysed frames, so his boxes barely overlap and BoT-SORT starts a new track."""
    b = np.asarray(xyxy, float).copy()
    for lo, hi, m in ((0, 2, min_w), (1, 3, min_h)):
        pad = np.clip(m - (b[:, hi] - b[:, lo]), 0, None) / 2
        b[:, lo] -= pad
        b[:, hi] += pad
    return b


def track(video, dets, fps, stride, person_conf=0.35, motion=None, min_box=(0, 0)):
    """BoT-SORT over cached player detections. With the camera motion and ground check saved by detect() it never
    touches the video; older caches decode it again for both. Returns tracked players only (balls: ball.path).
    min_box: (w, h) px small boxes are grown to for matching only (wide panoramas: tiny far players, gegen.rig)."""
    from trackers import BoTSORTTracker
    tracker = BoTSORTTracker(frame_rate=fps / stride, lost_track_buffer=round(3 * fps / stride),
                             track_activation_threshold=0.4, high_conf_det_threshold=0.5)
    players = dets[(dets.kind == "player") & (dets.conf >= person_conf)].reset_index(drop=True)
    cached = motion is not None and "ground" in players
    if cached:
        players = players[players.ground.astype(bool)]
        steps = ((k * stride, None) for k in range(len(motion)))   # the k-th sampled frame, as frames() yields them
    else:
        lo = pitch_green(video, players)
        print(f"pitch colour: lower HSV bound {lo}")
        steps = frames(video, stride)
    by_frame = dict(tuple(players.groupby("frame")))
    ids = np.full(len(dets), -1)
    for k, (i, f) in enumerate(steps):
        g = by_frame.get(i)
        if g is not None and not cached:   # on the pitch, judged against this video's own green
            g = g[[on_ground(f, r.x0, r.x1, r.y1, lo) for r in g.itertuples()]]
        if g is None or g.empty:
            d = sv.Detections.empty()
            d.data["row"] = np.array([], dtype=int)
        else:
            d = sv.Detections(xyxy=grow(g[["x0", "y0", "x1", "y1"]].values, *min_box), confidence=g.conf.values,
                              class_id=np.full(len(g), PERSON), data={"row": g.index.values})
        out = tracker.update(d, cmc_transform=motion[k]) if cached else tracker.update(d, f)
        if len(out):
            keep = out.tracker_id >= 0
            ids[out.data["row"][keep]] = out.tracker_id[keep]
    players = players.assign(id=ids[players.index.values])
    players = players[players.id >= 0].copy()
    players["x"] = (players.x0 + players.x1) / 2
    players["y"] = players.y1
    return players.reset_index(drop=True)
