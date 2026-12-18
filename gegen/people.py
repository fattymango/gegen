"""Whole-match people for a run: who each tracked player is all match, and where he is when off camera.

python -m gegen.people RUN_DIR VIDEO   -> RUN_DIR/people.parquet (identity + off-camera timeline), people.json (distances)

Steps: crops of every track piece (biggest boxes, spread in time) -> DINOv2-small fingerprints with the shirt middle
blurred (numbers must not matter: most leagues don't wear them) -> a small projection trained on this match alone
(same piece = same person, teammates on screen together = different) -> identity.assign_clustered -> offcam.timeline.
Needs facebook/dinov2-small in the Hugging Face cache. CPU: ~25 min, < 2 GB RAM for 15 minutes of Veo footage.
Sunday (team 1 vs shirt numbers read by eye): ~85-98% of joined pairs are the same player, ~70% of true pairs joined.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CROPS_PER_PIECE = 40
EMB_W, EMB_H = 112, 224     # person-shaped input, multiple of DINOv2's 14 px patch
TRAIN_STEPS = 1500
ENSEMBLE = 5
DECODERS = 3


def crop_fingerprints(tracks, video, k=CROPS_PER_PIECE, batch=128):
    """Per tracker piece up to k crops (the biggest box in each of k time slices), fingerprinted in batches as the
    video is read: only the 768-d vectors are kept (all crops at once would be ~1.6 GB for 15 minutes).
    Returns (index DataFrame: id, t, team; fingerprints)."""
    import cv2
    p = tracks[(tracks.kind == "player") & (tracks.team >= 0)].assign(h=lambda d: d.y1 - d.y0)
    pick = []
    for _, g in p.sort_values("t").groupby("id"):
        n = min(k, len(g))
        bounds = np.linspace(0, len(g), n + 1).astype(int)
        pick += [g.iloc[a:b].h.idxmax() for a, b in zip(bounds, bounds[1:]) if b > a]
    sel = p.loc[pick]
    want = sel.groupby("frame").groups
    model = _dino()
    frames = sorted(want)

    def part(fr):   # one stretch of the video: its own decoder, crops fingerprinted in batches as they come
        rows, buf, out = [], [], []
        cap, f, last, todo = cv2.VideoCapture(str(video)), fr[0], fr[-1], set(fr)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        while f <= last and cap.grab():
            if f in todo:
                im = cap.retrieve()[1]
                H, W = im.shape[:2]
                for r in sel.loc[want[f]].itertuples():
                    w, h = r.x1 - r.x0, r.y1 - r.y0
                    c = im[int(max(r.y0 - 0.05 * h, 0)):int(min(r.y1 + 0.02 * h, H)), int(max(r.x0 - 0.1 * w, 0)):int(min(r.x1 + 0.1 * w, W))]
                    if c.size:
                        buf.append(cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2RGB), (EMB_W, EMB_H), interpolation=cv2.INTER_CUBIC))
                        rows.append(dict(id=r.id, t=r.t, team=int(r.team)))
                if len(buf) >= batch:
                    out.append(fingerprints(buf, model)); buf = []
            f += 1
        cap.release()
        if buf:
            out.append(fingerprints(buf, model))
        return rows, out

    # decoding every frame up to the last crop was most of this step: a few decoders side by side, in frame order
    from concurrent.futures import ThreadPoolExecutor
    n = max(1, min(DECODERS, len(frames) // 200))
    with ThreadPoolExecutor(n) as ex:
        parts = list(ex.map(part, [list(a) for a in np.array_split(frames, n)]))
    rows = [r for p_, _ in parts for r in p_]
    out = [e for _, o in parts for e in o]
    return pd.DataFrame(rows), np.vstack(out)


def blur_numbers(im):
    """Hide the shirt middle where numbers sit: the look must come from build, hair, skin, shorts, socks, boots."""
    import cv2
    im = im.copy()
    h, w = im.shape[:2]
    y0, y1, x0, x1 = int(0.14 * h), int(0.52 * h), int(0.15 * w), int(0.85 * w)
    im[y0:y1, x0:x1] = cv2.blur(im[y0:y1, x0:x1], (max(3, w // 3) | 1, max(3, h // 6) | 1))
    return im


def _dino():
    import torch
    from transformers import AutoModel
    m = AutoModel.from_pretrained("facebook/dinov2-small").eval()
    return m.to("cuda") if torch.cuda.is_available() else m   # GPU: this stage 495 -> 205 s on 10 min (RTX 3060 Ti)


def fingerprints(ims, m, batch=64):
    """DINOv2-small: [CLS, mean patch] per crop (numbers blurred), unit length (768-d)."""
    import torch
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    out = []
    for i in range(0, len(ims), batch):
        x = np.stack([(blur_numbers(im) / 255.0 - mean) / std for im in ims[i:i + batch]]).transpose(0, 3, 1, 2)
        with torch.no_grad():
            h = m(pixel_values=torch.tensor(x, dtype=m.dtype, device=m.device)).last_hidden_state.float()
        out.append(torch.nn.functional.normalize(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1), dim=1).cpu().numpy())
    return np.vstack(out)


def train_projection(idx, E, steps=TRAIN_STEPS, seed=0):
    """64-d look where crops of one piece are close and teammates on screen together far (triplet loss).
    Returns per-crop unit vectors."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fr = idx.groupby("id").agg(team=("team", "first"), t0=("t", "min"), t1=("t", "max"))
    crops = {f: g.index.values for f, g in idx.reset_index(drop=True).groupby("id")}
    neg = {f: fr[(fr.team == A.team) & (fr.t0 < A.t1) & (A.t0 < fr.t1) & (fr.index != f)].index.values for f, A in fr.iterrows()}
    pieces = [f for f in crops if len(crops[f]) >= 2 and len(neg[f])]
    # flat arrays so a whole batch of triplets is drawn at once (drawing them one by one was half this stage's time)
    ids = list(crops)
    pos = {f: k for k, f in enumerate(ids)}
    flat = np.concatenate([crops[f] for f in ids])
    cnt = np.array([len(crops[f]) for f in ids])
    start = np.r_[0, np.cumsum(cnt)[:-1]]
    pk = np.array([pos[f] for f in pieces], dtype=int)
    nflat = np.concatenate([[pos[g] for g in neg[f]] for f in pieces]) if pieces else np.zeros(0, int)
    ncnt = np.array([len(neg[f]) for f in pieces])
    nstart = np.r_[0, np.cumsum(ncnt)[:-1]] if pieces else ncnt
    X = torch.tensor(E)
    proj = torch.nn.Sequential(torch.nn.Linear(E.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, 64))
    opt = torch.optim.Adam(proj.parameters(), 1e-3, weight_decay=1e-4)
    emb = lambda x: torch.nn.functional.normalize(proj(x), dim=1)
    for _ in range(steps if pieces else 0):
        k = rng.integers(len(pieces), size=256)
        u, c = pk[k], cnt[pk[k]]
        i = rng.integers(c)
        j = (i + 1 + rng.integers(c - 1)) % c   # a second, different crop of the same piece
        g = nflat[nstart[k] + rng.integers(ncnt[k])]   # a teammate on screen at the same time
        a, p, q = flat[start[u] + i], flat[start[u] + j], flat[start[g] + rng.integers(cnt[g])]
        A, P_, N = emb(X[a]), emb(X[p]), emb(X[q])
        loss = torch.relu(0.3 - (A * P_).sum(1) + (A * N).sum(1)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return emb(X).numpy()


def looks(idx, Z):
    """{tracker id: unit mean look}."""
    out = {}
    for f, g in idx.reset_index(drop=True).groupby("id"):
        m = Z[g.index.values].mean(0)
        out[f] = m / np.linalg.norm(m)
    return out


def run(run_dir, video, log=print):
    from . import identity as I, offcam as O, pitch as P
    run_dir = Path(run_dir)
    tracks = pd.read_parquet(run_dir / "tracks.parquet")
    pz = json.loads((run_dir / "pitch.json").read_text()) if (run_dir / "pitch.json").exists() else dict(L=P.L, W=P.W)
    log("crops and fingerprints...")
    idx, E = crop_fingerprints(tracks, video)
    log(f"{len(idx)} crops; training the look-alike on this match ({ENSEMBLE} models)...")
    # several models averaged (cosine of the stacked unit vectors = mean cosine): one model's result swings with its seed
    Z = np.hstack([train_projection(idx, E, seed=s) for s in range(ENSEMBLE)]) / np.sqrt(ENSEMBLE)
    df = I.assign_clustered(tracks, looks(idx, Z))
    if (run_dir / "detections.parquet").exists() and (run_dir / "camera.parquet").exists():   # dropped detections
        df = O.extend_pieces(df, pd.read_parquet(run_dir / "detections.parquet"), pd.read_parquet(run_dir / "camera.parquet"),
                             np.load(run_dir / "camera_C.npy"), L=pz["L"], W=pz["W"])
    df, tl = O.timeline_claimed(df, pz["L"], pz["W"])
    if (run_dir / "camera.parquet").exists():   # estimates never inside the picture: there he would have been seen
        tl = O.keep_out_of_view(tl, pd.read_parquet(run_dir / "camera.parquet"), np.load(run_dir / "camera_C.npy"), pz["L"], pz["W"])
    tl = O.drawn(df, O.glide(tl), pz["L"], pz["W"])
    if (run_dir / "camera.parquet").exists():
        tl = O.dashed(tl, pd.read_parquet(run_dir / "camera.parquet"), np.load(run_dir / "camera_C.npy"))
    tl.to_parquet(run_dir / "people.parquet")
    d = O.distances(tl[~tl.drawn]).merge(tl[tl.person >= 0].groupby("person").role.first().rename("role"), left_on="person", right_index=True)
    (run_dir / "people.json").write_text(json.dumps(d.to_dict("records"), indent=1))
    p = df[(df.kind == "player") & (df.team >= 0)]
    log(f"people: {tl[tl.person >= 0].person.nunique()}, player rows given a person {(p.person >= 0).mean():.0%}, seen {tl[~tl.drawn].seen.mean():.0%} of person-time")
    return tl, d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("video", type=Path)
    a = ap.parse_args()
    run(a.run, a.video)
