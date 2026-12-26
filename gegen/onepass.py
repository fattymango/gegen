"""One GPU pass for a two-lens rig (gegen.rig): each frame is stitched, detected and run through the background pass
while the panorama video is encoded beside, instead of render_gpu -> gegen.run detection -> fgball.candidates, which
wrote the panorama and then decoded it twice more. Writes the caches gegen.run picks up (detections.parquet,
meta.json, ball_ / shirts_ / people_motion.parquet), so `gegen.run PANO --out RUN` goes on from tracking.

usage: python -m gegen.onepass RIG.json RUN_DIR --left L1 [L2..] --right R1 [R2..] --pano PANO.mp4 --start S --dur D
                              --offset RIGHT_BEHIND_S
       python -m gegen.onepass PANO_FIT.json RUN_DIR --pano-in VIDEO --dur D     an uploaded panorama (gegen.panocal):
                              read straight into the GPU, nothing to stitch or encode
"""
import argparse
import json
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import fgball as FG
from . import rig as R
from .track import confident, detector, frame_rows, green_bound

WARM_S = FG.BG_SPAN_S   # background samples taken before the start, so the pass is ready at the first frame


def layout(pano, resolution=1344, tiles=3):
    """Regions of the panorama and the model input shape of each: [((x0, y0, x1, y1), (h, w))]: today's side-by-side
    tiles, each resized to resolution x resolution. (Tried: a far strip at full detail and the near part at half,
    ~half the model work, but the model, trained on square pictures, then missed 4% of far and 15% of near players.)"""
    from .track import spans
    return [((a, 0, b, pano.h), (resolution, resolution)) for a, b in spans(pano.w, tiles)]


MAX_BATCH = 6   # crops per engine call: building a batch-8 1344 px engine crashed an 8 GB card (4 tiles x 2 frames)


def engines(regions, weights, resolution, folder, per_call=2, log=print):
    """A TensorRT engine for each input shape of a layout (built once, ~1 min each, kept in folder): [(region, path)].
    Each engine takes the regions of its shape for per_call frames at once."""
    from rfdetr import RFDETRMedium
    folder = Path(folder)
    shapes = {}
    for _, sh in regions:
        shapes[sh] = shapes.get(sh, 0) + 1
    paths, model = {}, None
    for (h, w), n in shapes.items():
        b = min(n * per_call, MAX_BATCH)
        name = f"det_{h}x{w}_b{b}"
        path = folder / f"{name}.trt"
        if not path.exists():
            if model is None:
                model = RFDETRMedium(resolution=resolution, pretrain_weights=weights)
            log(f"building TensorRT engine {name} (once)")
            folder.mkdir(parents=True, exist_ok=True)
            model.export(output_dir=str(folder), format="tensorrt", shape=(h, w), batch_size=b, fp16=True,
                         output_name=name, verbose=False)
        paths[h, w] = str(path)
    return [(r, paths[sh]) for r, sh in regions]


def pano_source(video, params):
    """An uploaded panorama in the stitcher's shape: (pano, read(times in s) -> GPU frames (B, 3, H, W) RGB 0..255 half)."""
    import os
    if os.name == "nt" and os.environ.get("GEGEN_FFMPEG_DLLS"):   # torchcodec needs FFmpeg's shared libraries on Windows
        os.add_dll_directory(os.environ["GEGEN_FFMPEG_DLLS"])
    from torchcodec.decoders import VideoDecoder
    dec = VideoDecoder(str(video), device="cuda", seek_mode="approximate")
    fps, n = dec.metadata.average_fps, dec.metadata.num_frames

    def read(t):
        idx = np.clip(np.round(np.asarray(t, float) * fps).astype(int), 0, n - 1)
        return dec.get_frames_at(idx.tolist()).data.half()
    return R.Pano(params), read


def _bgr(x):
    """GPU frames (B, 3, H, W) RGB 0..255 -> list of BGR pictures."""
    return list(x.clamp(0, 255).byte().flip(1).permute(0, 2, 3, 1).contiguous().cpu().numpy())


def run(rig, videos, out_dir, pano_out=None, start=0.0, dur=60.0, offsets=None, scale=None, fps=25, stride=2,
        weights=None, resolution=1344, batch=4, tiles=3, warm=WARM_S, kind="trt", trt_dir=None, crops=None, pano_in=None, log=print):
    """videos / offsets: {lens: path / seconds behind the first lens}; start / dur on the first lens's clock.
    pano_in: an uploaded panorama video instead (rig is then its gegen.panocal fit: L, W, pano).
    pano_out: also write the panorama video (the app's Original and Review views need it). kind: "trt" (TensorRT,
    built once per input shape) or "torch" (compiled PyTorch: same detections, ~1.4x slower). Returns the timings."""
    import torch
    from tqdm import tqdm
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    T = dict(start=time.time())
    pano, stitch = pano_source(pano_in, rig["pano"]) if pano_in else R.stitcher(rig, videos, scale, offsets, log, crops)
    L, W = rig["L"], rig["W"]
    if kind == "torch":
        infer, ids = detector(batch, resolution=resolution, weights=weights, fast=True, tiles=tiles)
    else:
        regions = layout(pano, resolution, tiles)
        infer, ids = detector(weights=weights, layout=engines(regions, weights, resolution, trt_dir or out_dir / "trt", log=log))
    T["setup"] = time.time() - T["start"]

    # this clip's pitch green, from frames across it (as detect() does)
    look = start + np.linspace(0, dur - 1 / fps, 40)
    samples, looks = [], []
    for k in range(0, len(look), batch):
        x = stitch(look[k:k + batch])
        samples += _bgr(x)
        looks += infer(x)
    lo = green_bound(confident(samples, looks, ids))
    log(f"pitch colour: lower HSV bound {lo}")

    sc = FG.Scanner(pano.params, L, W, fps, stride)
    assert sc.sample % stride == 0, "background samples must fall on analysed frames"
    first = -int(round(warm * fps))
    first -= first % sc.sample
    for i in range(first, 0, sc.sample):   # warm the background up on frames before the start (a file: its first seconds)
        x = stitch([start + (i - first if pano_in else i) / fps])
        f = _bgr(x)[0]
        rows = frame_rows(i, f, infer(x)[0], ids, lo)   # its players stay out of the background, as in the pass
        boxes = np.array([(r["x0"], r["y0"], r["x1"], r["y1"]) for r in rows if r["kind"] == "player"]).reshape(-1, 4)
        sc.step(i, cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None, boxes=boxes, emit=False)
    T["look"] = time.time() - T["start"] - T["setup"]

    # CPU side, in order, beside the GPU: detection rows, shirt colours, ball blobs, missed silhouettes
    det_rows, blob_rows, lab, found = [], [], {}, []
    work, err = queue.Queue(6), []

    busy = [0.0]

    def cpu():
        try:
            while (item := work.get()) is not None:
                tb = time.time()
                for i, f, d in item:
                    rows = frame_rows(i, f, d, ids, lo)
                    k0 = len(det_rows)
                    det_rows.extend(rows)
                    mine = [(k0 + j, (r["x0"], r["y0"], r["x1"], r["y1"])) for j, r in enumerate(rows)
                            if r["kind"] == "player" and r["ground"]]
                    grey = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
                    r_, lb, fd = sc.step(i, grey, lambda: f, [m[0] for m in mine],
                                         np.array([m[1] for m in mine]).reshape(-1, 4), find_people=True)
                    blob_rows.extend(r_)
                    lab.update(lb)
                    found.extend(fd)
                busy[0] += time.time() - tb
        except BaseException as e:
            err.append(e)
            while work.get() is not None:   # keep the GPU side from blocking
                pass
    worker = threading.Thread(target=cpu, daemon=True)
    worker.start()
    enc = R.encoder(pano, pano_out, fps) if pano_out else None
    n = int(round(dur * fps))
    step = batch * stride
    # the next batch is decoded and stitched on its own CUDA stream while the detector runs on this one (the lens
    # decoding runs on the GPU's video engine: ~a third of the pass when it waited for the detector)
    ready, stream = queue.Queue(2), torch.cuda.Stream()

    def produce():
        try:
            with torch.cuda.stream(stream):
                for i0 in range(0, n, step):
                    idx = np.arange(i0, min(i0 + step, n))
                    x = stitch(start + idx / fps)
                    stream.synchronize()
                    ready.put((idx, x))
        except BaseException as e:
            ready.put(e)
        ready.put(None)
    threading.Thread(target=produce, daemon=True).start()
    t0 = time.time()
    wait = dict(stitch=0.0, gpu=0.0, enc=0.0, cpu=0.0)   # where the pass waits: stitching, detector, encoder, CPU side
    bar = tqdm(total=n, unit="f", mininterval=10)
    while True:
        tw = time.time()
        got = ready.get()
        if got is None:
            break
        if isinstance(got, BaseException):
            raise got
        idx, x = got
        x.record_stream(torch.cuda.current_stream())   # made on the producer's stream, used on this one
        tg = time.time()
        an = idx % stride == 0
        xa = x[torch.from_numpy(np.flatnonzero(an)).cuda()]
        dets = infer(xa)
        frames = _bgr(xa)
        te = time.time()
        if enc:
            enc.put(x)
        tc = time.time()
        work.put(list(zip(idx[an].tolist(), frames, dets)))
        wait["stitch"] += tg - tw
        wait["gpu"] += te - tg
        wait["enc"] += tc - te
        wait["cpu"] += time.time() - tc
        bar.update(len(idx))
        if err:
            break
    bar.close()
    work.put(None)
    worker.join()
    if err:
        raise err[0]
    if enc:
        enc.close()
    T["pass"] = time.time() - t0
    T.update({f"in_{k}": v for k, v in wait.items()}, cpu_busy=busy[0])

    dets = pd.DataFrame(det_rows)
    dets["t"] = dets.frame / fps
    allp = dets[(dets.kind == "player") & dets.ground.astype(bool)]
    res = FG.finish(blob_rows, lab, found, allp, allp, lambda t, u, v: pano.to_pitch(u, v), fps, stride, n, True, log)
    dets.to_parquet(out_dir / "detections.parquet")
    for name, r in zip(("ball_motion", "shirts_motion", "people_motion"), res):
        r.to_parquet(out_dir / f"{name}.parquet")
    meta = dict(fps=fps, stride=stride, video=str(pano_out or pano_in or ""), resolution=resolution, weights=weights, tiles=tiles, kind=kind,
                onepass=dict(start=start, dur=dur, offsets=offsets or {}))
    (out_dir / "meta.json").write_text(json.dumps(meta))
    T["total"] = time.time() - T["start"]
    T = {k: round(v, 1) for k, v in T.items() if k != "start"}
    log(f"one pass: {T}")
    return T


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("rig", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--left", type=Path, nargs="+", default=None, help="the left lens's file(s), in recording order")
    ap.add_argument("--pano-in", type=Path, default=None, help="an uploaded panorama video (then RIG is its gegen.panocal fit)")
    ap.add_argument("--right", type=Path, nargs="+", default=None, help="the right lens's file(s), in recording order")
    ap.add_argument("--pano", type=Path, default=None, help="also write the panorama video here")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--dur", type=float, default=60.0)
    ap.add_argument("--offset", type=float, default=0.0, help="seconds the right lens is behind the left (rig sync)")
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--fps", type=float, default=25)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--tiles", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--kind", default="trt", choices=["trt", "torch"])
    ap.add_argument("--sbs", action="store_true", help="--left is one video with both lenses side by side (left | right)")
    ap.add_argument("--trt-dir", type=Path, default=None, help="where the TensorRT engines are kept (built once)")
    a = ap.parse_args()
    rig = json.loads(a.rig.read_text())
    crops = None
    if a.sbs:   # one recording, the two lenses side by side: each lens is its half of every frame
        w = rig["lenses"]["left"]["size"][0]
        a.right, crops = a.left, dict(left=(0, w), right=(w, 2 * w))
    if not (a.left or a.pano_in):
        ap.error("give the lens files (--left/--right) or a panorama (--pano-in)")
    T = run(rig, dict(left=a.left, right=a.right), a.out, a.pano, a.start, a.dur, dict(right=a.offset), a.scale,
            weights=a.weights, batch=a.batch, tiles=a.tiles, kind=a.kind, trt_dir=a.trt_dir, crops=crops, pano_in=a.pano_in, fps=a.fps)
    (a.out / "onepass_times.json").write_text(json.dumps(T))


if __name__ == "__main__":
    main()
