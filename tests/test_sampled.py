"""pitch.sampled: same frames, same order as seeking to each one."""
import os, tempfile
import cv2
import numpy as np
from gegen.pitch import sampled

d = tempfile.mkdtemp(dir=os.environ.get("GEGEN_TMP"))
v = os.path.join(d, "n.avi")
w = cv2.VideoWriter(v, cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
for i in range(200):
    w.write(np.full((48, 64, 3), i, np.uint8))
w.release()
val = lambda f: int(round(f.mean()))
for n, end, step in ((10, 150, 6), (150, 10, 6), (199, 0, 6), (40, 0, 7), (5, 5, 6), (195, 260, 6)):
    got = [(k, val(f)) for k, f in sampled(v, n, end, step, chunk=4)]
    want = list(range(n, end - 1, -step)) if end < n else list(range(n, min(end, 199) + 1, step))
    assert [k for k, _ in got] == want, (n, end, [k for k, _ in got], want)
    assert all(abs(k - x) <= 1 for k, x in got), got
print("ok")
