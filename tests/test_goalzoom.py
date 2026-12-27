"""goalzoom.regions: one box per goal that holds the goal area (also the ball up in the air), not too flat."""
import numpy as np

from gegen import goalzoom as Z
from gegen.rig import Pano

C = np.array([51.6008, 71.2459, -6.8712, 1446.3025, -3.3116, 0.0026, 5024, 1600, -1.5747])   # the Vole two-lens panorama
L, W = 104.5, 67.1
pano = Pano(C)
boxes = Z.regions(pano, L, W)
assert len(boxes) == 2
for (x0, y0, x1, y1), gx in zip(boxes, (0.0, L)):
    uv, _ = pano.project(None, [[gx, W / 2], [gx + (11 if gx == 0 else -11), W / 2]])   # goal centre and penalty spot
    assert ((uv[:, 0] > x0) & (uv[:, 0] < x1) & (uv[:, 1] > y0) & (uv[:, 1] < y1)).all(), (boxes, uv)
    assert y1 - y0 >= int(Z.MIN_TALL * (x1 - x0)) - 1, boxes
    assert 0 <= x0 < x1 <= pano.w and 0 <= y0 < y1 <= pano.h
assert boxes[0][2] < boxes[1][0]   # left goal's box left of the right goal's
print("ok")
