"""The background pass leaves detected players out of its 'empty pitch': one standing still for most of the span
must not become background (the grass he left then looked like a player: ghosts on the tactical board)."""
import numpy as np

from gegen import fgball as FG

frames, masks = [], []
for k in range(11):
    f = np.full((40, 40), 100, np.uint8)
    boxes = np.zeros((0, 4))
    if k < 7:   # standing still in 7 of 11 samples, detected each time
        f[10:30, 15:22] = 200
        boxes = np.array([[15, 10, 22, 30]])
    frames.append(f)
    masks.append(FG.box_mask(f.shape, boxes))
for gpu in (False, True):
    assert FG._median(frames, None, gpu)[20, 18] == 200   # the plain median keeps him
    assert FG._median(frames, masks, gpu)[20, 18] == 100   # the masked one sees the grass
    assert FG._median(frames, masks, gpu)[0, 0] == 100
print("ok")
