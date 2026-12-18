"""people.train_projection: triplets are (same piece, different crop) vs. a teammate on screen at the same time."""
import numpy as np, pandas as pd, torch
from gegen import people

rng = np.random.default_rng(1)
rows, E = [], []
for f in range(12):   # 12 pieces, 3..8 crops each; pieces 0-5 overlap in time, 6-11 later; two teams
    for _ in range(3 + f % 6):
        rows.append(dict(id=f, t=(f // 6) * 100 + rng.random(), team=f % 2))
        E.append(rng.normal(size=16) + (f * 3))
idx, E = pd.DataFrame(rows), np.array(E, dtype=np.float32)
seen = []
orig = torch.Tensor.__getitem__
def spy(self, key):
    if isinstance(key, np.ndarray) and len(key) == 256:
        seen.append(key.copy())
    return orig(self, key)
torch.Tensor.__getitem__ = spy
Z = people.train_projection(idx, E, steps=20)
torch.Tensor.__getitem__ = orig
assert Z.shape == (len(idx), 64) and np.allclose(np.linalg.norm(Z, axis=1), 1, atol=1e-5)
piece, team, t = idx.id.values, idx.team.values, idx.t.values
for a, p, q in zip(seen[0::3], seen[1::3], seen[2::3]):
    assert (piece[a] == piece[p]).all() and (a != p).all()
    assert (piece[q] != piece[a]).all() and (team[q] == team[a]).all()
    assert (np.abs(t[q] - t[a]) < 50).all()   # same time window
print("ok")
