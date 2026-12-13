import sys, numpy as np
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
zs = []
ref = None
for r in sys.argv[2:]:
    z = np.load(Path(r) / 'val_scores.npz')
    fid = z['feed_id']
    s = z['score'].astype(np.float64)
    if ref is None:
        ref = z
        _, code = np.unique(fid, return_inverse=True)
        n = code.max() + 1
        cnt = np.bincount(code, minlength=n)
    assert (fid == ref['feed_id']).all() and (z['item_id'] == ref['item_id']).all()
    mu = np.bincount(code, s, minlength=n) / cnt
    sd = np.sqrt(np.maximum(np.bincount(code, (s - mu[code]) ** 2, minlength=n) / cnt, 0))
    zs.append((s - mu[code]) / np.where(sd[code] > 0, sd[code], 1))
np.savez(
    out / 'val_scores.npz', feed_id=ref['feed_id'], item_id=ref['item_id'], score=np.mean(zs, 0).astype(np.float32)
)
print('averaged', len(zs), 'runs ->', out)
