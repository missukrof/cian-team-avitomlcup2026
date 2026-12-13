import sys, numpy as np
from pathlib import Path

a = np.load(Path(sys.argv[1]) / 'val_scores.npz')
b = np.load(Path(sys.argv[2]) / 'val_scores.npz')
assert (a['feed_id'] == b['feed_id']).all() and (a['item_id'] == b['item_id']).all()
out = Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
d = a['score'].astype(np.float64) - b['score'].astype(np.float64)
np.savez(out / 'val_scores.npz', feed_id=a['feed_id'], item_id=a['item_id'], score=d.astype(np.float32))
print('delta: mean abs', np.abs(d).mean(), '| corr with dom1 score', np.corrcoef(d, a['score'])[0, 1])
