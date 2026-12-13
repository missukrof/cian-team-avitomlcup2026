import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tests'))
from conftest import DAY0, _part

local, kit_assets = Path(sys.argv[1]), Path(sys.argv[2])
rng = np.random.default_rng(1)
sizes = {'train': 4000, 'val': 800, 'test': 800}
for part, n in sizes.items():
    d = local / 'competition' / part / 'item_embeddings'
    d.mkdir(parents=True, exist_ok=True)
    cent = rng.normal(size=(12, 128))
    tab = np.clip(np.round((cent[rng.integers(0, 12, n)] + 0.6 * rng.normal(size=(n, 128))) * 20), -127, 127).astype(
        np.int8
    )
    tab.tofile(d / 'data.memmap')
    (d / 'data.meta').write_text(json.dumps({'dtype': 'int8', 'shape': [n, 128], 'order': 'C'}))
fid, p = [], []
spec = [
    (f'train_{t}_{t + 32}', 60, 'train', DAY0 + i * 14 // 16, DAY0 + min(14, i * 14 // 16 + 2), 1000 * (i + 1))
    for i, t in enumerate(range(0, 512, 32))
]
spec += [('val', 120, 'val', DAY0 + 16, DAY0 + 18, 90000), ('test', 60, 'test', DAY0 + 20, DAY0 + 23, 95000)]
for tag, n, part, lo, hi, f0 in spec:
    z = _part(rng, n, sizes[part], part, lo, hi, f0)
    (local / 'store' / tag).mkdir(parents=True, exist_ok=True)
    for k in ('feeds', 'cand', 'hist'):
        np.savez(local / 'store' / tag / f'{k}.npz', **z[k])
    if part == 'train':
        fid.append(z['feeds']['feed_id'])
        p.append(np.where(rng.random(n) < 0.3, 0.95, 0.02))
fid = np.concatenate(fid).astype(np.int64)
o = np.argsort(fid)
kit_assets.mkdir(parents=True, exist_ok=True)
np.savez(kit_assets / 'rand_p.npz', feed_id=fid[o], p=np.concatenate(p)[o].astype(np.float32))
print('dry-run data ready in', local)
