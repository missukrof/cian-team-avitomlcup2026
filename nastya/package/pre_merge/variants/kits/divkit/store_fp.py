import hashlib, json, sys
from pathlib import Path
import numpy as np

store, out = Path(sys.argv[1]), sys.argv[2]
fp = {}
for d in sorted(p for p in store.iterdir() if p.is_dir()):
    for k in ('feeds', 'cand', 'hist'):
        f = d / f'{k}.npz'
        if not f.exists():
            continue
        with np.load(f) as z:
            for name in sorted(z.files):
                x = np.ascontiguousarray(z[name])
                h = hashlib.sha256(f'{x.dtype.str}|{x.shape}|'.encode())
                h.update(memoryview(x).cast('B'))
                fp[f'{d.name}/{k}/{name}'] = h.hexdigest()
json.dump(fp, open(out, 'w'), indent=0, sort_keys=True)
print(f'{len(fp)} arrays fingerprinted -> {out}')
if '--check' in sys.argv:
    ref = json.load(open(sys.argv[sys.argv.index('--check') + 1]))
    bad = [k for k in ref if fp.get(k) != ref[k]]
    print(
        f'check against {len(ref)} reference arrays: {len(bad)} differ or are missing'
        + (': ' + ', '.join(bad[:8]) if bad else '')
    )
    sys.exit(1 if bad else 0)
