import hashlib, json, os, sys
from pathlib import Path
import numpy as np

STORE = Path(os.environ['V2_STORE'])
mode, ref = sys.argv[1], sys.argv[2]
teacher = sys.argv[3] if len(sys.argv) > 3 else 'new5'


def one(name):
    d = STORE / name
    f = np.load(d / 'feeds.npz')
    c = np.load(d / 'cand.npz')
    h = hashlib.sha256()
    used = []
    for z, keys in ((f, ('feed_id', 'c_off')), (c, ('item', 'tgt', 'eidx'))):
        for k in keys:
            if k not in z.files:
                raise SystemExit(f'{name}: no array {k} (have {z.files})')
            a = np.ascontiguousarray(z[k])
            h.update(k.encode())
            h.update(str(a.dtype).encode())
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
            used.append(k)
    out = {'sha': h.hexdigest(), 'feeds': int(len(f['feed_id'])), 'rows': int(len(c['item']))}
    t = d / f'teacher_{teacher}.npy'
    if t.exists():
        x = np.load(t, mmap_mode='r')
        out['teacher_rows'] = int(x.shape[0])
        out['teacher_sha'] = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    return out


names = [f'train_{t}_{t + 32}' for t in range(0, 512, 32)]
if mode == 'write':
    out = {}
    for n in names:
        out[n] = one(n)
        print(n, out[n]['sha'][:16], out[n]['feeds'], out[n]['rows'], out[n].get('teacher_rows'), flush=True)
    json.dump(out, open(ref, 'w'), indent=1)
else:
    R = json.load(open(ref))
    bad = []
    for n in names:
        o = one(n)
        r = R[n]
        for k in ('sha', 'feeds', 'rows', 'teacher_rows', 'teacher_sha'):
            if o.get(k) != r.get(k):
                bad.append(f'{n}: {k} here {str(o.get(k))[:16]} != reference {str(r.get(k))[:16]}')
        if o.get('teacher_rows') != o['rows']:
            bad.append(f'{n}: teacher rows {o.get("teacher_rows")} != store rows {o["rows"]}')
    if bad:
        print('FINGERPRINT MISMATCH:\n' + '\n'.join(bad))
        sys.exit(3)
    print(f'fingerprint ok: {len(names)} train stores and teacher_{teacher} match the reference row by row')
