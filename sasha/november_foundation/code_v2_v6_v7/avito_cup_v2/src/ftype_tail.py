"""Same as ftype.py but only for the last (1 - from) share of train feeds (enough for quick tests with --train_from);
the other feeds get sd = 1 (kind A) until the full pass of ftype.py rewrites the file.  usage: python ftype_tail.py <run> <from>"""

import sys, json, time
import numpy as np, torch
import cup
from cup import load_part, build, load_state, predict

run = sys.argv[1]
fr = float(sys.argv[2])
root = './shm/cup2/data'
R = './shm/cup2/runs'
cfg = json.load(open(f'{R}/{run}/cfg.json'))
cfg['amp_dtype'] = torch.float16
cfg['ebs'] = 128
cfg['ebudget'] = 9000
dev = torch.device('cuda')
model = build(cfg, dev, root)
load_state(model, torch.load(f'{R}/{run}/pre.pt', map_location=dev)['model'])
t0 = time.time()
d = load_part(root, 'train')
n = len(d['feed_id'])
idx = np.arange(int(n * fr), n)
_, a = predict(model, root, 'train', d, idx, cfg, dev, want_aux=True)
off = d['c_off']
M = np.diff(off).astype(np.float64)
lo = int(off[idx[0]])
st = (off[idx] - lo).astype(np.int64)
at = a[lo:].astype(np.float64)
m = np.add.reduceat(at, st) / M[idx]
q = np.add.reduceat(at**2, st) / M[idx]
sd = np.ones(n, np.float32)
sd[idx] = np.sqrt(np.maximum(q - m * m, 0))
np.save(f'{root}/train/aux_sd_tail.tmp.npy', sd)
import os

os.replace(f'{root}/train/aux_sd_tail.tmp.npy', f'{root}/train/aux_sd.npy')
s = sd[idx]
print(
    'train tail feeds',
    len(idx),
    'share sd<0.08:',
    float(np.mean(s < 0.08)),
    '0.08..0.15:',
    float(np.mean((s >= 0.08) & (s < 0.15))),
    '>=0.15:',
    float(np.mean(s >= 0.15)),
    f'{time.time() - t0:.0f}s',
    flush=True,
)
