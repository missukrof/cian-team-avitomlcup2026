"""Label the kind of every feed (train/val/test): within-feed sd of the auxiliary prod-order head of a finished model.
Feeds shown in the production order: sd ~0.3; feeds shown in a random order (exploration group of users): sd < 0.08.
Writes {root}/{part}/aux_sd.npy (float32 per feed).   usage: python ftype.py <run> [parts...]"""

import sys, json, time
import numpy as np, torch
import cup
from cup import load_part, build, load_state, predict

run = sys.argv[1]
parts = sys.argv[2:] or ['val', 'test', 'train']
root = './shm/cup2/data'
R = './shm/cup2/runs'
cfg = json.load(open(f'{R}/{run}/cfg.json'))
cfg['amp_dtype'] = torch.float16
cfg['ebs'] = 128
cfg['ebudget'] = 9000  # fits next to a training job on an 11 GB card
dev = torch.device('cuda')
model = build(cfg, dev, root)
load_state(model, torch.load(f'{R}/{run}/pre.pt', map_location=dev)['model'])
for p in parts:
    t0 = time.time()
    d = load_part(root, p)
    n = len(d['feed_id'])
    _, a = predict(model, root, p, d, np.arange(n), cfg, dev, want_aux=True)
    off = d['c_off']
    M = np.diff(off).astype(np.float64)
    st = off[:-1]
    m = np.add.reduceat(a.astype(np.float64), st) / M
    q = np.add.reduceat(a.astype(np.float64) ** 2, st) / M
    sd = np.sqrt(np.maximum(q - m * m, 0)).astype(np.float32)
    np.save(f'{root}/{p}/aux_sd.npy', sd)
    print(
        p,
        'feeds',
        n,
        'share sd<0.08:',
        float(np.mean(sd < 0.08)),
        '0.08..0.15:',
        float(np.mean((sd >= 0.08) & (sd < 0.15))),
        '>=0.15:',
        float(np.mean(sd >= 0.15)),
        '| pct 5,25,50,75,95',
        np.percentile(sd, [5, 25, 50, 75, 95]).round(3),
        f'{time.time() - t0:.0f}s',
        flush=True,
    )
