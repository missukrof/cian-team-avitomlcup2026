"""feats.py + similarity features in the metrics learned by a transformer run (its LM matrices).

usage: python feats2.py <part> <out_dir> <ckpt with model['LM']> [feed_from_frac] [feed_frac]
"""

import os, sys, json, time
import numpy as np, torch, torch.nn.functional as F
import cup
from cup import load_part, make_batches, sim_feats, ragged_idx
from feats import feat_batch, zr

torch.set_num_threads(int(os.environ.get('THREADS', '12')))
ROOT = './tmp/cup2/data'
SN = (
    ['smax', 'smean', 'smax3', 'smax10', 'smax30']
    + [f'smax_t{t}' for t in range(1, 11)]
    + ['samecat', 'samecat10', 'smax_samecat', 'stop5', 'sargmax']
)
ZS = {'smax', 'smean', 'smax3', 'smax10', 'smax30', 'stop5', 'smax_samecat', 'smax_t1', 'smax_t2', 'smax_t3', 'smax_t4'}


@torch.no_grad()
def feat_batch2(b, LM):
    X0, names = feat_batch(b)
    cm, hm = b['cmask'], b['hmask']
    ce = b['c_e'].float() / 256.0 * b['c_has'][..., None]
    he = b['h_e'].float() / 256.0 * b['h_has'][..., None]
    ue = b['u_e'].float() / 256.0
    cols = []
    names = list(names)
    for k in range(LM.shape[0]):
        L = LM[k]
        cek = F.normalize(ce @ L, dim=-1)
        hek = F.normalize(he @ L, dim=-1)
        uek = F.normalize(ue @ L, dim=-1)
        S = sim_feats(cek, hek, hm & b['h_has'], b['h_type'], b['c_cat'], b['h_cat'])
        for j, n in enumerate(SN):
            cols.append(S[:, :, j])
            names.append(f'm{k}_{n}')
            if n in ZS:
                z, r = zr(S[:, :, j], cm)
                cols.append(z)
                names.append(f'm{k}_{n}_z')
        cu = torch.einsum('bmd,bd->bm', cek, uek)
        z, r = zr(cu, cm)
        cols += [cu, z]
        names += [f'm{k}_cos_ui', f'm{k}_cos_ui_z']
    X1 = torch.stack(cols, -1)[cm].numpy()
    return np.concatenate([X0, X1], 1), names


def main():
    part, out, ck = sys.argv[1], sys.argv[2], sys.argv[3]
    frm = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    frac = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
    os.makedirs(out, exist_ok=True)
    LM = torch.load(ck, map_location='cpu')['model']['LM'].float()
    print('LM', LM.shape, flush=True)
    d = load_part(ROOT, part)
    n = len(d['feed_id'])
    idx = np.arange(int(n * frm), n)
    if frac < 1:
        idx = np.sort(np.random.default_rng(0).choice(idx, int(len(idx) * frac), replace=False))
    M_all = np.diff(d['c_off'])
    batches = make_batches(M_all, idx, 256, 30000)
    lens = M_all[idx]
    new_off = np.zeros(len(idx) + 1, np.int64)
    np.cumsum(lens, out=new_off[1:])
    pos_of_feed = np.full(n, -1, np.int64)
    pos_of_feed[idx] = np.arange(len(idx))
    ds = torch.utils.data.DataLoader(
        cup.BatchDS(ROOT, part, batches, 256, True), batch_size=None, num_workers=8, prefetch_factor=4
    )
    X = None
    t0 = time.time()
    for i, b in enumerate(ds):
        x, names = feat_batch2(b, LM)
        if X is None:
            X = np.lib.format.open_memmap(f'{out}/{part}_X.npy', 'w+', np.float32, (int(new_off[-1]), x.shape[1]))
            json.dump(names, open(f'{out}/names.json', 'w'))
        p = pos_of_feed[b['ix'].numpy()]
        X[ragged_idx(new_off[p], lens[p])] = x
        if i % 200 == 0:
            print(part, i, len(batches), time.time() - t0, flush=True)
    X.flush()
    np.save(f'{out}/{part}_idx.npy', idx)
    np.save(f'{out}/{part}_off.npy', new_off)
    if 'c_target' in d:
        np.save(f'{out}/{part}_y.npy', np.asarray(d['c_target'])[ragged_idx(d['c_off'][idx], lens)])
    print('done', part, X.shape, time.time() - t0)


if __name__ == '__main__':
    main()
