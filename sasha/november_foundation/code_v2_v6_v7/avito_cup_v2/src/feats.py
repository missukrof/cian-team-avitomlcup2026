"""Hand-made per-candidate features for a GBDT member of the blend (computed with torch on CPU).

usage: python feats.py <part> <out_dir> [feed_from_frac] [feed_frac]
writes <out_dir>/<part>_X.npy float32 [C_sub, F], <part>_idx.npy (feed indices used), names.json
"""

import os, sys, json, time
import numpy as np, torch
from cup import load_part, open_emb, make_batch, make_batches, sim_feats, ragged_idx

torch.set_num_threads(int(os.environ.get('THREADS', '4')))
ROOT = './tmp/cup2/data'


def zr(v, cm):
    """per-feed z-score and rank percentile of [B,M] feature"""
    cmf = cm.float()
    n = cmf.sum(1, keepdim=True)
    mu = (v * cmf).sum(1, keepdim=True) / n
    sd = (((v - mu) ** 2 * cmf).sum(1, keepdim=True) / n).sqrt()
    z = (v - mu) / (sd + 1e-3)
    r = ((v[:, :, None] > v[:, None, :]) & cm[:, None, :]).float().sum(2) / n
    return z, r


@torch.no_grad()
def feat_batch(b):
    cm, hm = b['cmask'], b['hmask']
    ce = b['c_e'].float() / 256.0 * b['c_has'][..., None]
    he = b['h_e'].float() / 256.0 * b['h_has'][..., None]
    ue = b['u_e'].float() / 256.0
    f = b['c_f']
    B, M = cm.shape
    cols, names = [], []

    def add(n, v):
        names.append(n)
        cols.append(v.float())

    for j in range(5):
        add(f'f{j + 1}', f[:, :, j])
        z, r = zr(f[:, :, j], cm)
        add(f'f{j + 1}_z', z)
        add(f'f{j + 1}_r', r)
    cos = torch.einsum('bmd,bd->bm', ce, ue)
    z, r = zr(cos, cm)
    add('cos_ui', cos)
    add('cos_ui_z', z)
    add('cos_ui_r', r)
    S = sim_feats(ce, he, hm & b['h_has'], b['h_type'], b['c_cat'], b['h_cat'])
    sn = (
        ['smax', 'smean', 'smax3', 'smax10', 'smax30']
        + [f'smax_t{t}' for t in range(1, 11)]
        + ['samecat', 'samecat10', 'smax_samecat', 'stop5', 'sargmax']
    )
    for j, n in enumerate(sn):
        add(n, S[:, :, j])
        if n in (
            'smax',
            'smean',
            'smax3',
            'smax10',
            'smax30',
            'stop5',
            'smax_samecat',
            'smax_t1',
            'smax_t2',
            'smax_t3',
            'smax_t4',
        ):
            z, r = zr(S[:, :, j], cm)
            add(n + '_z', z)
            add(n + '_r', r)
    # candidate vs other candidates: mean cos to the rest of the feed (how typical the item is for this feed)
    cc = torch.einsum('bmd,bnd->bmn', ce, ce)
    cc = (cc * cm[:, None, :]).sum(2) / cm.sum(1, keepdim=True)
    add('cand_typ', cc)
    # share of the feed in the same category
    same = ((b['c_cat'][:, :, None] == b['c_cat'][:, None, :]) & cm[:, None, :]).float().sum(2) / cm.sum(
        1, keepdim=True
    )
    add('feed_cat_share', same)
    ex = lambda v: v[:, None].expand(B, M)
    add('M', ex(cm.sum(1).float()))
    add('H', ex(hm.sum(1).float()))
    add('hour', ex(b['hour'].float()))
    add('umiss', ex((b['u_e'].abs().sum(1) == 0).float()))
    for t in range(1, 11):
        add(f'hcnt_t{t}', ex(((b['h_type'] == t) & hm).sum(1).float()))
    add('cat', b['c_cat'].float())
    add('has_emb', b['c_has'].float())
    X = torch.stack(cols, -1)
    return X[cm].numpy(), names


def main():
    part, out = sys.argv[1], sys.argv[2]
    frm = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    frac = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    os.makedirs(out, exist_ok=True)
    d = load_part(ROOT, part)
    n = len(d['feed_id'])
    idx = np.arange(int(n * frm), n)
    if frac < 1:
        idx = np.sort(np.random.default_rng(0).choice(idx, int(len(idx) * frac), replace=False))
    M_all = np.diff(d['c_off'])
    batches = make_batches(M_all, idx, 256, 30000)
    # output rows follow feeds in idx order (sorted), candidates in original order
    lens = M_all[idx]
    new_off = np.zeros(len(idx) + 1, np.int64)
    np.cumsum(lens, out=new_off[1:])
    pos_of_feed = np.full(n, -1, np.int64)
    pos_of_feed[idx] = np.arange(len(idx))
    ds = torch.utils.data.DataLoader(
        __import__('cup').BatchDS(ROOT, part, batches, 256, True), batch_size=None, num_workers=6, prefetch_factor=4
    )
    X = None
    t0 = time.time()
    for i, b in enumerate(ds):
        x, names = feat_batch(b)
        if X is None:
            X = np.lib.format.open_memmap(f'{out}/{part}_X.npy', 'w+', np.float32, (int(new_off[-1]), x.shape[1]))
            json.dump(names, open(f'{out}/names.json', 'w'))
        ix = b['ix'].numpy()
        p = pos_of_feed[ix]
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
