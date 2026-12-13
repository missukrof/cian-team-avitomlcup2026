import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get('L29_PYLIB'):
    sys.path.append(os.environ['L29_PYLIB'])
import lightgbm as lgb
import numpy as np
import polars as pl

DATA = os.environ.get('L29_DATA', '/ephemeral/avito_v3/competition')
CACHE = os.environ.get('L29_CACHE', os.environ.get('LEAK_CACHE', 'cache'))
OUT = os.environ.get('L29_OUT', os.environ.get('LEAK_OUT', 'trgbdt'))
MEM = os.environ.get('L29_MEM') == '1'
NTH = int(os.environ.get('L29_THREADS', '6'))
NOWRITE = os.environ.get('L29_NOWRITE') == '1'
COMPACT = os.environ.get('L29_COMPACT') == '1'
HASH_CAP = int(os.environ.get('L29_HASH_CAP', '0'))
if not NOWRITE:
    os.makedirs(OUT, exist_ok=True)
if not MEM:
    os.makedirs(CACHE, exist_ok=True)
_RAM = {}
rng = np.random.default_rng(29)
R = np.random.default_rng(7).standard_normal((128, 20)).astype(np.float32)
TRAIN_FILES = sorted(glob.glob(f'{DATA}/train/impressions/*.parquet'))
DAYCUT = {'val': 10**9, 'val_k4': 20712, 'val_k7': 20709}


def lsh_table(path, nrows, chunk=400_000):
    out = np.zeros(nrows, np.int32)
    fd = os.open(path, os.O_RDONLY)
    for a in range(0, min(nrows, HASH_CAP) if HASH_CAP else nrows, chunk):
        b = min(nrows, a + chunk)
        buf = os.pread(fd, (b - a) * 128, a * 128)
        X = np.frombuffer(buf, dtype=np.int8).reshape(-1, 128).astype(np.float32)
        out[a:b] = ((X @ R) > 0) @ (1 << np.arange(20))
        os.posix_fadvise(fd, a * 128, (b - a) * 128, os.POSIX_FADV_DONTNEED)
    os.close(fd)
    return out


def stage_hash():
    for split in ('train', 'val', 'test'):
        p = f'{CACHE}/lsh20_{split}.npy'
        if MEM or not os.path.exists(p):
            meta = __import__('json').load(open(f'{DATA}/{split}/item_embeddings/data.meta'))
            h = lsh_table(f'{DATA}/{split}/item_embeddings/data.memmap', meta['shape'][0])
            if MEM:
                _RAM[f'lsh_{split}'] = h
            else:
                np.save(p, h)
            print('hashed', split, len(h), flush=True)


def get_lsh(split):
    return _RAM[f'lsh_{split}'] if MEM else np.load(f'{CACHE}/lsh20_{split}.npy')


def stage_stats():
    if not MEM and os.path.exists(f'{CACHE}/lsh20_stats.parquet'):
        return
    H = get_lsh('train')
    parts = []
    for f in TRAIN_FILES:
        d = pl.read_parquet(f, columns=['timestamp', 'item_id__embedding_idx', 'pos', 'target']).explode(
            ['item_id__embedding_idx', 'pos', 'target']
        )
        d = d.filter((pl.col('pos') < 30) & (pl.col('item_id__embedding_idx') >= 0))
        d = d.with_columns(
            ((pl.col('timestamp') + 3 * 3600) // 86400).alias('day'),
            pl.Series('b', H[d['item_id__embedding_idx'].to_numpy()]),
        )
        parts.append(d.group_by(['b', 'day']).agg(pl.len().alias('n'), pl.col('target').sum().alias('c')))
    S = pl.concat(parts).group_by(['b', 'day']).agg(pl.col('n').sum(), pl.col('c').sum())
    if MEM:
        _RAM['stats'] = S
    else:
        S.write_parquet(f'{CACHE}/lsh20_stats.parquet')
    print('stats', S.height, flush=True)


def bucket_feats(buckets, cut, excl=None):
    S = (
        (_RAM['stats'] if MEM else pl.read_parquet(f'{CACHE}/lsh20_stats.parquet'))
        .filter(pl.col('day') <= cut)
        .group_by('b')
        .agg(pl.col('n').sum(), pl.col('c').sum())
    )
    p0 = S['c'].sum() / S['n'].sum()
    q = (
        pl.DataFrame({'b': buckets.astype(np.int64)})
        .with_row_index('i')
        .join(S.with_columns(pl.col('b').cast(pl.Int64)), on='b', how='left')
        .sort('i')
    )
    n = np.nan_to_num(q['n'].to_numpy().astype(float))
    c = np.nan_to_num(q['c'].to_numpy().astype(float))
    if excl is not None:
        g = pl.DataFrame({'b': buckets.astype(np.int64), 'n0': excl[0], 'c0': excl[1]})
        g = g.with_columns(pl.col('n0').sum().over('b').alias('ns'), pl.col('c0').sum().over('b').alias('cs'))
        n = np.maximum(n - g['ns'].to_numpy(), 0)
        c = np.clip(c - g['cs'].to_numpy(), 0, n)
    return np.log((c + 20 * p0) / (n + 20)) - np.log(p0), np.log1p(n)


def load_sample(rate):
    p = f'{CACHE}/train_sample_{rate}.npz'
    if not MEM and os.path.exists(p):
        return dict(np.load(p))
    keep = []
    cols = [
        'feed_id',
        'timestamp',
        'user_id',
        'category_id',
        'f1',
        'f2',
        'f3',
        'f4',
        'f5',
        'pos',
        'target',
        'item_id__embedding_idx',
        'item_id',
        'history__item_id',
        'history__category_id',
        'history__event_type',
        'history__event_source',
        'history__item_id__embedding_idx',
        'user_embedding',
    ]
    for f in TRAIN_FILES:
        d = pl.read_parquet(f, columns=cols)
        d = d.filter(pl.col('target').list.sum() > 0)
        d = d.filter(pl.Series(rng.random(d.height) < rate))
        keep.append(d)
    D = pl.concat(keep)
    M = D['item_id'].list.len().to_numpy().astype(np.int64)
    H = D['history__item_id'].list.len().to_numpy().astype(np.int64)
    cc = ['item_id', 'item_id__embedding_idx', 'category_id', 'f1', 'f2', 'f3', 'f4', 'f5', 'target', 'pos']
    C = D.select(cc).explode(cc)
    hc = [
        'history__item_id',
        'history__category_id',
        'history__event_type',
        'history__event_source',
        'history__item_id__embedding_idx',
    ]
    Hh = D.filter(pl.col('history__item_id').list.len() > 0).select(hc).explode(hc)
    out = dict(
        feed_id=D['feed_id'].to_numpy(),
        ts=D['timestamp'].to_numpy(),
        user_id=D['user_id'].to_numpy(),
        M=M.astype(np.int32),
        H=H.astype(np.int32),
        coff=np.r_[0, np.cumsum(M)],
        hoff=np.r_[0, np.cumsum(H)],
        item=C['item_id'].to_numpy(),
        eidx=C['item_id__embedding_idx'].to_numpy(),
        cat=C['category_id'].to_numpy(),
        f=np.column_stack([C[c].to_numpy() for c in ('f1', 'f2', 'f3', 'f4', 'f5')]).astype(np.float32),
        tgt=C['target'].to_numpy(),
        pos=C['pos'].to_numpy(),
        h_item=Hh['history__item_id'].to_numpy(),
        h_cat=Hh['history__category_id'].to_numpy(),
        h_type=Hh['history__event_type'].to_numpy(),
        h_src=Hh['history__event_source'].to_numpy(),
        h_eidx=Hh['history__item_id__embedding_idx'].to_numpy(),
        uemb=np.stack(D['user_embedding'].to_numpy()).astype(np.int8),
    )
    if not MEM:
        np.savez(p, **out)
    print('sample feeds', len(M), 'rows', len(out['item']), flush=True)
    return out


def load_split(split):
    """val/test: from the l0 cache, or (MEM) straight from raw parquet with the same layout."""
    if not MEM:
        from lib import load

        return load(split)
    fe, ca, hi, ue = [], [], [], []
    for f in sorted(glob.glob(f'{DATA}/{split}/impressions/*.parquet')):
        df = pl.read_parquet(f)
        fe.append(
            df.select(
                'feed_id',
                'timestamp',
                'user_id',
                pl.col('item_id').list.len().alias('M'),
                pl.col('history__item_id').list.len().alias('H'),
            )
        )
        cc = ['item_id', 'item_id__embedding_idx', 'category_id', 'f1', 'f2', 'f3', 'f4', 'f5'] + [
            c for c in ('target',) if c in df.columns
        ]
        ca.append(df.select(cc).explode(cc))
        hc = [
            'history__item_id',
            'history__category_id',
            'history__event_type',
            'history__event_source',
            'history__item_id__embedding_idx',
        ]
        hi.append(df.filter(pl.col('history__item_id').list.len() > 0).select(hc).explode(hc))
        ue.append(np.stack(df['user_embedding'].to_numpy()).astype(np.int8))
    F = pl.concat(fe)
    C = pl.concat(ca)
    Hh = pl.concat(hi)
    M = F['M'].to_numpy().astype(np.int64)
    H = F['H'].to_numpy().astype(np.int64)
    d = dict(
        feed_id=F['feed_id'].to_numpy(),
        ts=F['timestamp'].to_numpy(),
        user_id=F['user_id'].to_numpy(),
        M=M,
        H=H,
        coff=np.r_[0, np.cumsum(M)],
        hoff=np.r_[0, np.cumsum(H)],
        item=C['item_id'].to_numpy(),
        eidx=C['item_id__embedding_idx'].to_numpy(),
        cat=C['category_id'].to_numpy(),
        f=np.column_stack([C[c].to_numpy() for c in ('f1', 'f2', 'f3', 'f4', 'f5')]).astype(np.float32),
        h_item=Hh['history__item_id'].to_numpy(),
        h_cat=Hh['history__category_id'].to_numpy(),
        h_type=Hh['history__event_type'].to_numpy(),
        h_src=Hh['history__event_source'].to_numpy(),
        h_eidx=Hh['history__item_id__embedding_idx'].to_numpy(),
        uemb=np.concatenate(ue),
    )
    d['tgt'] = C['target'].to_numpy() if 'target' in C.columns else np.zeros(len(d['item']), np.int8)
    assert len(d['item']) == d['coff'][-1] and len(d['h_item']) == d['hoff'][-1]
    print('loaded', split, len(M), len(d['item']), flush=True)
    return d


def gather_emb(path, idx):
    """rows of an embedding table for (possibly repeated) indices, read in sorted order with fadvise."""
    u, inv = np.unique(np.maximum(idx, 0), return_inverse=True)
    out = np.zeros((len(u), 128), np.int8)
    fd = os.open(path, os.O_RDONLY)
    blk = 200_000
    starts = np.arange(0, u[-1] + 1, blk)
    j = 0
    for s in starts:
        e = s + blk
        m = (u >= s) & (u < e)
        if not m.any():
            continue
        lo, hi = u[m][0], u[m][-1] + 1
        buf = os.pread(fd, (hi - lo) * 128, int(lo) * 128)
        X = np.frombuffer(buf, dtype=np.int8).reshape(-1, 128)
        out[m] = X[u[m] - lo]
        os.posix_fadvise(fd, int(lo) * 128, int(hi - lo) * 128, os.POSIX_FADV_DONTNEED)
    os.close(fd)
    return out, inv


def features(D, split, emb_path, lsh, cut):
    D = dict(D)
    D['coff'] = D['coff'].astype(np.int64)
    D['hoff'] = D['hoff'].astype(np.int64)
    n = len(D['item'])
    nf = len(D['M'])
    code = np.repeat(np.arange(nf), D['M'])
    hcode = np.repeat(np.arange(nf), D['H'])
    Fe = {}
    for j in range(5):
        Fe[f'f{j + 1}'] = D['f'][:, j]
    Fe['M'] = D['M'][code].astype(np.float32)
    Fe['H'] = D['H'][code].astype(np.float32)
    Fe['uid0'] = (D['user_id'][code] == 0).astype(np.float32)
    Fe['cat'] = D['cat'].astype(np.float32)
    CE, cinv = gather_emb(emb_path, D['eidx'])
    HE, hinv = gather_emb(emb_path, D['h_eidx'])
    U = D['uemb'].astype(np.float32) / 256
    keys = [
        'mc_all',
        'mc5',
        'mc20',
        'meanc20',
        'seed_pos',
        'seed_ty',
        'seed_gs',
        'seed_rank',
        'cu',
        'ccent',
        'ccat',
        'ndup',
        'streak',
        'hc_share20',
    ]
    for k in keys:
        Fe[k] = np.zeros(n, np.float32)
    for i in range(nf):
        a, b = D['coff'][i], D['coff'][i + 1]
        ha, hb = D['hoff'][i], D['hoff'][i + 1]
        ce = CE[cinv[a:b]].astype(np.float32) / 256
        ce[D['eidx'][a:b] < 0] = 0
        Fe['cu'][a:b] = ce @ U[i]
        cen = ce.mean(0)
        Fe['ccent'][a:b] = ce @ (cen / (np.linalg.norm(cen) + 1e-9))
        cc = D['cat'][a:b]
        for c in np.unique(cc):
            m = cc == c
            v = ce[m].mean(0)
            Fe['ccat'][a:b][m] = ce[m] @ (v / (np.linalg.norm(v) + 1e-9))
        Fe['ndup'][a:b] = (ce @ ce.T >= 0.95).sum(1) - 1
        if hb == ha:
            Fe['seed_pos'][a:b] = 300
            continue
        he = HE[hinv[ha:hb]].astype(np.float32) / 256
        hi = D['h_eidx'][ha:hb]
        he[hi < 0] = 0
        S = ce @ he.T
        S[:, hi < 0] = -1
        j = S.argmax(1)
        mc = S[np.arange(b - a), j]
        Fe['mc_all'][a:b] = mc
        Fe['mc5'][a:b] = S[:, :5].max(1)
        Fe['mc20'][a:b] = S[:, :20].max(1)
        Fe['meanc20'][a:b] = S[:, :20].mean(1)
        Fe['seed_pos'][a:b] = j
        Fe['seed_ty'][a:b] = D['h_type'][ha:hb][j]
        _, ginv, gcnt = np.unique(j, return_inverse=True, return_counts=True)
        Fe['seed_gs'][a:b] = gcnt[ginv]
        o = np.lexsort((-mc, j))
        rr = np.empty(b - a)
        st = 0
        js = j[o]
        for t in range(len(o)):
            if t > 0 and js[t] != js[t - 1]:
                st = t
            rr[o[t]] = t - st
        Fe['seed_rank'][a:b] = rr
        hc = D['h_cat'][ha:hb]
        L = np.argmax(hc != hc[0]) if (hc != hc[0]).any() else len(hc)
        Fe['streak'][a:b] = np.where(cc == hc[0], L, 0)
        h20 = hc[:20]
        Fe['hc_share20'][a:b] = np.array([(h20 == c).mean() for c in cc])

    ts_row = np.repeat(D['ts'], D['M']).astype(np.int64)
    A = pl.DataFrame(
        {'r': np.arange(n), 'it': D['item'].astype(np.int64), 'ts': ts_row, 'f5': D['f'][:, 4], 'f1': D['f'][:, 0]}
    ).sort(['it', 'ts'])
    A = A.with_columns(
        pl.col('ts').shift(-1).over('it').alias('tn'),
        pl.col('f5').shift(-1).over('it').alias('f5n'),
        pl.col('f1').shift(-1).over('it').alias('f1n'),
        pl.len().over('it').alias('k'),
    ).sort('r')
    hn = A['tn'].is_not_null().to_numpy()
    Fe['fut_gap_h'] = np.where(hn, (A['tn'].fill_null(0).to_numpy() - ts_row) / 3600, -1).astype(np.float32)
    Fe['fut_d5'] = np.where(hn, A['f5n'].fill_null(0).to_numpy() - D['f'][:, 4], 0).astype(np.float32)
    Fe['f1_const'] = np.where(hn, (A['f1n'].fill_null(-1).to_numpy() == D['f'][:, 0]).astype(np.float32), 0)

    b = lsh[np.maximum(D['eidx'], 0)]
    excl = None
    if split == 'train':
        excl = ((D['pos'] < 30).astype(float), ((D['pos'] < 30) & (D['tgt'] > 0)).astype(float))
    Fe['lsh_ctr'], Fe['lsh_n'] = [x.astype(np.float32) for x in bucket_feats(b, cut, excl)]
    names = sorted(Fe)
    return np.column_stack([Fe[k] for k in names]).astype(np.float32), names, code


def main():
    stage = sys.argv[1]
    rate = float(sys.argv[2]) if len(sys.argv) > 2 else 0.08
    if stage in ('hash', 'all') or (MEM and stage in ('fit', 'smoke')):
        stage_hash()
    if stage in ('stats', 'all') or (MEM and stage in ('fit', 'smoke')):
        stage_stats()
    if stage in ('fit', 'all', 'smoke'):
        D = load_sample(rate)
        lsh_tr = get_lsh('train')
        X, names, code = features(D, 'train', f'{DATA}/train/item_embeddings/data.memmap', lsh_tr, 10**9)
        del lsh_tr
        _RAM.pop('lsh_train', None)
        y = D['tgt'].astype(np.int64)
        grp = np.bincount(code)
        params = dict(
            objective='lambdarank',
            learning_rate=0.05,
            num_leaves=63,
            min_data_in_leaf=500,
            feature_fraction=0.8,
            bagging_fraction=0.8,
            bagging_freq=1,
            lambda_l2=10.0,
            num_threads=NTH,
            verbose=-1,
            lambdarank_truncation_level=40,
            label_gain=[0, 1],
        )
        nfe = len(grp)
        va = np.zeros(nfe, bool)
        va[rng.choice(nfe, max(1, nfe // 20), replace=False)] = True
        vr = va[code]
        dtr = lgb.Dataset(X[~vr], y[~vr], group=grp[~va])
        dva = lgb.Dataset(X[vr], y[vr], group=grp[va])
        bst = lgb.train(
            params, dtr, num_boost_round=1500, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)]
        )
        print(
            'best iter',
            bst.best_iteration,
            'feature gain top:',
            sorted(zip(bst.feature_importance('gain').round(0), names), reverse=True)[:12],
            flush=True,
        )
        if not NOWRITE:
            bst.save_model(f'{OUT}/model_{rate}.txt')
        for split, tables in (('val', ('val', 'val_k4', 'val_k7')), ('test', ('test',))):
            Dd = load_split(split)
            lsh_s = get_lsh(split)
            for tab in tables:
                Xs, _, cs = features(
                    Dd, split, f'{DATA}/{split}/item_embeddings/data.memmap', lsh_s, DAYCUT.get(tab, 10**9)
                )
                s = bst.predict(Xs, num_iteration=bst.best_iteration)
                if COMPACT:
                    np.save(f'{OUT}/trgbdt_{tab}.npy', s.astype(np.float32))
                elif not NOWRITE:
                    pl.DataFrame(
                        {
                            'feed_id': np.repeat(Dd['feed_id'], Dd['M']).astype(np.int64),
                            'item_id': Dd['item'].astype(np.int64),
                            'score': s,
                        }
                    ).write_parquet(f'{OUT}/trgbdt_{tab}.parquet')
                if split == 'val':
                    from lib import ndcg_feed

                    print(tab, 'single NDCG (all val feeds)', ndcg_feed(cs, Dd['tgt'], s).mean(), flush=True)
                if stage == 'smoke':
                    break
            if stage == 'smoke':
                break


if __name__ == '__main__':
    main()
