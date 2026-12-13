import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl

from cache_utils import load, ndcg_feed

CACHE = os.path.join(os.environ.get('HOME', '.'), 'anonlink_cache')


def scored_mask(D):
    df = pl.DataFrame({'i': np.arange(len(D['M'])), 'u': D['user_id'], 'ts': D['ts']})
    m = D['user_id'] == 0
    m[df.filter(pl.col('u') > 0).sort(['ts', 'i']).group_by('u').agg(pl.col('i').last())['i'].to_numpy()] = True
    return m


def bigram_links(D):
    H = D['H']
    g = np.repeat(np.arange(len(H)), H)
    pos = np.arange(len(D['h_item'])) - np.repeat(D['hoff'][:-1], H)
    Hf = pl.DataFrame({'g': g.astype(np.int64), 'pos': pos.astype(np.int32), 'it': D['h_item'].astype(np.int64)})
    B = Hf.with_columns(pl.col('it').shift(-1).over('g').alias('it2')).drop_nulls('it2')
    B = (
        B.filter(pl.col('it') != pl.col('it2'))
        .with_columns((pl.col('it') * 200_000_000 + pl.col('it2')).alias('k'))
        .select('g', 'pos', 'k')
    )
    kc = B.group_by('k').agg(pl.col('g').n_unique().alias('nk'))
    B = B.join(kc, on='k').filter((pl.col('nk') >= 2) & (pl.col('nk') <= 20)).drop('nk')
    P = B.join(B, on='k', suffix='_b').filter(pl.col('g') != pl.col('g_b'))
    pr = P.group_by(['g', 'g_b']).agg(
        pl.len().alias('shared'), (pl.col('pos_b') - pl.col('pos')).median().alias('shift')
    )
    pr = pr.filter((pl.col('shared') >= 3) & (pl.col('shift') > 0))
    return [(int(a), int(b), int(s)) for a, b, s in pr.select('g', 'g_b', 'shift').iter_rows()]


def emb_links(D, thr=0.95):
    U = D['uemb'].astype(np.float32)
    nrm = np.linalg.norm(U, axis=1)
    Un = U / np.maximum(nrm, 1e-6)[:, None]
    out = []
    for a in range(0, len(U), 2048):
        S = Un[a : a + 2048] @ Un.T
        ii, jj = np.nonzero(S >= thr)
        ii = ii + a
        m = (ii != jj) & (nrm[ii] > 0) & (nrm[jj] > 0)
        for i, j in zip(ii[m], jj[m]):
            if D['H'][i] == 0:
                out.append((int(i), int(j), int(D['H'][j])))
                continue
            first = D['h_item'][D['hoff'][i]]
            hb = D['h_item'][D['hoff'][j] : D['hoff'][j + 1]]
            w = np.flatnonzero(hb == first)
            if len(w) and w[0] > 0:
                out.append((int(i), int(j), int(w[0])))
            elif len(w) == 0:
                out.append((int(i), int(j), 0))
    return out


def layer(D, links, scored):
    ts = D['ts'].astype(np.int64)
    up = np.zeros(len(D['item']), bool)
    down = np.zeros(len(D['item']), bool)
    used = set()
    for a, b, sh in links:
        if not scored[a] or ts[b] <= ts[a]:
            continue
        used.add(a)
        ca, cb = D['coff'][a], D['coff'][a + 1]
        items = D['item'][ca:cb]
        if sh > 0:
            newer = D['h_item'][D['hoff'][b] : D['hoff'][b] + sh]
            up[ca:cb] |= np.isin(items, newer)
        down[ca:cb] |= np.isin(items, D['item'][D['coff'][b] : D['coff'][b + 1]])
    down &= ~up
    return up, down, sorted(used)


def apply(code, s, up, down):
    s = s.astype(np.float64).copy()
    nf = code.max() + 1
    mx = np.full(nf, -np.inf)
    np.maximum.at(mx, code, s)
    mn = np.full(nf, np.inf)
    np.minimum.at(mn, code, s)
    span = mx - mn + 1.0
    s[up] = s[up] + span[code[up]] + 1.0
    s[down] = s[down] - span[code[down]] - 1.0
    return s


def main():
    V = load('val')
    sv = scored_mask(V)
    links_v = bigram_links(V) + emb_links(V)
    up, down, used = layer(V, links_v, sv)
    y = V['tgt']
    print(
        f'VAL: scored feeds touched {len(used)}; up rows {up.sum()} CTR {y[up].mean() if up.any() else float("nan"):.3f}; '
        f'down rows {down.sum()} CTR {y[down].mean() if down.any() else float("nan"):.4f}'
    )
    B = np.load(f'{CACHE}/final8_bag_coh_skm_val.npz')
    kb = pl.DataFrame(
        {'feed_id': B['feed_id'].astype(np.int64), 'item_id': B['item_id'].astype(np.int64), 's': B['priv_k7']}
    )
    kv = pl.DataFrame(
        {'feed_id': np.repeat(V['feed_id'], V['M']).astype(np.int64), 'item_id': V['item'].astype(np.int64)}
    ).with_row_index('r')
    s = kv.join(kb, on=['feed_id', 'item_id'], how='left').sort('r')['s'].to_numpy()
    n0 = ndcg_feed(V['code'], y, s)
    n1 = ndcg_feed(V['code'], y, apply(V['code'], s, up, down))
    print(
        f'VAL final8 k7 NDCG scored {n0[sv].mean():.6f} -> {n1[sv].mean():.6f} (delta {n1[sv].mean() - n0[sv].mean():+.6f}); '
        f'touched feeds mean delta {(n1 - n0)[used].mean() if used else 0:+.4f}, worse in {(n1 < n0 - 1e-12)[used].sum()} of {len(used)}'
    )

    T = load('test')
    st = scored_mask(T)
    lb, le = bigram_links(T), emb_links(T)
    up, down, used = layer(T, lb + le, st)
    ub, _, usedb = layer(T, lb, st)
    print(
        f'TEST: scored feeds touched {len(used)} (bigram {len(usedb)}); uid0 among them {(T["user_id"][used] == 0).sum()}; up rows {up.sum()}, down rows {down.sum()}'
    )
    pub = T['ts'] <= 1790497920
    print(f'   Public touched {pub[used].sum()}, Private {(~pub[used]).sum()}')
    keys = pl.DataFrame(
        {'feed_id': np.repeat(T['feed_id'], T['M']).astype(np.int64), 'item_id': T['item'].astype(np.int64)}
    ).with_row_index('r')
    for path in sys.argv[1:]:
        sub = pl.read_parquet(path)
        j = keys.join(
            sub.with_columns(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64)),
            on=['feed_id', 'item_id'],
            how='left',
        ).sort('r')
        assert j['score'].null_count() == 0
        s2 = apply(T['code'], j['score'].to_numpy(), up, down)

        o = np.lexsort((s2, T['code']))
        rk = np.empty(len(s2))
        rk[o] = np.arange(len(s2)) - np.repeat(T['coff'][:-1], T['M'])
        out = keys.drop('r').with_columns(pl.Series('score', (rk / 4096.0).astype(np.float32)))
        res = (
            sub.select('feed_id', 'item_id')
            .with_row_index('_i')
            .join(
                out.with_columns(
                    pl.col('feed_id').cast(sub['feed_id'].dtype), pl.col('item_id').cast(sub['item_id'].dtype)
                ),
                on=['feed_id', 'item_id'],
                how='left',
            )
            .sort('_i')
            .drop('_i')
        )
        assert res.height == sub.height and res['score'].null_count() == 0

        fid = np.repeat(T['feed_id'], T['M'])
        same = np.isin(T['code'], np.array(used, dtype=np.int64), invert=True)
        a0 = j['score'].to_numpy()[same]
        a1 = s2[same]
        oc = T['code'][same]
        r0 = np.lexsort((a0, oc))
        r1 = np.lexsort((a1, oc))
        assert np.array_equal(r0, r1), 'order changed outside touched feeds'
        outp = os.path.join(CACHE, os.path.basename(path).replace('.parquet', '_anonlink.parquet'))
        res.write_parquet(outp)
        print('saved', outp, res.height)


if __name__ == '__main__':
    main()
