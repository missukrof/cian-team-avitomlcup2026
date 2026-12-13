"""Post-processing 'cross-feed': lift candidates that appear in the history of a LATER feed of the same user (same part).
Histories are refreshed by the feed time, so a click in feed f often shows up as an event in the history of the user's next feed g.
Uses only inputs of the same part (no labels); val and test are handled identically (test lies after val, so only test-internal matches).
  later - item_id of the candidate is in the history of any later feed of the same user
  next  - ... of the NEXT feed (subset of 'later'; on val clicked in ~97 % of cases)
score' = score + w_later * later + w_next * next. Default w_later 0 (later-but-not-next is clicked at the base rate) and w_next 'top':
w_next = (max - min of the scores in the file) + 1, i.e. flagged candidates go to the top of their feed whatever the score scale
(works for any submission; their mutual order and the order of everything else are kept).
usage: python xfeed.py --val_in v.val.parquet [--sub_in sub.parquet --out new.parquet] [--w_later 0 --w_next 10]
       python xfeed.py --sub_in any_submission.parquet --out new.parquet      (no val scores: test only, flagged candidates on top)"""

import os, json, argparse, hashlib
import numpy as np, polars as pl

try:
    from cup import ndcg_flat
except ImportError:
    from cupnp import ndcg_flat


def flags(root, p):
    g = lambda n: np.load(f'{root}/{p}/{n}.npy')
    off, hoff, item, hitem, uid, ts = (
        g('c_off'),
        g('h_off'),
        g('c_item'),
        g('h_item'),
        g('user_id'),
        g('ts').astype(np.int64),
    )
    later = np.zeros(off[-1], np.float32)
    nxt = np.zeros(off[-1], np.float32)
    o = np.lexsort((np.arange(len(uid)), ts, uid))
    st = 0
    while st < len(o):  # walk users
        en = st
        while en + 1 < len(o) and uid[o[en + 1]] == uid[o[st]]:
            en += 1
        fs = o[st : en + 1]
        for j, a in enumerate(fs[:-1]):
            ci = item[off[a] : off[a + 1]]
            for k, b in enumerate(fs[j + 1 :]):
                if ts[b] <= ts[a]:
                    continue
                m = np.isin(ci, hitem[hoff[b] : hoff[b + 1]]).astype(np.float32)
                later[off[a] : off[a + 1]] = np.maximum(later[off[a] : off[a + 1]], m)
                if k == 0 or (nxt[off[a] : off[a + 1]].sum() == 0 and ts[b] == ts[fs[j + 1]]):
                    nxt[off[a] : off[a + 1]] = np.maximum(nxt[off[a] : off[a + 1]], m)
        st = en + 1
    return later, nxt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='./tmp/cup2/data')
    ap.add_argument('--val_in', default='')
    ap.add_argument('--sub_in', default='')
    ap.add_argument('--out', default='')
    ap.add_argument('--w_later', type=float, default=0.0)
    ap.add_argument('--w_next', type=float, default=0.0, help='<= 0: put flagged candidates on top')
    a = ap.parse_args()
    assert a.val_in or (a.sub_in and a.out), 'need --val_in and/or --sub_in with --out'
    if not a.val_in:
        return apply_test(a, None, None, {})
    off = np.load(f'{a.root}/val/c_off.npy')
    y = np.load(f'{a.root}/val/c_target.npy').astype(np.float32)
    ts = np.load(f'{a.root}/val/ts.npy').astype(np.int64)
    day = (ts + 3 * 3600) // 86400
    early = day <= day.min() + 1
    v = pl.read_parquet(a.val_in)
    s = v['score'].to_numpy().astype(np.float32)
    assert (
        len(s) == len(y)
        and (v['item_id'].to_numpy() == np.load(f'{a.root}/val/c_item.npy')).all()
        and (v['target'].to_numpy() == y).all()
    )
    L, N = flags(a.root, 'val')
    wn_val = a.w_next if a.w_next > 0 else float(s.max() - s.min() + 1 + a.w_later)
    fe = np.repeat(np.arange(len(off) - 1), np.diff(off))
    print(
        f'val: later-flag {int(L.sum())} candidates in {len(np.unique(fe[L > 0]))} feeds, CTR {y[L > 0].mean():.3f}; next-flag {int(N.sum())}, CTR {y[N > 0].mean():.3f}; '
        f'later-not-next CTR {y[(L > 0) & (N == 0)].mean():.3f}',
        flush=True,
    )

    def rep(tag, sc):
        nd = ndcg_flat(sc.astype(np.float32), y, off)
        print(f'{tag:40s} all {nd.mean():.5f} early {nd[early].mean():.5f} late {nd[~early].mean():.5f}', flush=True)
        return nd

    base = rep('base', s)
    for wl, wn in ((0, 10), (1, 10), (2, 10), (5, 10), (10, 10)):
        rep(f'+ {wl} * later + {wn} * next', s + wl * L + wn * N)
    nd = rep(f'CHOSEN w_later {a.w_later} w_next {wn_val:.3f}', s + a.w_later * L + wn_val * N)
    if not a.sub_in:
        return
    pl.DataFrame(
        {
            'feed_id': v['feed_id'],
            'item_id': v['item_id'],
            'score': (s + a.w_later * L + wn_val * N).astype(np.float32),
            'target': v['target'],
        }
    ).write_parquet(a.out.replace('.parquet', '.val.parquet'), compression='zstd')
    apply_test(
        a,
        wn_val,
        v,
        {
            'base_val': a.val_in,
            'val_all': float(nd.mean()),
            'val_early': float(nd[early].mean()),
            'val_late': float(nd[~early].mean()),
            'val_base': float(base.mean()),
        },
    )


def apply_test(a, wn_val, v, info):
    test = {k: np.load(f'{a.root}/test/{k}.npy') for k in ('feed_id', 'c_off', 'c_item')}
    Lt, Nt = flags(a.root, 'test')
    print(f'test: later-flag {int(Lt.sum())} candidates, next-flag {int(Nt.sum())}', flush=True)
    sub = pl.read_parquet(a.sub_in)
    wn_test = a.w_next if a.w_next > 0 else float(sub['score'].max() - sub['score'].min() + 1 + a.w_later)
    add = pl.DataFrame(
        {
            'feed_id': np.repeat(test['feed_id'], np.diff(test['c_off'])).astype(np.int32),
            'item_id': test['c_item'].astype(np.int32),
            'add': (a.w_later * Lt + wn_test * Nt).astype(np.float32),
        }
    )
    add = add.with_columns(
        pl.col('feed_id').cast(sub['feed_id'].dtype),
        pl.col('item_id').cast(sub['item_id'].dtype),
        k=pl.int_range(pl.len()).over(['feed_id', 'item_id']),
    )
    sub2 = sub.with_columns(k=pl.int_range(pl.len()).over(['feed_id', 'item_id'])).join(
        add, on=['feed_id', 'item_id', 'k'], how='left'
    )
    assert len(sub2) == len(sub) == len(add) and sub2['add'].null_count() == 0
    assert (sub2['feed_id'] == sub['feed_id']).all() and (sub2['item_id'] == sub['item_id']).all()
    sdt = sub['score'].dtype if sub['score'].dtype.is_float() else pl.Float64  # keep the precision of the input scores
    sub2 = sub2.with_columns((pl.col('score').cast(sdt) + pl.col('add').cast(sdt)).alias('score')).select(sub.columns)
    print('rows changed in test:', int((sub2['score'] != sub['score']).sum()), flush=True)
    sub2.write_parquet(a.out, compression='zstd')
    md5 = hashlib.md5(open(a.out, 'rb').read()).hexdigest()
    json.dump(
        {
            'base_sub': a.sub_in,
            'w_later': a.w_later,
            'w_next_val': wn_val,
            'w_next_test': wn_test,
            **info,
            'test_later': int(Lt.sum()),
            'test_next': int(Nt.sum()),
            'md5': md5,
            'rows': len(sub2),
        },
        open(a.out + '.json', 'w'),
    )
    print('WROTE', a.out, md5, len(sub2))


if __name__ == '__main__':
    main()
