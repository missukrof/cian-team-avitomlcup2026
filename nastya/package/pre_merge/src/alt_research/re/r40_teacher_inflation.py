import sys

sys.path.insert(0, 're')
from stackjudge import *

MEM = [
    'h100_2026-11-21/e7v3/e5_e7v3_s29_{}.parquet',
    'h100_2026-11-21/e7v3/e5j_e7v3_s29_{}.parquet',
    's9_results_2026-11-21/x/e4_s9_s60_{}.parquet',
    'm3_results_2026-11-22/x/e4_e7_dro_s52_{}.parquet',
    'e9_results_2026-11-24/x/e5j_e9_s29_{}.parquet',
]


def feeds_ndcg(fid_rows, y, s):
    """per-feed NDCG for arbitrary rows (ties broken by a fixed random draw)"""
    u, c = np.unique(fid_rows, return_inverse=True)
    m = len(u)
    cnt_ = np.bincount(c, minlength=m)
    st_ = np.r_[0, np.cumsum(cnt_)[:-1]]
    tb = np.random.default_rng(0).random(len(c))
    o = np.lexsort((tb, -s, c))
    r = np.arange(len(c)) - st_[c[o]]
    npos_ = np.bincount(c, y, minlength=m).astype(int)
    dcg = np.bincount(c[o], y[o] / np.log2(r + 2), minlength=m)
    return np.where(npos_ > 0, dcg / np.maximum(cs[npos_], 1e-12), 1.0), npos_


new5_val = sum(col(H + p.format('val')) for p in MEM) / len(MEM)
e11_val = col(H + 'e11_results/x/e5_e11_s82_val.parquet')
e11j_val = col(H + 'e11_results/x/e5j_e11_s82_val.parquet')
nv = {k: ndcg(x) for k, x in [('new5', new5_val), ('e11', e11_val), ('e11j', e11j_val)]}
g_val = (nv['new5'] - nv['e11'])[keep].mean()

z = np.load('analysis/cache/r40/r40_teacher_hold.npz')
T = pl.DataFrame(
    {
        'feed_id': z['feed'].astype(np.int64),
        'item_id': z['item'].astype(np.int64),
        'tgt': z['tgt'].astype(np.int8),
        'teacher': z['teacher'],
    }
)
h = (
    pl.read_parquet(H + 'e11_results/x/e5_e11_s82_hold.parquet')
    .rename({'score': 'e11'})
    .join(
        pl.read_parquet(H + 'e11_results/x/e5j_e11_s82_hold.parquet').select(
            'feed_id', 'item_id', pl.col('score').alias('e11j')
        ),
        on=['feed_id', 'item_id'],
    )
)
j = h.join(T, on=['feed_id', 'item_id'], how='inner')
assert j.height == h.height == T.height, (j.height, h.height, T.height)
assert (j['target'] == j['tgt']).all(), 'labels of the hold-out file and of the store differ'
fr = j['feed_id'].to_numpy()
y = j['target'].to_numpy().astype(float)
nh = {k: feeds_ndcg(fr, y, j[k].to_numpy().astype(float))[0] for k in ('teacher', 'e11', 'e11j')}
g_hold = (nh['teacher'] - nh['e11']).mean()
I = g_hold - g_val
se = lambda d: d.std() / np.sqrt(len(d))
print(
    f'val  (scored {keep.sum()} feeds): new5 {nv["new5"][keep].mean():.5f} | E11 {nv["e11"][keep].mean():.5f} | E11j {nv["e11j"][keep].mean():.5f} | g_val {g_val:+.5f} ± {se((nv["new5"] - nv["e11"])[keep]):.5f}'
)
print(
    f'hold (30k train feeds, random order, E11 out-of-sample, new5 members in-sample): teacher {nh["teacher"].mean():.5f} | E11 {nh["e11"].mean():.5f} | E11j {nh["e11j"].mean():.5f} | g_hold {g_hold:+.5f} ± {se(nh["teacher"] - nh["e11"]):.5f}'
)
print(
    f'inflation I = g_hold - g_val = {I:+.5f}   (rule: >= +0.010 -> level A justified; < +0.004 -> scheme closed; between -> ambiguous)'
)
for nm, a, b, m in [
    ('val', nv['new5'], nv['e11'], keep),
    ('hold', nh['teacher'], nh['e11'], np.ones(len(nh['e11']), bool)),
]:
    d = (a - b)[m]
    print(
        f'  {nm}: teacher better than E11 by > 0.1 in {np.mean(d > 0.1):.1%} of feeds, worse by > 0.1 in {np.mean(d < -0.1):.1%}'
    )

Mh = np.bincount(np.unique(fr, return_inverse=True)[1])
Mv = Mf
for lo, hi in [(0, 60), (60, 120), (120, 10**6)]:
    mv = keep & (Mv > lo) & (Mv <= hi)
    mh = (Mh > lo) & (Mh <= hi)
    print(
        f'  M in ({lo},{hi}]: g_val {(nv["new5"] - nv["e11"])[mv].mean():+.5f} (n {mv.sum()}) | g_hold {(nh["teacher"] - nh["e11"])[mh].mean():+.5f} (n {mh.sum()})'
    )
