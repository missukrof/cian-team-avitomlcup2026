import os
import hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

RAW = Path('data/competition')
HO = Path(os.environ.get('SHARED_ROOT', '../../..')) / 'sasha/avito_cup_gemini/stack/handoff_1206'
C51 = Path('work/fresh12_1126/share_c51b')
OUT = Path('work/fresh12_1126/agy/subs')

ss = pq.read_table(RAW / 'sample_submission.parquet', columns=['feed_id', 'item_id'])
ref_fid = ss['feed_id'].to_numpy().astype(np.int64)
ref_iid = ss['item_id'].to_numpy().astype(np.int64)
N = len(ref_fid)
ref_key = ref_fid * (1 << 32) + ref_iid
_, inv_f, cnt_f = np.unique(ref_fid, return_inverse=True, return_counts=True)
nF = len(cnt_f)


def zfeed(s):
    s = np.asarray(s, dtype=np.float64)
    mu = np.bincount(inv_f, weights=s, minlength=nF) / cnt_f
    d = s - mu[inv_f]
    sd = np.sqrt(np.bincount(inv_f, weights=d * d, minlength=nF) / np.maximum(cnt_f - 1, 1))
    sd[cnt_f < 2] = 0.0
    return d / (sd[inv_f] + 1e-6)


def rd(p):
    t = pq.read_table(p, columns=['feed_id', 'item_id', 'score'])
    f, i, s = (
        t['feed_id'].to_numpy().astype(np.int64),
        t['item_id'].to_numpy().astype(np.int64),
        t['score'].to_numpy().astype(np.float64),
    )
    if np.array_equal(f, ref_fid) and np.array_equal(i, ref_iid):
        return s
    k = f * (1 << 32) + i
    o = np.argsort(k)
    pos = o[np.searchsorted(k[o], ref_key)]
    assert np.array_equal(k[pos], ref_key)
    return s[pos]


# Compute exact flags (identical to step4_pub30_and_build.py, verified 0/2904806 diffs)
def load_split(sp):
    d = pd.concat(
        [
            pq.read_table(p, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'history__item_id']).to_pandas()
            for p in sorted((RAW / sp / 'impressions').glob('*.parquet'))
        ],
        ignore_index=True,
    )
    d['split'] = sp
    return d


F = pd.concat([load_split('val'), load_split('test')], ignore_index=True)
fid_arr, uid_arr, ts_arr, split_arr = (
    F['feed_id'].to_numpy().astype(np.int64),
    F['user_id'].to_numpy().astype(np.int64),
    F['timestamp'].to_numpy().astype(np.int64),
    F['split'].to_numpy(),
)
hist_sets, item_to_hfeeds, fid_to_meta, uid_to_feeds = {}, defaultdict(list), {}, defaultdict(list)
for idx in range(len(F)):
    fid = int(fid_arr[idx])
    u = int(uid_arr[idx])
    fid_to_meta[fid] = (u, int(ts_arr[idx]), split_arr[idx])
    if u > 0:
        uid_to_feeds[u].append(idx)
    h = F['history__item_id'].iat[idx]
    hs = set(int(x) for x in h if x > 0) if (h is not None and len(h) > 0) else set()
    hist_sets[fid] = hs
    for x in hs:
        item_to_hfeeds[x].append(fid)

fp_set, fn_set = set(), set()
for u, idxs in uid_to_feeds.items():
    if len(idxs) < 2:
        continue
    idxs_s = sorted(idxs, key=lambda k: int(ts_arr[k]))
    for ai in range(len(idxs_s)):
        ia = idxs_s[ai]
        if split_arr[ia] != 'test':
            continue
        fa, ta, ca, ha = (
            int(fid_arr[ia]),
            int(ts_arr[ia]),
            set(int(x) for x in F['item_id'].iat[ia]),
            hist_sets[int(fid_arr[ia])],
        )
        for bi in range(ai + 1, len(idxs_s)):
            ib = idxs_s[bi]
            if int(ts_arr[ib]) <= ta:
                continue
            fb = int(fid_arr[ib])
            hb = hist_sets[fb]
            cb = set(int(x) for x in F['item_id'].iat[ib])
            for x in (ca & hb) - ha:
                fp_set.add((fa, x))
            for x in ca & cb:
                fn_set.add((fa, x))

link_set, pair_cache = set(fp_set), {}
for idx in range(len(F)):
    if split_arr[idx] != 'test':
        continue
    fa = int(fid_arr[idx])
    ha = hist_sets[fa]
    if len(ha) < 20:
        continue
    ta = int(ts_arr[idx])
    for x in F['item_id'].iat[idx]:
        x = int(x)
        if x in ha or (fa, x) in link_set:
            continue
        for fb in item_to_hfeeds.get(x, ()):
            if fb == fa or fid_to_meta[fb][1] <= ta:
                continue
            c_ab = pair_cache.get((fa, fb))
            if c_ab is None:
                hb = hist_sets[fb]
                c_ab = 0 if len(hb) < 20 else len(ha & hb)
                pair_cache[(fa, fb)] = c_ab
            if c_ab >= 20:
                link_set.add((fa, x))
                break

fp_uid = np.fromiter((1 if (f, i) in fp_set else 0 for f, i in zip(ref_fid, ref_iid)), dtype=np.int8, count=N)
fn_uid = np.fromiter((1 if (f, i) in fn_set else 0 for f, i in zip(ref_fid, ref_iid)), dtype=np.int8, count=N)
link_all = np.fromiter((1 if (f, i) in link_set else 0 for f, i in zip(ref_fid, ref_iid)), dtype=np.int8, count=N)


def apply_rules(sc):
    s1 = np.asarray(sc, dtype=np.float64) + 1e4 * fp_uid - 1e4 * ((fn_uid == 1) & (fp_uid == 0))
    r1 = (
        pd.DataFrame({'f': ref_fid, 's': s1})
        .groupby('f', sort=False)['s']
        .rank(method='first')
        .to_numpy(dtype=np.float64)
    )
    s2 = zfeed(r1) + 1e4 * link_all
    return (
        pd.DataFrame({'f': ref_fid, 's': s2})
        .groupby('f', sort=False)['s']
        .rank(method='first')
        .to_numpy(dtype=np.float32)
    )


zc46 = zfeed(rd(C51 / 'parts/c46a_main_test.parquet'))
zc46_zs = zfeed(rd(C51 / 'parts/c46a_zs_test.parquet'))
zzp9 = zfeed(rd(C51 / 'parts/zero_p9_v33_test.parquet'))
zs11 = zfeed(rd(HO / 'sasha_FULL_ALL11_w490_PRELEAK_test.parquet'))
zj2 = zfeed(rd(HO / 'sasha_JOINT2_s1801_test.parquet'))

m1a = zfeed(0.28 * zc46 + 0.30 * zzp9 + 0.42 * zs11)
m2a = zfeed(0.26 * zc46_zs + 0.32 * zzp9 + 0.42 * zs11)

for nm, sc in [
    ('m3a_3pil_sA11_j2w06', 0.94 * m1a + 0.06 * zj2),
    ('m3b_zs_3pil_sA11_j2w06', 0.94 * m2a + 0.06 * zj2),
]:
    fin = apply_rules(sc)
    p = OUT / f'{nm}.parquet'
    pq.write_table(
        pa.table(
            {
                'feed_id': pa.array(ref_fid.astype(np.int32), type=pa.int32()),
                'item_id': pa.array(ref_iid.astype(np.int32), type=pa.int32()),
                'score': pa.array(fin, type=pa.float32()),
            }
        ),
        p,
        compression='zstd',
    )
    md5 = hashlib.md5(p.read_bytes()).hexdigest()
    print(f'SAVED {p.name}: rows={N:,}, md5={md5}, size={p.stat().st_size / 1e6:.1f}MB')
