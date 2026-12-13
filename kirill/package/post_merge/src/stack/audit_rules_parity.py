import os
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RAW = Path('data/competition')
HO = Path(os.environ.get('SHARED_ROOT', '../../..')) / 'sasha/avito_cup_gemini/stack/handoff_1206'
C51 = Path('work/fresh12_1126/share_c51b')
SUB = Path('work/fresh12_1126/agy/subs')


def rd_pq(p):
    t = pq.read_table(p, columns=['feed_id', 'item_id', 'score'])
    return (
        t['feed_id'].to_numpy().astype(np.int64),
        t['item_id'].to_numpy().astype(np.int64),
        t['score'].to_numpy().astype(np.float64),
    )


def align_to(ref_fid, ref_iid, fid, iid, s):
    if np.array_equal(ref_fid, fid) and np.array_equal(ref_iid, iid):
        return s
    rk = ref_fid * (1 << 32) + ref_iid
    kk = fid * (1 << 32) + iid
    o = np.argsort(kk)
    pos = o[np.searchsorted(kk[o], rk)]
    assert np.array_equal(kk[pos], rk)
    return s[pos]


# 1. Compute Sasha leak_sub (fp, fn) directly from raw val+test impressions
def load_split(sp):
    dfs = []
    for p in sorted((RAW / sp / 'impressions').glob('*.parquet')):
        t = pq.read_table(p, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'history__item_id'])
        dfs.append(t.to_pandas())
    d = pd.concat(dfs, ignore_index=True)
    d['split'] = sp
    return d


F = pd.concat([load_split('val'), load_split('test')], ignore_index=True)
fe = F.loc[F['user_id'] > 0, ['feed_id', 'user_id', 'timestamp']]
pairs = fe.merge(fe, on='user_id', suffixes=('', '_b'))
pairs = pairs.loc[pairs['timestamp_b'] > pairs['timestamp'], ['feed_id', 'feed_id_b']]

# Build dict feed_id -> set of hist items (>0) and cand items
test_fids_set = set(F.loc[F['split'] == 'test', 'feed_id'].tolist())
pairs_t = pairs.loc[pairs['feed_id'].isin(test_fids_set)]
needed_fids = set(pairs_t['feed_id']).union(set(pairs_t['feed_id_b']))
F_need = F.loc[F['feed_id'].isin(needed_fids)]
hist_map = {}
cand_map = {}
for row in F_need.itertuples(index=False):
    h = row.history__item_id
    hist_map[int(row.feed_id)] = set(int(x) for x in h if x > 0) if h is not None else set()
    c = row.item_id
    cand_map[int(row.feed_id)] = set(int(x) for x in c) if c is not None else set()

fp_set = set()
fn_set = set()
for fid_a, fid_b in zip(pairs_t['feed_id'].tolist(), pairs_t['feed_id_b'].tolist()):
    ca = cand_map[fid_a]
    ha = hist_map[fid_a]
    hb = hist_map[fid_b]
    cb = cand_map[fid_b]
    for x in (ca & hb) - ha:
        fp_set.add((fid_a, x))
    for x in ca & cb:
        fn_set.add((fid_a, x))

print(
    f'Exact uid-leak on test: fp_rows={len(fp_set)} ({len({f for f, _ in fp_set})} feeds), fn_rows={len(fn_set)} ({len({f for f, _ in fn_set})} feeds), fn_only={len(fn_set - fp_set)}'
)

# Load our c51b_fut116, c46a, rule_fut, and sasha pre/fin
tf, ti, ts_c51b = rd_pq(C51 / 'c51b_test.parquet')
tf2, ti2, ts_c51b_fut = rd_pq(SUB / 'c51b_warmC_p9_v33_a45_fut116.parquet')
ts_c51b_fut = align_to(tf, ti, tf2, ti2, ts_c51b_fut)
tf3, ti3, ts_c46a = rd_pq(C51 / 'parts/c46a_main_test.parquet')
ts_c46a = align_to(tf, ti, tf3, ti3, ts_c46a)
tf4, ti4, rule_fut = rd_pq(C51 / 'parts/rule_future_feed_test.parquet')
rule_fut = align_to(tf, ti, tf4, ti4, rule_fut)
tf5, ti5, s_pre = rd_pq(HO / 'sasha_FULL_ALL11_w490_PRELEAK_test.parquet')
s_pre = align_to(tf, ti, tf5, ti5, s_pre)
tf6, ti6, s_fin = rd_pq(HO / 'sasha_FULL_ALL11_w490_FINAL_test.parquet')
s_fin = align_to(tf, ti, tf6, ti6, s_fin)

# Check which rows Sasha moved to top (rank_fin > M - k while rank_pre wasn't) vs bottom
df = pd.DataFrame(
    {'feed_id': tf, 'item_id': ti, 'pre': s_pre, 'fin': s_fin, 'c51f': ts_c51b_fut, 'c46a': ts_c46a, 'rfut': rule_fut}
)
df['r_pre'] = df.groupby('feed_id')['pre'].rank(method='first')
df['r_fin'] = df.groupby('feed_id')['fin'].rank(method='first')
df['r_c51f'] = df.groupby('feed_id')['c51f'].rank(method='first')
df['r_c46a'] = df.groupby('feed_id')['c46a'].rank(method='first')
df['M'] = df.groupby('feed_id')['pre'].transform('size')
df['fp_uid'] = [1 if (f, x) in fp_set else 0 for f, x in zip(tf, ti)]
df['fn_uid'] = [1 if (f, x) in fn_set else 0 for f, x in zip(tf, ti)]

# Find exact rows promoted by Sasha link (top of s_fin where rank jumped dramatically or fp_uid==1)
# Check how many feeds have fp_uid>0 vs rule_fut>0 vs sasha rank diff
fp_feeds = set(df.loc[df['fp_uid'] == 1, 'feed_id'].unique())
fn_feeds = set(df.loc[(df['fn_uid'] == 1) & (df['fp_uid'] == 0), 'feed_id'].unique())
fut_feeds = set(df.loc[df['rfut'] > 0.5, 'feed_id'].unique())
sasha_diff_feeds = set(df.loc[df['r_pre'] != df['r_fin'], 'feed_id'].unique())

print(
    f'fp_uid feeds={len(fp_feeds)}, fn_only feeds={len(fn_feeds)}, fut116 feeds={len(fut_feeds)}, sasha_diff feeds={len(sasha_diff_feeds)}'
)
print(f'fut116 - fp_uid = {len(fut_feeds - fp_feeds)} (these are anon-linked feeds in our fut116!)')
print(f'fp_uid - fut116 = {len(fp_feeds - fut_feeds)}')
print(
    f'sasha_diff - (fp_uid | fn_only) = {len(sasha_diff_feeds - fp_feeds - fn_feeds)} (these are anon-linked feeds in Sasha!)'
)

# Inspect the 14 feeds in fut116 - sasha_diff and 2 feeds in sasha_diff - fut116!
only_fut = sorted(fut_feeds - sasha_diff_feeds)
only_sasha = sorted(sasha_diff_feeds - fut_feeds)
print(f'\nOnly fut116 ({len(only_fut)}): {only_fut[:20]}')
for fid in only_fut[:10]:
    sub = df[df['feed_id'] == fid]
    nfp = int(sub['fp_uid'].sum())
    nfn = int(sub['fn_uid'].sum())
    top_c46 = sub.nlargest(3, 'c46a')[['item_id', 'c46a', 'r_pre', 'r_fin', 'M', 'fp_uid']].to_dict('records')
    print(
        f'  feed {fid}: M={len(sub)} fp_uid={nfp} fn_uid={nfn} top_c46a={[(r["item_id"], round(r["c46a"], 2), int(r["r_pre"]), int(r["r_fin"]), r["fp_uid"]) for r in top_c46]}'
    )

print(f'\nOnly Sasha ({len(only_sasha)}): {only_sasha}')
for fid in only_sasha:
    sub = df[df['feed_id'] == fid]
    ch = sub[sub['r_pre'] != sub['r_fin']].sort_values('r_fin', ascending=False)
    print(
        f'  feed {fid}: M={len(sub)} fp_uid={int(sub["fp_uid"].sum())} fn_uid={int(sub["fn_uid"].sum())} changed_rows={len(ch)}'
    )
    for r in ch.head(5).itertuples():
        print(
            f'    item={r.item_id} r_pre={int(r.r_pre)}->r_fin={int(r.r_fin)} r_c51f={int(r.r_c51f)} c46a={r.c46a:.2f} fp={r.fp_uid} fn={r.fn_uid}'
        )

# Check specifically feed 1483874 (the +0.433 bp public feed!)
print('\n=== FEED 1483874 CHECK ===')
sub = df[df['feed_id'] == 1483874].sort_values('r_fin', ascending=False).head(5)
for r in sub.itertuples():
    print(
        f'  item={r.item_id} M={r.M} r_pre={int(r.r_pre)} r_fin={int(r.r_fin)} r_c51f={int(r.r_c51f)} c46a={r.c46a:.2f} fp={r.fp_uid} fn={r.fn_uid}'
    )

# Check across ALL fp_uid rows: does c51b_fut put them at the top?
m_fp = df['fp_uid'] == 1
n_fp_per_feed = df.groupby('feed_id')['fp_uid'].transform('sum')
c51f_top_ok = (df.loc[m_fp, 'r_c51f'] > df.loc[m_fp, 'M'] - n_fp_per_feed[m_fp]).mean()
sfin_top_ok = (df.loc[m_fp, 'r_fin'] > df.loc[m_fp, 'M'] - n_fp_per_feed[m_fp]).mean()
c46a_top_ok = (df.loc[m_fp, 'r_c46a'] > df.loc[m_fp, 'M'] - n_fp_per_feed[m_fp]).mean()
print(f'\nFraction of fp_uid rows ({m_fp.sum()}) strictly at top of feed:')
print(f'  sasha_FINAL: {sfin_top_ok:.4f}')
print(f'  c51b_fut116: {c51f_top_ok:.4f}')
print(f'  c46a_main:   {c46a_top_ok:.4f}')
