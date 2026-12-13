import hashlib, json, os, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

T0 = time.time()
RAW = Path(os.environ['AVITO_RAW'])  # [repo] was $AVITO_RAW
HO = Path(os.environ['M1A_VIEW']) / 'handoff_1206'  # [repo] was $SHARED/sasha/avito_cup_gemini/stack/handoff_1206
C51 = Path(os.environ['M1A_VIEW']) / 'share_c51b'  # [repo] was $WORK/fresh12_1126/share_c51b
SUB = Path(os.environ['M1A_VIEW']) / 'agy_subs'  # [repo] was $WORK/fresh12_1126/agy/subs

# 1. Load sample_submission exact order (reference order for all outputs)
ss = pq.read_table(RAW / 'sample_submission.parquet', columns=['feed_id', 'item_id'])
ref_fid = ss['feed_id'].to_numpy().astype(np.int64)
ref_iid = ss['item_id'].to_numpy().astype(np.int64)
N = len(ref_fid)
ref_key = ref_fid * (1 << 32) + ref_iid
print(f'Reference sample_submission: {N:,} rows')


def rd_aligned(p):
    t = pq.read_table(p, columns=['feed_id', 'item_id', 'score'])
    f = t['feed_id'].to_numpy().astype(np.int64)
    i = t['item_id'].to_numpy().astype(np.int64)
    s = t['score'].to_numpy().astype(np.float64)
    if np.array_equal(f, ref_fid) and np.array_equal(i, ref_iid):
        return s
    k = f * (1 << 32) + i
    o = np.argsort(k)
    pos = o[np.searchsorted(k[o], ref_key)]
    assert np.array_equal(k[pos], ref_key), f'Key mismatch in {p}'
    return s[pos]


# Check contiguous feeds in sample_submission
uf, starts, cnts = np.unique(ref_fid, return_index=True, return_counts=True)
# Map each row to feed index in order of ref_fid
_, inv_f, cnt_f = np.unique(ref_fid, return_inverse=True, return_counts=True)
nF = len(cnt_f)


def zfeed(s):
    s = np.asarray(s, dtype=np.float64)
    mu = np.bincount(inv_f, weights=s, minlength=nF) / cnt_f
    d = s - mu[inv_f]
    var = np.bincount(inv_f, weights=d * d, minlength=nF) / np.maximum(cnt_f - 1, 1)
    sd = np.sqrt(var)
    sd[cnt_f < 2] = 0.0
    return d / (sd[inv_f] + 1e-6)


# 2. Compute EXACT Sasha leak_sub (fp_uid, fn_uid) + leak_link_sub (link_c20) on val+test
print('Computing exact leak_sub + leak_link_sub flags from raw val+test...')


def load_split(sp):
    dfs = []
    for p in sorted((RAW / sp / 'impressions').glob('*.parquet')):
        t = pq.read_table(p, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'history__item_id'])
        dfs.append(t.to_pandas())
    d = pd.concat(dfs, ignore_index=True)
    d['split'] = sp
    return d


F = pd.concat([load_split('val'), load_split('test')], ignore_index=True)
# Build PUB30 mask (exact 8519 / 30% earliest test feeds)
F_test = F[F['split'] == 'test'].sort_values('timestamp', kind='mergesort')
pub_fids_8519 = set(F_test['feed_id'].iloc[:8519].astype(np.int64).tolist())
pub_mask = np.isin(ref_fid, list(pub_fids_8519))

# Build item -> list of feeds having it in history (for fast c(A, B) >= 20 ONLY for pairs where cand_A intersects hist_B!)
fid_arr = F['feed_id'].to_numpy().astype(np.int64)
uid_arr = F['user_id'].to_numpy().astype(np.int64)
ts_arr = F['timestamp'].to_numpy().astype(np.int64)
split_arr = F['split'].to_numpy()

hist_sets = {}
item_to_hfeeds = defaultdict(list)
fid_to_meta = {}
for idx in range(len(F)):
    fid = int(fid_arr[idx])
    fid_to_meta[fid] = (int(uid_arr[idx]), int(ts_arr[idx]), split_arr[idx])
    h = F['history__item_id'].iat[idx]
    if h is not None and len(h) > 0:
        hs = set(int(x) for x in h if x > 0)
        hist_sets[fid] = hs
        for x in hs:
            item_to_hfeeds[x].append(fid)
    else:
        hist_sets[fid] = set()

# (a) fp_uid and fn_uid (user_id > 0, ts_b > ts_a)
uid_to_feeds = defaultdict(list)
for idx in range(len(F)):
    u = int(uid_arr[idx])
    if u > 0:
        uid_to_feeds[u].append(idx)

fp_uid_set = set()
fn_uid_set = set()
for u, idxs in uid_to_feeds.items():
    if len(idxs) < 2:
        continue
    idxs_sorted = sorted(idxs, key=lambda k: int(ts_arr[k]))
    for a_i in range(len(idxs_sorted)):
        ia = idxs_sorted[a_i]
        if split_arr[ia] != 'test':
            continue
        fa = int(fid_arr[ia])
        ta = int(ts_arr[ia])
        ca = set(int(x) for x in F['item_id'].iat[ia])
        ha = hist_sets[fa]
        for b_i in range(a_i + 1, len(idxs_sorted)):
            ib = idxs_sorted[b_i]
            if int(ts_arr[ib]) <= ta:
                continue
            fb = int(fid_arr[ib])
            hb = hist_sets[fb]
            cb = set(int(x) for x in F['item_id'].iat[ib])
            for x in (ca & hb) - ha:
                fp_uid_set.add((fa, x))
            for x in ca & cb:
                fn_uid_set.add((fa, x))

# (b) link_c20: for test feed A, candidate x not in ha, exists later feed B with x in hb and |ha & hb| >= 20
link_c20_set = set(fp_uid_set)
pair_cache = {}
for idx in range(len(F)):
    if split_arr[idx] != 'test':
        continue
    fa = int(fid_arr[idx])
    ha = hist_sets[fa]
    if len(ha) < 20:
        continue
    ta = int(ts_arr[idx])
    ua = int(uid_arr[idx])
    for x in F['item_id'].iat[idx]:
        x = int(x)
        if x in ha or (fa, x) in link_c20_set:
            continue
        fbs = item_to_hfeeds.get(x)
        if not fbs:
            continue
        for fb in fbs:
            if fb == fa:
                continue
            ub, tb, _ = fid_to_meta[fb]
            if tb <= ta:
                continue
            key_ab = (fa, fb)
            c_ab = pair_cache.get(key_ab)
            if c_ab is None:
                hb = hist_sets[fb]
                if len(hb) < 20:
                    c_ab = 0
                else:
                    c_ab = len(ha & hb)
                pair_cache[key_ab] = c_ab
            if c_ab >= 20:
                link_c20_set.add((fa, x))
                break

fp_uid = np.fromiter((1 if (f, i) in fp_uid_set else 0 for f, i in zip(ref_fid, ref_iid)), dtype=np.int8, count=N)
fn_uid = np.fromiter((1 if (f, i) in fn_uid_set else 0 for f, i in zip(ref_fid, ref_iid)), dtype=np.int8, count=N)
link_all = np.fromiter((1 if (f, i) in link_c20_set else 0 for f, i in zip(ref_fid, ref_iid)), dtype=np.int8, count=N)
print(
    f'Flags ready in {time.time() - T0:.1f}s: fp_uid={fp_uid.sum()} ({len(np.unique(ref_fid[fp_uid == 1]))}f), '
    f'fn_only={((fn_uid == 1) & (fp_uid == 0)).sum()}, link_all={link_all.sum()} ({len(np.unique(ref_fid[link_all == 1]))}f, '
    f'anon_extra={(link_all - fp_uid).sum()})'
)


def apply_sasha_rules(score_pre):
    # Exact 2-step reproduction of leak_sub.py -> leak_link_sub.py --w 0
    s1 = np.asarray(score_pre, dtype=np.float64) + 1e4 * fp_uid - 1e4 * ((fn_uid == 1) & (fp_uid == 0))
    # Step 1 ordinal rank within each feed_id (ties broken by row order in preleak -> here stable sort)
    df1 = pd.DataFrame({'f': ref_fid, 's': s1})
    r1 = df1.groupby('f', sort=False)['s'].rank(method='first').to_numpy(dtype=np.float64)
    # Step 2 zfeed(r1) + 1e4 * link_all -> ordinal rank cast to float32
    s2 = zfeed(r1) + 1e4 * link_all
    df2 = pd.DataFrame({'f': ref_fid, 's': s2})
    r2 = df2.groupby('f', sort=False)['s'].rank(method='first').to_numpy(dtype=np.float32)
    return r2


# Verify BIT-EXACT reproduction on Sasha ALL11 and ALL9!
s_a11_pre = rd_aligned(HO / 'sasha_FULL_ALL11_w490_PRELEAK_test.parquet')
s_a11_fin = rd_aligned(HO / 'sasha_FULL_ALL11_w490_FINAL_test.parquet')
s_a9_pre = rd_aligned(HO / 'sasha_FULL_ALL9_w420_PRELEAK_test.parquet')
s_a9_fin = rd_aligned(HO / 'sasha_FULL_ALL9_w420_FINAL_0403468_test.parquet')

repro_a11 = apply_sasha_rules(s_a11_pre)
repro_a9 = apply_sasha_rules(s_a9_pre)
diff_a11 = int((repro_a11 != s_a11_fin.astype(np.float32)).sum())
diff_a9 = int((repro_a9 != s_a9_fin.astype(np.float32)).sum())
print(f'EXACT RULE REPRO CHECK: ALL11 diffs={diff_a11}/{N}, ALL9 diffs={diff_a9}/{N}')
assert diff_a11 == 0 and diff_a9 == 0, f'Rule repro mismatch: {diff_a11}, {diff_a9}'

# 3. Load Kirill components + PUB30 audit arrays
c51b = rd_aligned(C51 / 'c51b_test.parquet')
c51b_zs = rd_aligned(C51 / 'c51b_zs_test.parquet')
c51b_fut = rd_aligned(SUB / 'c51b_warmC_p9_v33_a45_fut116.parquet')
c46a = rd_aligned(C51 / 'parts/c46a_main_test.parquet')
c46a_zs = rd_aligned(C51 / 'parts/c46a_zs_test.parquet')
zp9 = rd_aligned(C51 / 'parts/zero_p9_v33_test.parquet')
s_neu11 = rd_aligned(HO / 'sasha_SOLO_NEURAL_ALL11_test.parquet')

# PUB30 diagnostic arrays: f5corr, f5all = f5corr + (anchor - anchor_noleak), cold mask (item not in train_items)
f5corr = rd_aligned(C51 / 'parts/f5corr_test.parquet')
anc = rd_aligned(C51 / 'parts/anchor_test.parquet')
anc_nl = rd_aligned(C51 / 'parts/anchor_noleak_test.parquet')
f5all = zfeed(f5corr) + zfeed(anc - anc_nl)  # leak intensity proxy
tr_it = (
    pq.read_table(Path(os.environ['M1A_VIEW']) / 'train_items.parquet')['item_id'].to_numpy().astype(np.int64)
)  # [repo] was $SHARED/sasha/avito_cup/FREEZE_1112/b5_inputs/out/train_items.parquet
cold_mask = ~np.isin(ref_iid, tr_it)
pub_cold = pub_mask & cold_mask
prv_cold = (~pub_mask) & cold_mask

# Build z-scored pre-leak components
zc51b = zfeed(c51b)
zc51b_zs = zfeed(c51b_zs)
zc46a = zfeed(c46a)
zc46a_zs = zfeed(c46a_zs)
zzp9 = zfeed(zp9)
zs_a11 = zfeed(s_a11_pre)
zs_a9 = zfeed(s_a9_pre)
zs_neu11 = zfeed(s_neu11)

# Pre-compute top-1 of c51b_fut on PUB30 for flip audit
df_base = pd.DataFrame({'f': ref_fid, 's': c51b_fut, 'f5': f5corr, 'fa': f5all})
base_top1_idx = df_base.groupby('f', sort=False)['s'].idxmax().to_numpy()
base_top1_pub = base_top1_idx[np.isin(ref_fid[base_top1_idx], list(pub_fids_8519))]

candidates = {
    'BASE_c51b_fut116': (c51b_fut, False),
    'BASE_sasha_ALL9': (s_a9_fin, False),
    'BASE_sasha_ALL11': (s_a11_fin, False),
    'm1a_3pil_c46_zp9_sA11': (0.28 * zc46a + 0.30 * zzp9 + 0.42 * zs_a11, True),
    'm1b_2stk_c51b_sA11_w45': (0.55 * zc51b + 0.45 * zs_a11, True),
    'm2a_zs_3pil_c46zs_zp9_sA11': (0.26 * zc46a_zs + 0.32 * zzp9 + 0.42 * zs_a11, True),
    'm2b_zs_2stk_c51bzs_sA11_w45': (0.55 * zc51b_zs + 0.45 * zs_a11, True),
    'm2c_zs_neu_c51bzs_sNEU11_w45': (0.55 * zc51b_zs + 0.45 * zs_neu11, True),
}

print('\n=== PUB30 & PRV70 DETERMINISTIC AUDIT ===')
print(
    f'{"Name":30s} | {"r_pub_c(f5c)":>12s} | {"r_pub_c(f5a)":>12s} | {"r_prv_c(f5a)":>12s} | {"top1_flip%":>10s} | {"df5c_flip":>9s} | {"df5a_flip":>9s} | {"r(c51b)":>7s} | {"r(sA11)":>7s}'
)
built = {}
for nm, (sc, need_rules) in candidates.items():
    sc_fin = apply_sasha_rules(sc) if need_rules else sc.astype(np.float32)
    z_sc = zfeed(sc if need_rules else sc_fin)
    rc_f5c = np.corrcoef(z_sc[pub_cold], f5corr[pub_cold])[0, 1]
    rc_f5a = np.corrcoef(z_sc[pub_cold], f5all[pub_cold])[0, 1]
    rv_f5a = np.corrcoef(z_sc[prv_cold], f5all[prv_cold])[0, 1]
    # Top-1 flip vs c51b_fut116 on PUB30
    df_c = pd.DataFrame({'f': ref_fid, 's': sc_fin})
    top1_idx = df_c.groupby('f', sort=False)['s'].idxmax().to_numpy()
    top1_pub = top1_idx[np.isin(ref_fid[top1_idx], list(pub_fids_8519))]
    fl = top1_pub != base_top1_pub
    fl_pct = 100.0 * fl.mean()
    df5c = float((f5corr[top1_pub[fl]] - f5corr[base_top1_pub[fl]]).mean()) if fl.any() else 0.0
    df5a = float((f5all[top1_pub[fl]] - f5all[base_top1_pub[fl]]).mean()) if fl.any() else 0.0
    rk = np.corrcoef(z_sc[pub_mask], zc51b[pub_mask])[0, 1]
    rs = np.corrcoef(z_sc[pub_mask], zs_a11[pub_mask])[0, 1]
    print(
        f'{nm:30s} | {rc_f5c:+12.4f} | {rc_f5a:+12.4f} | {rv_f5a:+12.4f} | {fl_pct:9.2f}% | {df5c:+9.4f} | {df5a:+9.4f} | {rk:7.4f} | {rs:7.4f}'
    )
    if need_rules:
        built[nm] = (sc, sc_fin)

# 4. Save the 2 primary + 2 clean backup submissions (Final A: m1a, m1b; Final B: m2a, m2b)
print('\n=== SAVING FINAL CANDIDATES TO HUB ===')
out_dir = Path(os.environ['M1A_OUT'])  # [repo] was $WORK/fresh12_1126/agy/subs
to_save = [
    'm1a_3pil_c46_zp9_sA11',
    'm1b_2stk_c51b_sA11_w45',
    'm2a_zs_3pil_c46zs_zp9_sA11',
    'm2b_zs_2stk_c51bzs_sA11_w45',
]
for nm in to_save:
    _, sc_fin = built[nm]
    out_p = out_dir / f'{nm}.parquet'
    tbl = pa.table(
        {
            'feed_id': pa.array(ref_fid.astype(np.int32), type=pa.int32()),
            'item_id': pa.array(ref_iid.astype(np.int32), type=pa.int32()),
            'score': pa.array(sc_fin.astype(np.float32), type=pa.float32()),
        }
    )
    pq.write_table(tbl, out_p, compression='zstd')
    # Full strict integrity check
    chk = pq.read_table(out_p)
    assert chk.num_rows == 2904806
    assert chk['score'].null_count == 0
    s_chk = chk['score'].to_numpy()
    assert np.isfinite(s_chk).all()
    assert np.array_equal(chk['feed_id'].to_numpy(), ref_fid.astype(np.int32))
    assert np.array_equal(chk['item_id'].to_numpy(), ref_iid.astype(np.int32))
    # Verify all link_all rows are strictly at top of feed
    df_chk = pd.DataFrame({'f': ref_fid, 's': s_chk, 'lk': link_all})
    df_chk['M'] = df_chk.groupby('f', sort=False)['s'].transform('size')
    df_chk['nlk'] = df_chk.groupby('f', sort=False)['lk'].transform('sum')
    top_ok = bool(
        (
            df_chk.loc[df_chk['lk'] == 1, 's']
            > df_chk.loc[df_chk['lk'] == 1, 'M'] - df_chk.loc[df_chk['lk'] == 1, 'nlk']
        ).all()
    )
    assert top_ok, f'link_all top check failed for {nm}'
    md5_h = hashlib.md5(out_p.read_bytes()).hexdigest()
    print(
        f'SAVED {out_p.name}: rows={chk.num_rows:,}, nulls=0, link_top=100%, md5={md5_h}, size={out_p.stat().st_size / 1e6:.1f}MB'
    )
