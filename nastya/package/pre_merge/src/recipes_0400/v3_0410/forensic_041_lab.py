from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get('WORK_ROOT', '.'))
sys.path.insert(0, str(ROOT))

from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import ndcg_pessimistic_per_feed, zfeed

R6 = ROOT / 'r6_prelim_work'
STORE = R6 / 'store'


def main():
    with np.load(STORE / 'val/feeds.npz') as f:
        print('val/feeds.npz keys:', list(f.keys()))
        for k in f.keys():
            print(f'  feeds[{k}]: shape={f[k].shape} dtype={f[k].dtype}')
        va_fid, va_uid, va_ts, va_coff, va_hoff, va_uemb = (
            f['feed_id'],
            f['user_id'],
            f['ts'],
            f['c_off'],
            f['h_off'],
            f['uemb'],
        )
    with np.load(STORE / 'val/cand.npz') as c:
        print('val/cand.npz keys:', list(c.keys()))
        for k in c.keys():
            print(f'  cand[{k}]: shape={c[k].shape} dtype={c[k].dtype}')
        va_item, va_cat, va_f, va_tgt = c['item'], c['cat'], c['f'], c['tgt']

    with np.load(STORE / 'test/feeds.npz') as f:
        te_fid, te_uid, te_ts, te_coff, te_hoff, te_uemb = (
            f['feed_id'],
            f['user_id'],
            f['ts'],
            f['c_off'],
            f['h_off'],
            f['uemb'],
        )
    with np.load(STORE / 'test/cand.npz') as c:
        te_item, te_cat, te_f = c['item'], c['cat'], c['f']

    va_M = np.diff(va_coff).astype(np.int64)
    va_H = np.diff(va_hoff).astype(np.int64)
    va_code = np.repeat(np.arange(len(va_fid), dtype=np.int64), va_M)
    va_sc = scored_feed_mask(va_fid, va_uid, va_ts)
    y = (va_tgt > 0.5).astype(np.int32)

    print('\n=== PROBE 1: f1..f5 Exact Quantization, Min/Max, Unique Values & Global AUC ===')
    for j in range(5):
        col = va_f[:, j].astype(np.float64)
        uniq = np.unique(col)
        diffs = np.diff(uniq)
        min_d = float(diffs[diffs > 1e-9].min()) if len(diffs) > 0 else 0.0
        auc = roc_auc_score(y, col)
        print(
            f'  f{j + 1}: n_uniq={len(uniq):7d}, min={col.min():.6f}, max={col.max():.6f}, min_step={min_d:.7f}, 1/min_step={1.0 / max(min_d, 1e-9):.2f}, AUC={auc:.5f}'
        )
        print(f'       first 8 uniq: {np.round(uniq[:8], 6)} | last 5 uniq: {np.round(uniq[-5:], 6)}')

    pos_in_feed = np.concatenate([np.arange(m, dtype=np.float64) for m in va_M])
    rel_pos = pos_in_feed / np.repeat(np.maximum(va_M - 1, 1), va_M)
    print(f'  pos_in_feed: AUC={roc_auc_score(y, -pos_in_feed):.5f}, rel_pos AUC={roc_auc_score(y, -rel_pos):.5f}')
    print(
        f'  item_id (raw): AUC={roc_auc_score(y, va_item):.5f}, zfeed(item_id) AUC={roc_auc_score(y, zfeed(va_code, va_item.astype(np.float64))):.5f}'
    )

    is_sorted = sum(
        1
        for i in range(len(va_fid))
        if np.all(va_item[va_coff[i] : va_coff[i + 1] - 1] <= va_item[va_coff[i] + 1 : va_coff[i + 1]])
    )
    print(f'  cand.npz item_id sorted ascending in {is_sorted}/{len(va_fid)} feeds')

    samp = pl.read_parquet(R6 / 'sample_submission.parquet')
    print(f'  sample_submission cols={samp.columns} rows={samp.height}')
    s_fid = samp['feed_id'].to_numpy()
    s_it = samp['item_id'].to_numpy()

    te_key_order = np.array_equal(s_it[:50], np.sort(s_it[:50]))
    print(f'  sample_submission first 50 items sorted? {te_key_order}')

    print('\n=== PROBE 2: Cross-Feed Changes Δf1..Δf5 on SAME ITEM (Other Users, t_next >= t0 + 10m) ===')
    ts_r = np.repeat(va_ts, va_M)
    uid_r = np.repeat(va_uid, va_M)
    fid_r = np.repeat(va_fid, va_M)
    order = np.lexsort((ts_r, va_item))
    it_s, ts_s, ui_s, fi_s, y_s, f_s = (
        va_item[order],
        ts_r[order],
        uid_r[order],
        fid_r[order],
        y[order],
        va_f[order].astype(np.float64),
    )

    chg = np.r_[True, it_s[1:] != it_s[:-1]]
    starts = np.flatnonzero(chg)
    ends = np.r_[starts[1:], len(it_s)]
    dfs = [[] for _ in range(5)]
    ys_cov = []
    f5_vals = []
    f4_vals = []
    dts = []
    for a, b in zip(starts, ends):
        if b - a <= 1:
            continue
        for i in range(a, b):
            t0, u0, fi0 = ts_s[i], ui_s[i], fi_s[i]
            for j in range(i + 1, b):
                if ts_s[j] - t0 >= 600 and fi_s[j] != fi0 and (u0 == 0 or ui_s[j] != u0):
                    for k in range(5):
                        dfs[k].append(f_s[j, k] - f_s[i, k])
                    ys_cov.append(y_s[i])
                    f5_vals.append(f_s[i, 4])
                    f4_vals.append(f_s[i, 3])
                    dts.append(ts_s[j] - t0)
                    break

    ys_cov = np.array(ys_cov)
    dts = np.array(dts)
    print(
        f'  Covered rows in val (other-user >=10m): {len(ys_cov):,} ({len(ys_cov) / len(y) * 100:.2f}%), base CTR={ys_cov.mean():.5f}'
    )
    for k in range(5):
        arr = np.array(dfs[k])
        nz = np.abs(arr) > 1e-6
        pos = arr > 1e-6
        neg = arr < -1e-6
        auc = roc_auc_score(ys_cov, arr)
        print(
            f'  Δf{k + 1}: nz={nz.mean() * 100:5.1f}%, CTR(Δ>0)={ys_cov[pos].mean() if pos.any() else 0:.5f} (n={pos.sum():6d}), '
            f'CTR(Δ==0)={ys_cov[~nz].mean() if (~nz).any() else 0:.5f} (n={(~nz).sum():6d}), '
            f'CTR(Δ<0)={ys_cov[neg].mean() if neg.any() else 0:.5f} (n={neg.sum():6d}), AUC={auc:.5f}'
        )

    df4 = np.array(dfs[3])
    df5 = np.array(dfs[4])
    f5_0 = np.array(f5_vals)
    f4_0 = np.array(f4_vals)

    print(
        f'  corr(Δf4, log1p(dt)) = {np.corrcoef(df4, np.log1p(dts))[0, 1]:.4f}, corr(Δf4, Δf5) = {np.corrcoef(df4, df5)[0, 1]:.4f}'
    )

    for cond_name, m in [
        ('Δf5>0 & Δf4 small', (df5 > 1e-6) & (df4 < np.median(df4))),
        ('Δf5>0 & Δf4 large', (df5 > 1e-6) & (df4 >= np.median(df4))),
        ('Δf5==0 & f5==0', (np.abs(df5) <= 1e-6) & (f5_0 <= 1e-6)),
        ('Δf5==0 & f5>0', (np.abs(df5) <= 1e-6) & (f5_0 > 1e-6)),
        ('Δf5<0', df5 < -1e-6),
        ('Δf2>0', np.array(dfs[1]) > 1e-6),
        ('Δf2==0', np.abs(np.array(dfs[1])) <= 1e-6),
        ('Δf2<0', np.array(dfs[1]) < -1e-6),
    ]:
        if m.sum() > 20:
            print(f'    {cond_name:24s}: n={m.sum():7d}, CTR={ys_cov[m].mean():.5f}')

    print('\n=== PROBE 3: SAME-USER Multi-Feed Forensics (val & test) ===')
    for sname, fid, uid, ts, coff, uemb, item, fmat in [
        ('val', va_fid, va_uid, va_ts, va_coff, va_uemb, va_item, va_f),
        ('test', te_fid, te_uid, te_ts, te_coff, te_uemb, te_item, te_f),
    ]:
        named = uid != 0
        uu, cnt = np.unique(uid[named], return_counts=True)
        multi_u = set(uu[cnt >= 2].tolist())
        n_multi_feeds = sum(1 for u in uid if int(u) in multi_u)
        print(
            f'  [{sname}] total feeds={len(fid)}, named={named.sum()}, users with >=2 feeds={len(multi_u)} ({n_multi_feeds} feeds = {n_multi_feeds / len(fid) * 100:.2f}%)'
        )

        u_ord = np.lexsort((ts, uid))
        same_u_pairs = 0
        uemb_changed = 0
        uemb_diffs = []
        same_item_repeat_cnt = 0
        same_item_clicks_first = []
        same_item_clicks_second = []
        df1_same_u, df3_same_u, y_same_u = [], [], []
        for idx in range(len(u_ord) - 1):
            i1, i2 = int(u_ord[idx]), int(u_ord[idx + 1])
            if uid[i1] == 0 or uid[i1] != uid[i2]:
                continue
            same_u_pairs += 1
            du = float(np.linalg.norm(uemb[i2].astype(np.float64) - uemb[i1].astype(np.float64)))
            if du > 1e-5:
                uemb_changed += 1
                uemb_diffs.append(du)

            a1, b1 = int(coff[i1]), int(coff[i1 + 1])
            a2, b2 = int(coff[i2]), int(coff[i2 + 1])
            map1 = {int(item[p]): p for p in range(a1, b1)}
            for p2 in range(a2, b2):
                it = int(item[p2])
                if it in map1:
                    p1 = map1[it]
                    same_item_repeat_cnt += 1
                    if sname == 'val':
                        same_item_clicks_first.append(int(y[p1]))
                        same_item_clicks_second.append(int(y[p2]))
                        df1_same_u.append(float(fmat[p2, 0] - fmat[p1, 0]))
                        df3_same_u.append(float(fmat[p2, 2] - fmat[p1, 2]))
                        y_same_u.append(int(y[p1]))
        print(
            f'  [{sname}] consecutive same-user pairs={same_u_pairs}, uemb CHANGED={uemb_changed} ({uemb_changed / max(same_u_pairs, 1) * 100:.1f}%), repeat candidate pairs={same_item_repeat_cnt}'
        )
        if sname == 'val' and len(same_item_clicks_first) > 0:
            c1 = np.array(same_item_clicks_first)
            c2 = np.array(same_item_clicks_second)
            d1 = np.array(df1_same_u)
            d3 = np.array(df3_same_u)
            print(
                f'    [val same-user repeat] n={len(c1)}, CTR_first={c1.mean():.5f}, CTR_second={c2.mean():.5f} (vs base {y.mean():.5f})'
            )
            print(
                f'    [val same-user repeat] P(click2 | click1=1)={c2[c1 == 1].mean() if (c1 == 1).any() else 0:.5f}, P(click2 | click1=0)={c2[c1 == 0].mean() if (c1 == 0).any() else 0:.5f}'
            )
            print(
                f'    [val same-user Δf1 on repeat] nz={(np.abs(d1) > 1e-6).mean() * 100:.1f}%, AUC(Δf1 -> click1)={roc_auc_score(c1, d1) if c1.sum() > 0 else 0:.5f}'
            )
            print(
                f'    [val same-user Δf3 on repeat] nz={(np.abs(d3) > 1e-6).mean() * 100:.1f}%, AUC(Δf3 -> click1)={roc_auc_score(c1, d3) if c1.sum() > 0 else 0:.5f}'
            )

    print('\n=== PROBE 4: uemb Structure & Anon-to-Named / Cross-Feed uemb Similarity ===')

    anon_va = va_uid == 0
    anon_te = te_uid == 0
    va_unorm = np.linalg.norm(va_uemb.astype(np.float64), axis=1)
    te_unorm = np.linalg.norm(te_uemb.astype(np.float64), axis=1)
    print(
        f'  [val] anon feeds={anon_va.sum()}, anon with ||uemb||>0: {(va_unorm[anon_va] > 1e-6).sum()} (mean norm={va_unorm[anon_va].mean():.4f} vs named={va_unorm[~anon_va].mean():.4f})'
    )
    print(
        f'  [test] anon feeds={anon_te.sum()}, anon with ||uemb||>0: {(te_unorm[anon_te] > 1e-6).sum()} (mean norm={te_unorm[anon_te].mean():.4f} vs named={te_unorm[~anon_te].mean():.4f})'
    )

    vn = va_uemb.astype(np.float32)
    vn = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)

    u_keys = [tuple(np.round(r[:8], 5)) for r in vn]
    from collections import Counter

    kc = Counter(u_keys)
    dup_uemb = sum(v for k, v in kc.items() if v >= 2 and k != (0.0,) * 8)
    print(f'  [val] feeds sharing identical uemb[:8] (non-zero): {dup_uemb}/{len(va_fid)}')

    print('\n=== PROBE 5: Error Anatomy of final4 & Oracle Ceiling Across Models ===')
    va_key = pl.DataFrame({'feed_id': np.repeat(va_fid, va_M), 'item_id': va_item}).with_row_index('_r')

    def _ld(p, col='score'):
        d = pl.read_parquet(p).select(
            pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col(col).cast(pl.Float64).alias('s')
        )
        return va_key.join(d, on=['feed_id', 'item_id'], how='left').sort('_r')['s'].to_numpy()

    b96 = zfeed(va_code, _ld(R6 / 'recipes_0400/anchor_base96/base96_val_k7.parquet'))
    f5t2 = _ld(ROOT / 'deliveries/f5t2/f5t2_val_k7.parquet')
    e10 = zfeed(va_code, _ld(R6 / 'alt10_parts/e10j80_val_k7.parquet'))
    e11 = zfeed(va_code, _ld(R6 / 'alt10_parts/e11j82_val_k7.parquet'))
    r1j = zfeed(va_code, _ld(R6 / 'run_r1_joint_s82/out/r1_joint_s82_val_k7.parquet'))
    jv2 = zfeed(va_code, _ld(R6 / 'run_joint_v2_s82/out/joint_v2_s82_val_k7.parquet'))
    jv3 = zfeed(va_code, _ld(R6 / 'run_joint_v2_s83/out/joint_v2_s83_val_k7.parquet'))
    ln6 = zfeed(va_code, _ld(ROOT / 'deliveries/ln_all6/ln_all6_val_k7.parquet'))
    hs2 = zfeed(va_code, _ld(R6 / 'run_hstu_rf_s82/out/hstu_rf_s82_val_k7.parquet'))

    seg = np.zeros(len(va_M), dtype=np.int32)
    seg[(va_M > 40) & (va_M <= 120)] = 1
    seg[va_M > 120] = 2
    seg[(va_uid == 0) | (va_H == 0)] = 3
    w_r1 = np.array([0.0, 0.12, 0.06, 0.22])[np.repeat(seg, va_M)]
    f4 = b96 + 0.3 * np.maximum(f5t2, 0.0) + 0.05 * e10 + 0.2 * (np.repeat(va_M, va_M) > 120) * e11 + w_r1 * r1j

    ranks_pos = []
    for i in np.flatnonzero(va_sc):
        a, b = int(va_coff[i]), int(va_coff[i + 1])
        ord_i = np.argsort(-f4[a:b])
        rk = np.empty(b - a, dtype=np.int32)
        rk[ord_i] = np.arange(1, b - a + 1)
        for p in np.flatnonzero(y[a:b] > 0):
            ranks_pos.append(int(rk[p]))
    ranks_pos = np.array(ranks_pos)
    print(
        f'  [final4 val_k7] Clicked items (n={len(ranks_pos)}): '
        f'rank=1: {(ranks_pos == 1).mean() * 100:.1f}%, '
        f'rank 2..5: {((ranks_pos >= 2) & (ranks_pos <= 5)).mean() * 100:.1f}%, '
        f'rank 6..10: {((ranks_pos >= 6) & (ranks_pos <= 10)).mean() * 100:.1f}%, '
        f'rank 11..40: {((ranks_pos >= 11) & (ranks_pos <= 40)).mean() * 100:.1f}%, '
        f'rank >40: {(ranks_pos > 40).mean() * 100:.1f}%'
    )

    nd_list = [
        ndcg_pessimistic_per_feed(va_code, va_tgt.astype(np.float64), m)[va_sc] for m in (f4, jv2, jv3, ln6, hs2)
    ]
    oracle = np.maximum.reduce(nd_list)
    print(
        f'  [Oracle ceiling] final4={nd_list[0].mean():.6f} -> Per-feed Oracle(f4,jv2,jv3,ln6,hs2)={oracle.mean():.6f} (HEADROOM = +{oracle.mean() - nd_list[0].mean():.6f}!!)'
    )

    fp_f, tp_f = [], []
    fp_cat_same, tot_pairs = 0, 0
    for i in np.flatnonzero(va_sc):
        a, b = int(va_coff[i]), int(va_coff[i + 1])
        ord_i = np.argsort(-f4[a:b])
        top1 = a + ord_i[0]
        if y[top1] == 0:
            for r in range(1, min(10, b - a)):
                cand_p = a + ord_i[r]
                if y[cand_p] == 1:
                    fp_f.append(va_f[top1])
                    tp_f.append(va_f[cand_p])
                    if va_cat[top1] == va_cat[cand_p]:
                        fp_cat_same += 1
                    tot_pairs += 1
                    break
    fp_f = np.array(fp_f)
    tp_f = np.array(tp_f)
    print(
        f'  [Error pairs: rank1=FP vs rank2..10=TP] n={tot_pairs}, same_category={fp_cat_same / max(tot_pairs, 1) * 100:.1f}%'
    )
    for j in range(5):
        print(
            f'    f{j + 1}: mean(TP - FP) = {(tp_f[:, j] - fp_f[:, j]).mean():+.5f} (TP={tp_f[:, j].mean():.4f} vs FP={fp_f[:, j].mean():.4f})'
        )


if __name__ == '__main__':
    main()
