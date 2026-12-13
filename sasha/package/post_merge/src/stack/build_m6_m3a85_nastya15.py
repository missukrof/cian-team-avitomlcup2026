"""Build m6_m3a85_nastya15_cont_exactleak.parquet:
Continuous 3-author blend: 85% exact M3A_pre + 7.5% final10_dec6_champion_verified + 7.5% final6_v2_record_verified,
with 100% exact preservation of all 117 post-leak / fut116 feeds from m3a_3pil_sA11_j2w06.parquet (0.404431 LB).
"""

import hashlib
import numpy as np
import polars as pl

DATA_TEST = './data/cup3/test'
K_PARTS = './model_submissions/post_merge/team_external_blocks'
S_HAND = './model_submissions/pre_merge/family_blends'
AK = './model_submissions/post_merge/team_podium_submissions'
M3A_SUB = f'{AK}/m3a_3pil_sA11_j2w06.parquet'
OUT = './_repro_verified_out/m6_m3a85_nastya15_cont_exactleak.parquet'

c_len = np.load(f'{DATA_TEST}/c_len.npy')
fid = np.load(f'{DATA_TEST}/feed_id.npy')
ts = np.load(f'{DATA_TEST}/ts.npy')
c_item = np.load(f'{DATA_TEST}/c_item.npy').astype(np.int64)
F = len(c_len)
off = np.zeros(F + 1, np.int64)
np.cumsum(c_len, out=off[1:])
fidx = np.repeat(np.arange(F, dtype=np.int32), c_len)
row_fid = np.repeat(fid.astype(np.int64), c_len)
base = pl.DataFrame({'feed_id': row_fid, 'item_id': c_item})


def ld(p):
    df = pl.read_parquet(p).with_columns(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64))
    sc = (
        base.join(df.select(['feed_id', 'item_id', 'score']), on=['feed_id', 'item_id'], how='left')['score']
        .to_numpy()
        .astype(np.float32)
    )
    assert not np.isnan(sc).any(), p
    return sc


def zf(x):
    x = x.astype(np.float64, copy=False)
    mu = np.bincount(fidx, weights=x, minlength=F) / c_len
    dx = x - mu[fidx]
    sd = np.sqrt(np.bincount(fidx, weights=dx * dx, minlength=F) / c_len)
    return (dx / np.where(sd < 1e-8, 1.0, sd)[fidx]).astype(np.float32)


m3a = ld(M3A_SUB)
M3A_pre = zf(
    0.94
    * zf(
        0.28 * zf(ld(f'{K_PARTS}/c46a_main_test.parquet'))
        + 0.30 * zf(ld(f'{K_PARTS}/zero_p9_v33_test.parquet'))
        + 0.42 * zf(ld(f'{S_HAND}/sasha_FULL_ALL11_w490_PRELEAK_test.parquet'))
    )
    + 0.06 * zf(ld(f'{S_HAND}/sasha_JOINT2_s1801_test.parquet'))
)
f10 = zf(ld(f'{AK}/final10_dec6_champion_verified.parquet'))
f6 = zf(ld(f'{AK}/final6_v2_record_verified.parquet'))
fut116_feeds = set(np.unique(fidx[ld(f'{K_PARTS}/rule_future_feed_test.parquet') > 0.5]).tolist())

blend = (0.85 * M3A_pre + 0.075 * f10 + 0.075 * f6).astype(np.float32)
out_sc = np.zeros(len(m3a), dtype=np.float32)
for f in range(F):
    s0, s1 = off[f], off[f + 1]
    M = s1 - s0
    a_m3a = m3a[s0:s1]
    rk_pre = np.empty(M, dtype=np.float32)
    rk_pre[np.argsort(M3A_pre[s0:s1], kind='mergesort')] = np.arange(1, M + 1, dtype=np.float32)
    if (f in fut116_feeds) or (float(np.max(np.abs(a_m3a - rk_pre))) >= 2.0):
        out_sc[s0:s1] = a_m3a
    else:
        rk_b = np.empty(M, dtype=np.float32)
        rk_b[np.argsort(blend[s0:s1], kind='mergesort')] = np.arange(1, M + 1, dtype=np.float32)
        out_sc[s0:s1] = rk_b

df_keys = pl.read_parquet(M3A_SUB).select(['feed_id', 'item_id'])
df_new = pl.DataFrame({'feed_id': row_fid.astype(np.int32), 'item_id': c_item.astype(np.int32), 'score': out_sc})
df_out = df_keys.join(df_new, on=['feed_id', 'item_id'], how='left').with_columns(
    pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').cast(pl.Float32)
)
df_out.write_parquet(OUT, compression='zstd')
print('MD5:', hashlib.md5(open(OUT, 'rb').read()).hexdigest())
