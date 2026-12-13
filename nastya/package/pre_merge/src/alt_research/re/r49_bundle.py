import sys, numpy as np

sys.path.insert(0, 're')
import stackjudge as sj
from stackjudge import *
import wrake_alt

KISH = wrake_alt.install(sj)
H_ = H


def raw(fmt):
    return {rg: col(fmt.format(SUF[rg]) if '{}' in fmt else fmt).astype(np.float32) for rg in RG}


cols = {}
for nm, fmt in {
    'b96': 'interface/base96_{}.parquet',
    'ma75': 'deliveries/ma75/ma75_{}.parquet',
    'e10j': H_ + 'e10_results/x/e5j_e10_s80_{}.parquet',
    'e11j': H_ + 'e11_results/x/e5j_e11_s82_{}.parquet',
}.items():
    for rg, x in raw(fmt).items():
        cols[f'{nm}_{rg}'] = x
cols['f5'] = col('deliveries/f5t2/f5t2_val.parquet').astype(np.float32)
cols['skip'] = col('deliveries/skipmem/skipmem_val.parquet').astype(np.float32)
cols['ln4'] = col('deliveries/ln_t123s1/ln_t123s1_val.parquet').astype(np.float32)
meta = dict(
    code=code.astype(np.int32),
    t=t.astype(np.int8),
    keep=keep,
    dayA=dayA,
    M=Mf.astype(np.int32),
    fid=fid.astype(np.int64),
    W_fresh=sj.W['fresh'],
    W_pub=sj.W['pub'],
    W_priv=sj.W['priv'],
    h0=halves[0],
    h1=halves[1],
    h2=halves[2],
    ek_feed=K['feed_id'].to_numpy(),
    ek_item=K['item_id'].to_numpy(),
)
np.savez_compressed(sys.argv[1] if len(sys.argv) > 1 else 'judge_bundle.npz', **meta, **cols)
print('ok', len(code), list(cols))
