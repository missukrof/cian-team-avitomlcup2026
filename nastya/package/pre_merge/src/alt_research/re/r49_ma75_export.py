import os
import importlib.util, sys
from pathlib import Path
import numpy as np, polars as pl

S11 = Path(os.environ.get('PROBES_ROOT', 'probes')) / 's11'
sys.path.insert(0, str(S11))
spec = importlib.util.spec_from_file_location('zf17', S11 / 'zf17_probe.py')
z17 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(z17)
z13, z4, z2 = z17.z13, z17.z4, z17.z2
pd = z2.pd
from base import KEY

OUT = Path(os.environ.get('OUT_DIR', 'deliveries/ma75'))
SPEC = z13.classes()['MA']['MA@75']
print('spec', SPEC, 'base', z4.BASE, flush=True)


def dump(A, spec, path):
    parts = []
    for r, z, fm, zform in A.reg:
        s = A.score4(r, z, fm, zform, *spec)
        parts.append(r.rows.select(KEY).with_columns(pl.Series('score', np.asarray(s, dtype=np.float32))))
    d = pl.concat(parts).select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), 'score')
    assert d.select(KEY).n_unique() == d.height and d['score'].null_count() == 0
    d.write_parquet(path)
    print(path.name, d.height, flush=True)


J = pd.Judge()
z2.set_fm(J)
for rg in z2.REGIMES:
    suf = z2.zf.SUF[rg]
    A = z4.Arena4(z2.extend(J.frames[rg], suf, 'fm_val_test.parquet'), z2.form_rank(J.frames[rg], 'val'))
    dump(A, SPEC, OUT / f'ma75_{suf}.parquet')
    if rg == 'fresh':
        dump(A, z4.BASE, OUT / f'chk96_{suf}.parquet')
d = z2.extend(pd.test_frame(), 'test', 'fm_test.parquet')
rank89 = {n: (lambda r: r.ranks(r.rows['f89'].to_numpy()))(z2.Region(d, n)) for n in z2.NAMES}
A = z4.Arena4(d, rank89)
dump(A, SPEC, OUT / 'ma75_test.parquet')
dump(A, z4.BASE, OUT / 'chk96_test.parquet')
