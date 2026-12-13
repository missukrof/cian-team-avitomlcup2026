import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

H = Path(os.environ.get('MAIN_BRANCH_ROOT', '.'))
S11 = H / 'solution/probes/s11'
for p in (S11, S11.parent / 'slate78', H / 'avito-ranker-v2'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
spec = importlib.util.spec_from_file_location('zf13', S11 / 'zf13_probe.py')
z13 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(z13)
z4, z2 = z13.z4, z13.z2
pd = z2.pd
from base import KEY
import bases

OUT = Path(sys.argv[1]).expanduser().resolve()
ALT = Path(os.environ.get('ALT_INTERFACE', 'interface'))


def dump(A, rank89, path: Path, ref: Path):
    members, dose, alpha = z4.BASE[:3]
    assert z4.LAYER is None and not alpha, 'base 96 has no layer / alpha'
    parts = []
    for (r, z, fm, zform), n in zip(A.reg, z2.NAMES):
        s = A.score4(r, z, fm, zform, *z4.BASE)
        mean = (s - (1 - dose) * zform) / dose
        zm6 = r.norm(sum(z[m] for m in z2.Z6) / len(z2.Z6), 'z')
        zm5 = sum(z[m] for m in members) / len(members)
        chk = r.norm((1 + z2.FM_W[0]) * zm5 + fm, 'z')
        assert np.abs(chk - mean).max() < 1e-6, f'core rebuild differs: {np.abs(chk - mean).max()}'
        parts.append(
            r.rows.select(KEY).with_columns(
                pl.Series('rank89', rank89[n].astype(np.int32)),
                pl.Series('zform', zform),
                pl.Series('mean', mean),
                pl.Series('zm6', zm6),
                pl.Series('zm5', zm5),
                pl.Series('fm', fm),
                pl.Series('s', np.asarray(s, np.float32)),
            )
        )
    d = pl.concat(parts).select(
        pl.col('feed_id').cast(pl.Int64),
        pl.col('item_id').cast(pl.Int64),
        'rank89',
        'zform',
        'mean',
        'zm6',
        'zm5',
        'fm',
        's',
    )
    assert d.select(KEY).n_unique() == d.height
    b = pl.read_parquet(ref).rename({'score': 'ref'})
    j = d.join(b, on=['feed_id', 'item_id'], how='inner')
    same = int((j['s'] == j['ref']).sum())
    print(
        f'{path.name}: {d.height} rows; s equal to {ref.name} on {same} of {b.height} rows; dose {dose}, members {list(members)}',
        flush=True,
    )
    assert j.height == b.height == d.height and same == d.height, 'export differs from the delivered base96'
    d.write_parquet(path)


bases.use(z4, '96')
print('BASE', z4.BASE, flush=True)
J = pd.Judge()
z2.set_fm(J)
(OUT / 'fm_w.json').write_text(
    __import__('json').dumps({'FM_W': [float(x) for x in z2.FM_W], 'clip': 7, 'dose': float(z4.BASE[1])})
)
for rg in z2.REGIMES:
    suf = z2.zf.SUF[rg]
    rk = z2.form_rank(J.frames[rg], 'val')
    dump(
        z4.Arena4(z2.extend(J.frames[rg], suf, 'fm_val_test.parquet'), rk),
        rk,
        OUT / f'b96parts_{suf}.parquet',
        ALT / f'base96_{suf}.parquet',
    )
d = z2.extend(pd.test_frame(), 'test', 'fm_test.parquet')
rank89 = {n: (lambda r: r.ranks(r.rows['f89'].to_numpy()))(z2.Region(d, n)) for n in z2.NAMES}
dump(z4.Arena4(d, rank89), rank89, OUT / 'b96parts_test.parquet', ALT / 'base96_test.parquet')
print('R75 EXPORT DONE', flush=True)
