import os
import importlib.util, sys
from pathlib import Path

HERE = Path(os.environ.get('PROBES_ROOT', 'probes')) / 's11'
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location('zf17', HERE / 'zf17_probe.py')
z17 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(z17)
spec = importlib.util.spec_from_file_location('exb', HERE / 'export_base_scores.py')
exb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exb)
z4, z2, z13 = z17.z4, z17.z2, z17.z13
out = Path(sys.argv[1]).expanduser().resolve()
dose = float(sys.argv[2]) if len(sys.argv) > 2 else 0.75
SPEC = (z17.NEW5 + z17.FT, dose, 0.0)
print('BASE', z4.BASE, '\nSPEC', SPEC, flush=True)
z4.BASE = SPEC
tag = f'ma{int(dose * 100)}'
J = z2.pd.Judge()
z2.set_fm(J)
for rg in z2.REGIMES:
    suf = z2.zf.SUF[rg]
    exb.dump(
        z4.Arena4(z2.extend(J.frames[rg], suf, 'fm_val_test.parquet'), z2.form_rank(J.frames[rg], 'val')),
        out / f'{tag}_{suf}.parquet',
    )
d = z2.extend(z2.pd.test_frame(), 'test', 'fm_test.parquet')
rank89 = {n: (lambda r: r.ranks(r.rows['f89'].to_numpy()))(z2.Region(d, n)) for n in z2.NAMES}
exb.dump(z4.Arena4(d, rank89), out / f'{tag}_test.parquet')
