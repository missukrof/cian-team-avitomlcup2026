import runpy, sys
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[2]
runpy.run_path(str(root / 'ln' / 'colab' / 'make_dryrun_data.py'), run_name='__main__')
rng = np.random.default_rng(5)
for d in sorted((Path(sys.argv[1]) / 'store').iterdir()):
    n = len(np.load(d / 'hist.npz')['typ'])
    np.save(d / 'hitem.npy', np.where(rng.random(n) < 0.03, 0, rng.integers(1, 300, n)).astype(np.int32))
print('hitem.npy written for every store')
