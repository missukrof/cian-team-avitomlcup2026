# Export raw scores (val out-of-fold + test) as parquet feed_id,item_id,score (+ md5) to SCORES_ROOT.
# Usage: python export_scores.py <name> <val.npy> <test.npy>
import numpy as np, sys, os, hashlib
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

name, pv, pt = sys.argv[1:4]
OUT = os.path.join(os.environ.get('SCORES_ROOT', './runs_pre_merge/v7n3_scores'), name)
os.makedirs(OUT, exist_ok=True)
lines = []
for part, p in [('val', pv), ('test', pt)]:
    d = load(part, ['c_off', 'feed_id', 'c_item'], mmap=False)
    fi = feed_index(d['c_off'])
    s = np.load(p).astype(np.float32)
    assert len(s) == len(fi) and np.isfinite(s).all()
    df = pl.DataFrame(
        {'feed_id': d['feed_id'][fi].astype(np.int32), 'item_id': d['c_item'].astype(np.int32), 'score': s}
    )
    f = f'{OUT}/{part}_{name}.parquet'
    df.write_parquet(f, compression='zstd')
    md5 = hashlib.md5(open(f, 'rb').read()).hexdigest()
    lines.append(f'{md5}  {part}_{name}.parquet  rows={df.height}')
open(f'{OUT}/MD5.txt', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
