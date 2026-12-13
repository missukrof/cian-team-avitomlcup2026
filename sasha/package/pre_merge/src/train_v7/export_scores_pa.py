# export_scores (pyarrow): val OOF + test raw scores -> parquet feed_id,item_id,score + MD5 to SCORES_ROOT
import numpy as np, sys, os, hashlib
import pyarrow as pa, pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

name, pv, pt = sys.argv[1:4]
OUT = os.path.join(
    os.environ.get('SCORES_ROOT', './runs_pre_merge/v7n3_scores'), os.environ.get('SCORES_DIR', 'scores'), name
)
os.makedirs(OUT, exist_ok=True)
lines = []
for part, p in [('val', pv), ('test', pt)]:
    d = load(part, ['c_off', 'feed_id', 'c_item'], mmap=False)
    fi = feed_index(d['c_off'])
    s = np.load(p).astype(np.float32)
    assert len(s) == len(fi) and np.isfinite(s).all()
    tb = pa.table(
        {
            'feed_id': pa.array(d['feed_id'][fi].astype(np.int32)),
            'item_id': pa.array(d['c_item'].astype(np.int32)),
            'score': pa.array(s),
        }
    )
    f = f'{OUT}/{part}_{name}.parquet'
    pq.write_table(tb, f, compression='zstd')
    lines.append(f'{hashlib.md5(open(f, "rb").read()).hexdigest()}  {part}_{name}.parquet  rows={tb.num_rows}')
open(f'{OUT}/MD5.txt', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
