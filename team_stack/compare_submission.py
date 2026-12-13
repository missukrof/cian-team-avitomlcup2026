#!/usr/bin/env python3
"""Compare a rebuilt submission with the submitted one: md5 of the files, schema, row order of (feed_id, item_id), exact score equality.
A different md5 with identical content can only come from the parquet writer (library version); the ranking is then the same.
Usage: python -I compare_submission.py REBUILT.parquet SUBMITTED.parquet"""

import hashlib
import json
import sys

import numpy as np
import polars as pl

a_p, b_p = sys.argv[1], sys.argv[2]
a, b = pl.read_parquet(a_p), pl.read_parquet(b_p)
same_keys = a.select('feed_id', 'item_id').equals(b.select('feed_id', 'item_id'))
res = {
    'rebuilt': a_p,
    'submitted': b_p,
    'md5_rebuilt': hashlib.md5(open(a_p, 'rb').read()).hexdigest(),
    'md5_submitted': hashlib.md5(open(b_p, 'rb').read()).hexdigest(),
    'schema_equal': a.schema == b.schema,
    'rows': [a.height, b.height],
    'same_row_order_of_keys': bool(same_keys),
}
if same_keys:
    sa, sb = a['score'].to_numpy(), b['score'].to_numpy()
    res['scores_identical_rows'] = int((sa == sb).sum())
    res['max_abs_diff'] = float(np.abs(sa.astype(np.float64) - sb.astype(np.float64)).max())
res['md5_equal'] = res['md5_rebuilt'] == res['md5_submitted']
res['content_equal'] = bool(same_keys and res['schema_equal'] and res['scores_identical_rows'] == b.height)
print(json.dumps(res, indent=1))
sys.exit(0 if res['content_equal'] else 1)
