import sys
from pathlib import Path

import numpy as np

from avito_ranker.data import impression_files
from avito_ranker.future_model import FEATURES, build_worlds, load_worlds, read_split_feeds, test_horizons

rate, kind, keep = int(sys.argv[1]), sys.argv[2], sys.argv[3]
cache = Path(sys.argv[4])
train = impression_files(Path('work/hack/files/competition/train'))
hz = None
if kind == 'new':
    feeds = read_split_feeds(impression_files(Path('work/hack/files/competition/test'))).select('feed_id', 'timestamp')
    hz = test_horizons(feeds['timestamp'].to_numpy(), int(feeds['timestamp'].max()))['test']
full = () if keep == 'sub' else (0,)
worlds = (0,) if keep == 'sub' else ()
print(f'start rate={rate} kind={kind} keep={keep}', flush=True)
build_worlds(train, cache, rate, worlds, full, 0.08, 0, log=print, hz=hz)
x, y, feed = load_worlds(cache, [0])
covered = float(np.isfinite(x[:, FEATURES.index('next_lgap')]).mean())
print(
    f'PROBE rate={rate} kind={kind} keep={keep} rows={len(y):,} feeds={len(np.unique(feed)):,} next_obs={covered:.4f}',
    flush=True,
)
