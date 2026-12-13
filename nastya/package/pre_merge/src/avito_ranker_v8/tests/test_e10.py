from __future__ import annotations

import polars as pl

from avito_ranker_v2 import common as C
from avito_ranker_v8 import train
from avito_ranker_v8.crosspop import build as build_crosspop

from test_sf import COMMON

E8_TINY = [
    '--group_tokens',
    '24',
    '--sibling',
    '--hier_slate',
    '--hyper_blocks',
    '4',
    '--cat_head',
    '--category_loss',
    '0.5',
    '--ndcg_loss',
    '0.3',
    '--refine_k',
    '8',
    '--refine_layers',
    '1',
    '--ens_heads',
    '2',
    '--ens_keep',
    '0.75',
    '--ens_member_loss',
    '1.0',
    '--hyper',
    '4',
    '--feature_mixer',
    '2',
]
COMPLEMENT = ['--complement', '1.0', '--content_deep', '0.5']


def test_e10_trains_with_the_complement_and_exports(env, capsys, monkeypatch):
    build_crosspop(chunk=1)
    seen = []
    real = train.accum_step

    def spy(*args, **kw):
        out = real(*args, **kw)
        seen.append((float(out[0]), out[1]))
        return out

    monkeypatch.setattr(train, 'accum_step', spy)
    args = COMMON + E8_TINY + COMPLEMENT + ['--tag', 'e10t', '--accum', '2', '--score_test']
    res = train.main(args)
    out = capsys.readouterr().out
    assert 'E9 complement (I554): complement 1.0, content deep 0.5' in out
    assert not res['skipped_updates'] and len(seen) == 8
    for total, t in seen:
        assert {'complement', 'click_e', 'click_j', 'within_category'} <= set(t), t
        assert all(v == v and abs(v) < 1e6 for v in t.values()), t
    for pre in ('e5', 'e5c', 'e5j'):
        for split in ('val', 'test'):
            df = pl.read_parquet(C.art(f'{pre}_e10t_{split}.parquet'))
            assert df.height > 0 and df['score'].is_finite().all()


def test_e10_differs_from_e8_only_by_the_complement(env):
    import torch

    build_crosspop(chunk=1)
    train.main(COMMON + E8_TINY + ['--tag', 'e8t', '--stop_at', '4'])
    train.main(COMMON + E8_TINY + COMPLEMENT + ['--tag', 'e10s', '--stop_at', '4'])
    a, b = (torch.load(C.art(f'ckpt_{t}.pt'), map_location='cpu', weights_only=False)['model'] for t in ('e8t', 'e10s'))
    assert set(a) == set(b)
    differ = [k for k in a if not torch.equal(a[k], b[k])]
    assert differ, 'the complement term changed nothing'
