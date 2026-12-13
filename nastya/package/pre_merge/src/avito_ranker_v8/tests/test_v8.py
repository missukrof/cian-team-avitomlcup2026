from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v2.model import N_XC, Store, sim_features, store_kwargs, to_device, unit
from avito_ranker_v8 import train as T
from avito_ranker_v8.losses import pairwise_order_loss
from avito_ranker_v8.model import N_SIM_S, SFR, Nearest, masked_z

KW = store_kwargs({'stats': False})


def _model(st, **over):
    cfg = {
        'n_x': int(st.n_x),
        'd': 32,
        'heads': 4,
        'layers': 2,
        'dropout': 0.0,
        'lmax': 128,
        'metrics': 2,
        'nearest': 4,
        'cos_bias': True,
        'metric_bias': True,
        'aux': True,
        **over,
    }
    torch.manual_seed(0)
    return SFR.from_cfg(cfg).eval()


def test_no_statistics_inputs(env):
    st = Store(C.STORE / 'val', 128, **KW)
    assert KW['stats'] is None and st.n_x == N_XC == 30


@pytest.mark.parametrize(
    'over', [{}, {'metrics': 0, 'nearest': 0, 'metric_bias': False}, {'cos_bias': False, 'metric_bias': False}]
)
def test_scores_do_not_depend_on_the_batch(env, over):
    """a feed scored alone and inside a batch (other lengths, other padding) gets the same scores"""
    st = Store(C.STORE / 'val', 128, **KW)
    m = _model(st, **over)
    idx = np.arange(min(12, st.n))
    with torch.no_grad():
        full = m(to_device(st.batch_np(idx), 'cpu'))
        for r, f in enumerate(idx):
            one = m(to_device(st.batch_np(np.array([f])), 'cpu'))
            M = int(st.M[f])
            assert torch.allclose(full[r, :M], one[0, :M], atol=1e-5), (over, f)
            assert (full[r, M:] <= -1e3).all()


def test_metric_at_identity_reproduces_the_raw_cosine_aggregates(env):
    st = Store(C.STORE / 'val', 128, **KW)
    m = _model(st, metrics=1, nearest=0, metric_bias=False)
    b = to_device(st.batch_np(np.arange(min(8, st.n))), 'cpu')
    with torch.no_grad():
        fx, ce, he, S, hv = m.features(b)
    n_x = int(st.n_x)
    raw = fx[..., n_x + 5 + 2 : n_x + 5 + 2 + N_SIM_S]
    met = fx[..., -N_SIM_S:]
    cv = b['c_valid']
    assert torch.allclose(raw[cv], met[cv], atol=1e-5)


def test_stable_recency_ignores_float_noise_between_repeats():
    from avito_ranker_v8.model import stable_recency

    hv = torch.ones(1, 1, 5, dtype=torch.bool)
    for noise in (+1e-7, -1e-7):
        S = torch.tensor([[[0.1, 0.5, 0.2, 0.5 + noise, 0.3]]])
        assert torch.allclose(stable_recency(S, hv), torch.log1p(torch.tensor([[1.0]])) / np.log(257.0))
    S = torch.tensor([[[0.1, 0.5, 0.2, 0.6, 0.3]]])
    assert torch.allclose(stable_recency(S, hv), torch.log1p(torch.tensor([[3.0]])) / np.log(257.0))
    none = torch.zeros(1, 1, 5, dtype=torch.bool)
    assert float(stable_recency(S, none)) == 0.0


def test_masked_z():
    v = torch.tensor([[[1.0], [2.0], [3.0], [99.0]]])
    valid = torch.tensor([[True, True, True, False]])
    z = masked_z(v, valid)[0, :, 0]
    assert torch.allclose(z[:3], torch.tensor([-1.2247, 0.0, 1.2247]), atol=1e-4) and z[3] == 0
    assert (masked_z(torch.ones(1, 3, 1), torch.ones(1, 3, dtype=torch.bool)) == 0).all()


def test_pairwise_order_loss_against_a_loop():
    g = torch.Generator().manual_seed(1)
    a = torch.randn(3, 6, generator=g)
    pos = torch.randint(0, 20, (3, 6), generator=g)
    cv = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]], dtype=torch.bool)
    a = a.masked_fill(~cv, -1e4)
    for depth in (300, 5):
        per = []
        for bi in range(3):
            ls = [
                np.log1p(np.exp(float(a[bi, j] - a[bi, i])))
                for i in range(6)
                for j in range(6)
                if cv[bi, i] and cv[bi, j] and pos[bi, i] < pos[bi, j] and pos[bi, i] < depth
            ]
            if ls:
                per.append(np.mean(ls))
        want = float(np.mean(per)) if per else 0.0
        assert abs(float(pairwise_order_loss(a, pos, cv, depth)) - want) < 1e-5, depth
    assert float(pairwise_order_loss(a, pos, torch.zeros_like(cv))) == 0.0


def test_nearest_starts_as_a_no_op_and_handles_empty_histories():
    torch.manual_seed(0)
    nr = Nearest(16, 3)
    xc, ht = torch.randn(2, 4, 16), torch.randn(2, 5, 16)
    S = torch.rand(2, 4, 5) * 2 - 1
    hv = torch.tensor([[1, 1, 0, 1, 1], [0, 0, 0, 0, 0]], dtype=torch.bool)
    assert torch.equal(nr(xc, ht, S, hv), torch.zeros(2, 4, 16))
    torch.nn.init.normal_(nr.o.weight)
    y = nr(xc, ht, S, hv)
    assert torch.isfinite(y).all() and torch.allclose(y[1], nr.o.bias.expand(4, 16))


def test_training_smoke_resume_and_member_files(env):
    common = [
        '--train',
        'train_0_1',
        '--train',
        'train_1_2',
        '--tag',
        't8',
        '--d',
        '32',
        '--heads',
        '4',
        '--layers',
        '2',
        '--metrics',
        '2',
        '--nearest',
        '4',
        '--metric_bias',
        '--aux_form',
        'pair',
        '--aux',
        '15',
        '--budget',
        '4000',
        '--max_b',
        '16',
        '--cycles',
        '2',
        '--max_steps',
        '12',
        '--warmup',
        '2',
        '--ckpt_every',
        '4',
        '--eval_every',
        '100',
        '--workers',
        '1',
        '--device',
        'cpu',
        '--score_test',
    ]
    r1 = T.main(common + ['--stop_at', '4'])
    assert r1 == {'stopped_at': 4} and C.art('ckpt_t8.pt').exists()
    r2 = T.main(common + ['--resume'])
    assert 'mean' in r2 and len(r2['cycles']) == 2 and not r2['skipped_updates']
    res = json.loads(C.art('result_t8.json').read_text())
    assert res['aux_form'] == 'pair' and res['metrics'] == 2
    for c in ('c1', 'c2'):
        v = pl.read_parquet(C.art(f'v8_t8_{c}_val.parquet'))
        for k in (2, 5):
            assert pl.read_parquet(C.art(f'v8_t8_{c}_val_s{k}.parquet')).equals(v)
        t = pl.read_parquet(C.art(f'v8_t8_{c}_test.parquet'))
        assert v['score'].is_finite().all() and t['score'].is_finite().all() and t.height > 0
    m, cfg = T.load_model('t8', 'cpu')
    assert cfg['stats'] is False and cfg['nearest'] == 4


def test_optimizer_does_not_decay_the_metrics(env):
    st = Store(C.STORE / 'val', 128, **KW)
    m = _model(st)
    opt = T.make_opt(m, 1e-3, 0.1)
    decayed = {id(p) for p in opt.param_groups[0]['params']}
    assert id(m.metric) not in decayed and id(m.blocks[0].qkv.weight) in decayed and id(m.cat.weight) not in decayed


def test_distillation_from_a_teacher(env):
    for t in ('train_0_1', 'train_1_2'):
        st = Store(C.STORE / t, 128, **KW)
        rng = np.random.default_rng(0)
        np.save(C.STORE / t / 'teacher_tk.npy', rng.normal(size=len(st.item)).astype(np.float32))
    common = [
        '--train',
        'train_0_1',
        '--train',
        'train_1_2',
        '--tag',
        'tkd',
        '--d',
        '32',
        '--heads',
        '4',
        '--layers',
        '2',
        '--aux_form',
        'pair',
        '--aux',
        '15',
        '--budget',
        '4000',
        '--max_b',
        '16',
        '--cycles',
        '1',
        '--max_steps',
        '6',
        '--warmup',
        '2',
        '--ckpt_every',
        '100',
        '--eval_every',
        '100',
        '--workers',
        '1',
        '--device',
        'cpu',
    ]
    r = T.main(common + ['--teacher', 'tk', '--kd', '0.5'])
    assert 'mean' in r and not r['skipped_updates']
    with pytest.raises(AssertionError):
        T.main(common + ['--teacher', 'tk'])
