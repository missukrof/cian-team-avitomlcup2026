from __future__ import annotations

import numpy as np
import polars as pl
import pytest
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v8 import train
from avito_ranker_v8.crosspop import COUNTS, build as build_crosspop
from avito_ranker_v8.e4 import E4Store
from avito_ranker_v8.e5 import N_RAW, FusionRanker
from avito_ranker_v8.gen import gen_rows_den, pick_clicks

from test_e10 import COMPLEMENT, E8_TINY
from test_sf import COMMON

BASE = dict(
    d=24,
    heads=4,
    dropout=0,
    lmax=32,
    metrics=2,
    metric_dim=8,
    numeric_encoding=True,
    time_context=True,
    calibrated=True,
    aux=True,
    metric_bias=False,
)
E4_CFG = dict(BASE, arch='e4', n_x=N_RAW + len(COUNTS), layers=1, decoder_layers=1, cross_relations=True, nearest=0)
JX_CFG = dict(BASE, arch='jx', n_x=N_RAW, layers=2, nearest=0, relation_form='typed')


def _pair(mode='diff', seed=3):
    torch.manual_seed(seed)
    control = FusionRanker(e4=E4_CFG, jx=JX_CFG)
    torch.manual_seed(seed)
    model = FusionRanker(e4=dict(E4_CFG, gen_head=mode), jx=JX_CFG)
    return control, model


def _batch(store, idx):
    b = store.batch(np.asarray(idx), 'cpu')
    b.pop('xc_alt', None)
    return b


@pytest.mark.parametrize('mode', ['diff', 'nce'])
def test_head_leaves_weights_and_scores_paired(env, mode):
    build_crosspop(chunk=1)
    control, model = _pair(mode)
    sd, sd0 = model.state_dict(), control.state_dict()
    extra = set(sd) - set(sd0)
    assert extra and all(k.startswith('collab.gen.') for k in extra) and set(sd0) <= set(sd)
    for key, value in sd0.items():
        torch.testing.assert_close(value, sd[key], atol=0, rtol=0)
    b = _batch(E4Store(C.STORE / 'val', 32, crosspop=True), np.arange(8))
    control.eval()
    model.eval()
    with torch.no_grad():
        p, p0 = model.parts(b), control.parts(b)
    for key in ('score', 's_e', 's_j', 'order_e', 'order_j', 'gate'):
        torch.testing.assert_close(p[key], p0[key], atol=0, rtol=0)
    assert model.collab._gen_ctx is None
    again = FusionRanker.from_cfg(model.cfg)
    assert again.collab.gen is not None and again.content.gen is None and model.cfg['e4']['gen_head'] == mode


@pytest.mark.parametrize('mode', ['diff', 'nce'])
def test_head_trains_the_collaborative_encoder_only(env, mode):
    build_crosspop(chunk=1)
    _, model = _pair(mode)
    model.train()
    b = _batch(E4Store(C.STORE / 'train_0_1', 32, crosspop=True), np.arange(16))
    model.parts(b)
    state, ce = model.collab._gen_ctx
    assert state.shape == (16, 24) and ce.shape[-1] == 128
    gen = torch.Generator().manual_seed(5)
    before = torch.get_rng_state()
    terms = model.collab.gen(state, ce, b, gen)
    assert torch.equal(before, torch.get_rng_state())
    assert (terms['gen'] > 0) == (mode == 'diff') and terms['disc'] > 0
    (terms['gen'] + terms['disc']).backward()
    c = model.collab
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in c.blocks.parameters())
    assert all(
        p.grad is None
        for p in [
            *c.decoder.parameters(),
            *c.mlp.parameters(),
            *model.content.parameters(),
            *model.gate_net.parameters(),
        ]
    )


def test_rows_den_matches_pick_clicks(env):
    build_crosspop(chunk=1)
    b = _batch(E4Store(C.STORE / 'train_0_1', 32, crosspop=True), np.arange(16))
    rows, _ = pick_clicks(b, torch.Generator().manual_seed(0))
    assert float(gen_rows_den(b)) == rows.numel() > 2


def test_e10gen_trains_resumes_exports_and_moves_the_encoder(env, capsys):
    build_crosspop(chunk=1)
    base = COMMON + E8_TINY + COMPLEMENT
    gen = base + ['--gen_head', 'diff', '--tag', 'e10g']
    assert train.main(gen + ['--stop_at', '4']) == {'stopped_at': 4}
    out = capsys.readouterr().out
    assert (
        'E10-GEN generative head diff (I614): gen_w 0.02, gen_disc 0.1, on the collaborative contour user token' in out
    )
    res = train.main(gen + ['--resume', '--score_test'])
    out = capsys.readouterr().out
    assert 'resumed from step 4' in out and not res['skipped_updates']
    for pre in ('e5', 'e5c', 'e5j'):
        for split in ('val', 'test'):
            df = pl.read_parquet(C.art(f'{pre}_e10g_{split}.parquet'))
            assert df.height > 0 and df['score'].is_finite().all()
    model, cfg = train.load_model('e10g', 'cpu')
    assert cfg['e4']['gen_head'] == 'diff' and model.collab.gen is not None
    train.main(base + ['--tag', 'e10c'])
    control, _ = train.load_model('e10c', 'cpu')
    enc = lambda m: torch.cat([p.detach().flatten() for p in m.collab.blocks.parameters()])
    assert (enc(model) - enc(control)).abs().max() > 1e-5


def test_e10gen_accum_rescales_the_head(env, monkeypatch):
    """with --accum 2 the chunk factor of the head = chunk rows / (batch rows x feed share): the weighted chunk means sum to the
    whole-batch mean of the head's terms (the diff draws differ per chunk, so the check is on the factor arithmetic)"""
    build_crosspop(chunk=1)
    seen = []
    real = train.accum_step

    def spy(b, step_loss, n, *args, norms=None, **kw):
        whole = norms(b)
        out = real(b, step_loss, n, *args, norms=norms, **kw)
        seen.append((whole, out[1]))
        return out

    monkeypatch.setattr(train, 'accum_step', spy)
    res = train.main(
        COMMON + E8_TINY + COMPLEMENT + ['--gen_head', 'diff', '--tag', 'e10ga', '--accum', '2', '--stop_at', '4']
    )
    assert res == {'stopped_at': 4} and len(seen) == 4
    for whole, terms in seen:
        assert whole['gen'] >= 1 and {'gen', 'gen_disc', 'complement'} <= set(terms), terms
        assert terms['gen'] > 0 and terms['gen_disc'] > 0


def test_trainer_rejects_bad_combinations(env):
    with pytest.raises(SystemExit):
        train.main(['--arch', 'jx', '--train', 'train_0_1', '--gen_head', 'diff', '--device', 'cpu'])
    with pytest.raises(SystemExit):
        train.main(COMMON + ['--gen_head', 'nce', '--gen_w', '0', '--gen_disc', '0', '--tag', 'bad'])
