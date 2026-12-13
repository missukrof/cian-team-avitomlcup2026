import numpy as np
import polars as pl
import pytest
import torch
from click.testing import CliRunner

from avito_ranker.nn.learned_metrics import LM_F, LM_SCALE, LearnedMetrics, lm_spec
from avito_ranker.nn.ranker import HistoryFeedRanker, load_ranker_checkpoint, ranker_from_hparams, train_ranker
from tests.test_nn_ranker import _toy_store
from tests.test_nn_stage_b import _toy_hist
from tests.test_numeric import _cli_setup

C = 5
SPEC = {'P': 3, 'r': 8, 'att': True, 'feat': True}


def _batch(B=3, Lc=4, Lh=6, n_num=2, seed=0, with_cvb=False):
    g = torch.Generator().manual_seed(seed)
    valid = torch.ones(B, Lc, dtype=torch.bool)
    valid[1, -1] = False
    h_valid = torch.ones(B, Lh, dtype=torch.bool)
    h_valid[2, :] = False
    h_valid[0, :2] = False
    b = {
        'x': torch.rand(B, Lc, n_num, generator=g),
        'pos_rel': torch.rand(B, Lc, generator=g),
        'cat': torch.randint(0, 4, (B, Lc), generator=g),
        'item_e': torch.nn.functional.normalize(torch.randn(B, Lc, 128, generator=g), dim=-1) * valid[..., None],
        'user_e': torch.nn.functional.normalize(torch.randn(B, 128, generator=g), dim=-1),
        'valid': valid,
        'h_e': torch.nn.functional.normalize(torch.randn(B, Lh, 128, generator=g), dim=-1) * h_valid[..., None],
        'h_type': torch.randint(0, 11, (B, Lh), generator=g),
        'h_source': torch.randint(0, 32, (B, Lh), generator=g),
        'h_cat': torch.randint(0, 4, (B, Lh), generator=g),
        'h_valid': h_valid,
        'm': torch.full((B,), Lc),
    }
    if with_cvb:
        cvb = torch.zeros(B, Lc, Lh, C)
        cvb[0, 1, 3] = torch.tensor([1.0, 2.0, 1.5, 0.7, 0.3])
        b['cvb'] = cvb
    return b


def _pair(seed=0, lm=SPEC, **kw):
    mk = lambda **e: HistoryFeedRanker(2, d=16, hidden=(32,), n_layers=2, n_heads=2, max_hist=6, dropout=0.0, **kw, **e)
    torch.manual_seed(seed)
    base = mk()
    r0 = torch.rand(3)
    torch.manual_seed(seed)
    m = mk(lm=lm)
    r1 = torch.rand(3)
    assert torch.equal(r0, r1)
    return base.eval(), m.eval()


@pytest.mark.parametrize('lm', [SPEC, {**SPEC, 'r': 128}, {**SPEC, 'att': False}, {**SPEC, 'feat': False}])
@pytest.mark.parametrize('cvb', [False, True])
def test_metrics_start_as_exactly_the_model_without_them(lm, cvb):
    base, m = _pair(lm=lm, cv_bias=C if cvb else 0)
    sb, sm = base.state_dict(), m.state_dict()
    assert all(torch.equal(sb[k], sm[k]) for k in sb) and all(k.startswith('lm.') for k in set(sm) - set(sb))
    b = _batch(with_cvb=cvb)
    with torch.no_grad():
        torch.testing.assert_close(m.score(b), base.score(b), rtol=0, atol=1e-6)


def test_spec_is_validated():
    assert lm_spec(0) is None and lm_spec(4) == {'P': 4, 'r': 32, 'att': True, 'feat': True}
    for bad in ((4, 0), (4, 129)):
        with pytest.raises(ValueError):
            lm_spec(*bad)
    with pytest.raises(ValueError):
        lm_spec(4, 32, att=False, feat=False)


def test_bias_enters_only_candidate_to_history_logits_and_is_added_to_the_cv_bias():
    _, m = _pair(cv_bias=C)
    with torch.no_grad():
        m.lm.att.copy_(torch.tensor([[0.5, -0.3, 0.2], [0.1, 0.4, -0.6]]))
        m.cvb_w.fill_(0.2)
    b = _batch(with_cvb=True)
    B, Lc, Lh, H = 3, 4, 6, 2
    cp, S, hv = m.lm.geometry(b['item_e'], b['h_e'], b['h_valid'])
    extra = m.lm.bias(S)
    torch.testing.assert_close(extra, LM_SCALE * torch.einsum('hp,bpcl->bhcl', m.lm.att.detach(), S))
    valid = torch.cat([b['h_valid'], b['valid']], 1)
    is_hist = torch.zeros(Lh + Lc, dtype=torch.bool)
    is_hist[:Lh] = True
    allowed = (valid[:, None, :] & (~is_hist[None, :, None] | is_hist[None, None, :])) | ~valid[:, :, None]
    mask = m.attention_mask(b, allowed, Lh, Lc, torch.float32, extra).reshape(B, H, Lh + Lc, Lh + Lc)
    blocked = ~allowed[:, None].expand(B, H, -1, -1)
    want = extra + torch.einsum('bqkc,hc->bhqk', b['cvb'], m.cvb_w.detach())
    torch.testing.assert_close(
        mask[:, :, Lh:, :Lh].masked_fill(blocked[:, :, Lh:, :Lh], 0), want.masked_fill(blocked[:, :, Lh:, :Lh], 0)
    )
    assert torch.isinf(mask[blocked]).all()
    assert (mask[:, :, :Lh][~blocked[:, :, :Lh]] == 0).all() and (
        mask[:, :, Lh:, Lh:][~blocked[:, :, Lh:, Lh:]] == 0
    ).all()
    assert float(S[:, :, :, :2][0].abs().max()) == 0.0 and float(S[2].abs().max()) == 0.0


def test_summaries_by_hand_and_masked_events():
    _, m = _pair()
    b = _batch()
    cp, S, hv = m.lm.geometry(b['item_e'], b['h_e'], b['h_valid'])
    x = m.lm.features(cp, S, hv, b)
    B, Lc = b['valid'].shape
    assert x.shape == (B, Lc, 3 * LM_F) and torch.isfinite(x).all()
    xh = x.view(B, Lc, 3, LM_F)
    assert float(xh[2, :, :, :6].abs().max()) == 0.0
    assert float(xh[1, -1].abs().max()) == 0.0
    s = S[0, 1, 2, 2:]
    assert abs(float(xh[0, 2, 1, 1]) - float(s.max())) < 1e-6 and abs(float(xh[0, 2, 1, 3]) - float(s.mean())) < 1e-6
    rec = torch.arange(3, -1, -1).float()
    w = torch.exp(-rec / 32.0)
    assert abs(float(xh[0, 2, 1, 4]) - float((s * w).sum() / w.sum())) < 1e-6
    hm = torch.zeros_like(b['h_valid'])
    hm[0, 5] = True
    _, S2, hv2 = m.lm.geometry(b['item_e'], b['h_e'], b['h_valid'], hm)
    assert float(S2[0, :, :, 5].abs().max()) == 0.0 and torch.equal(S2[1], S[1]) and not bool(hv2[0, 5])


def test_every_metric_weight_learns():
    _, m = _pair()
    m.train()
    b = _batch()
    w0 = m.lm.w.detach().clone()
    opt = torch.optim.SGD(m.parameters(), lr=0.5)
    seen = set()
    for _ in range(3):
        s = m.score(b)
        loss = -(torch.log_softmax(s.masked_fill(~b['valid'], -1e4), -1)[:, 0]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        seen |= {n for n, p in m.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0}
    assert {'lm.w', 'lm.att', 'lm.out_w'} <= seen and not torch.equal(w0, m.lm.w.detach())


def test_bf16_autocast_is_finite():
    _, m = _pair()
    with torch.no_grad():
        m.lm.att.fill_(0.3)
        m.lm.out_w.normal_(std=0.1)
    b = _batch()
    with torch.no_grad(), torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        s16 = m.score(b)
    with torch.no_grad():
        s32 = m.score(b)
    assert torch.isfinite(s16).all() and torch.allclose(s16.float(), s32, atol=0.1)


def test_train_ranker_learns_the_metrics_and_the_checkpoint_rebuilds_them():
    train, val = _toy_store(64, seed=6), _toy_store(32, seed=8)
    ht, hv = _toy_hist(train, L=6), _toy_hist(val, L=6)
    kw = dict(
        d=16,
        n_layers=1,
        n_heads=2,
        epochs=1,
        batch_feeds=16,
        eval_every=2,
        device='cpu',
        seed=0,
        hist_train=ht,
        hist_val=hv,
        position={'pos_mode': 'tower'},
    )
    model, res = train_ranker(train, val, np.arange(8), {'val_b': np.arange(8, 32)}, [0.0], lm=SPEC, **kw)
    assert (
        torch.count_nonzero(model.lm.att) > 0
        and torch.count_nonzero(model.lm.out_w) > 0
        and np.isfinite(res['val_scores']).all()
    )
    hp = {
        'n_num': train.n_num,
        'd': 16,
        'dropout': 0.1,
        'layers': 1,
        'heads': 2,
        'history': True,
        'columns': train.columns,
        'pos_mode': 'tower',
        'lm': SPEC,
    }
    m2 = ranker_from_hparams(hp, {k: v.clone() for k, v in model.state_dict().items()}, max_hist=6)
    assert torch.equal(m2.lm.w, model.lm.w)
    with pytest.raises(ValueError, match='history model'):
        train_ranker(train, val, np.arange(8), {}, [0.0], lm=SPEC, **{**kw, 'hist_train': None, 'hist_val': None})


def test_nn_train_with_lm_writes_a_checkpoint_that_rescore_reproduces(tmp_path):
    from avito_ranker.cli import main

    out, cfg = _cli_setup(tmp_path)
    args = ['--config', str(cfg), 'nn-train', '--label', 'T', '--epochs', '1', '--pos-mode', 'tower']
    r = CliRunner().invoke(main, args + ['--lm', '2', '--lm-dim', '8'])
    assert r.exit_code == 2 and '--lm needs --history' in r.output, r.output
    r = CliRunner().invoke(main, args + ['--history', '--lm', '2', '--lm-dim', '8'])
    assert r.exit_code == 0, r.output
    assert 'learned metrics: 2 x rank 8' in r.output
    stem = next(p.stem for p in out.glob('T_b_hist_lm2x8*.pt') if not p.stem.endswith(('_best', '_last')))
    hp, state = load_ranker_checkpoint(out / f'{stem}.pt')
    assert hp['lm'] == {'P': 2, 'r': 8, 'att': True, 'feat': True} and 'lm.w' in state
    r = CliRunner().invoke(
        main, ['--config', str(cfg), 'rescore', '--model', str(out / f'{stem}.pt'), '--label', 'R', '--split', 'val']
    )
    assert r.exit_code == 0, r.output
    got = next(iter(list(out.glob('R*_val.parquet')) + list((tmp_path / 'art').rglob('R*_val.parquet'))))
    j = pl.read_parquet(out / f'{stem}_val.parquet').join(pl.read_parquet(got), on=['feed_id', 'item_id'])
    assert j.height > 0 and np.allclose(j['score'].to_numpy(), j['score_right'].to_numpy(), atol=1e-5)
    r = CliRunner().invoke(main, args + ['--history', '--lm', '2', '--lm-no-att', '--lm-no-feat', '--label', 'T3'])
    assert r.exit_code == 2, r.output
