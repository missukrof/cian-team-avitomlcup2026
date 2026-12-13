import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from avito_ranker.nn import package as Z
from avito_ranker.nn.ranker import (
    FeedBatcher,
    FeedRanker,
    HistoryFeedRanker,
    ranker_from_hparams,
    score_store,
    train_ranker,
)
from tests.test_nn_ranker import _toy_store
from tests.test_recent_ssl import _hist


def _gen(seed=0):
    return torch.Generator().manual_seed(seed)


def test_hparams_tag_and_defaults_off():
    zh = Z.z_hparams(None)
    assert zh == Z.Z_DEFAULTS and not Z.z_on(zh) and Z.z_tag(zh) == ''
    zh = Z.z_hparams(
        {
            'kd_head': True,
            'hd_sample': 0.3,
            'opt': 'muon',
            'fc_rate': 0.15,
            'fc_emb': 0.1,
            'cl_weight': 0.3,
            'z_off_frac': 0.25,
            'div_weight': 0.3,
            'sam_rho': 0.05,
            'rn': True,
        }
    )
    assert Z.z_on(zh) and Z.z_tag(zh) == '_kdh_hd2s0.3i0.3_muon_fc0.15e0.1_cl0.3o0.25_div0.3_sam0.05_rn'
    assert Z.z_tag(Z.z_hparams({'kd_off_frac': 0.25})) == '_kda0.25' and set(Z.Z_ARMS) >= {
        'muon',
        'fc',
        'hd2',
        'kdh',
        'div',
        'cl',
        'sam',
        'rn',
        'kda',
    }
    for a_ in Z.Z_ARMS:
        assert Z.arm_stem(a_, 0).startswith('NN_Zt4_ep4_b_hist_xsp-st-cv_ple_tower_pd0.3_aux0.5_kd') and Z.arm_stem(
            a_, 0
        ).endswith('_wa_s0')
    with pytest.raises(ValueError, match='unknown'):
        Z.z_hparams({'foo': 1})
    with pytest.raises(ValueError, match='corruption'):
        Z.z_hparams({'cl_weight': 0.3})
    with pytest.raises(ValueError, match='bad stage-Z'):
        Z.z_hparams({'hd_item': 1.0})


def test_hd2_keeps_newest_gates_rows_and_zeroes_content():
    B, L, D = 400, 8, 4
    hv = torch.ones(B, L, dtype=torch.bool)
    hv[:, :3] = False
    hv[0] = False
    he = torch.ones(B, L, D)
    b = {'h_valid': hv, 'h_e': he, 'other': torch.arange(B)}
    out = Z.drop_history_events_v2(b, p_item=0.5, p_sample=0.3, keep_last=True, gen=_gen(1))
    assert out['other'] is b['other'] and out['h_valid'].shape == hv.shape
    assert bool(out['h_valid'][1:, 7].all())
    assert not out['h_valid'][0].any()
    touched = (out['h_valid'] != hv).any(1)
    assert 0.2 < touched.float().mean() < 0.4
    kept = out['h_valid'][touched][:, 3:7].float().mean()
    assert 0.4 < kept < 0.6
    assert torch.equal(out['h_e'][~out['h_valid']], torch.zeros_like(out['h_e'][~out['h_valid']]))
    assert torch.equal(out['h_e'][out['h_valid']], torch.ones_like(out['h_e'][out['h_valid']]))
    untouched = Z.drop_history_events_v2(b, 0.5, 0.0, True, _gen(1))
    assert untouched is b
    no_last = Z.drop_history_events_v2(b, 0.9, 1.0, False, _gen(2))
    assert not bool(no_last['h_valid'][1:, 7].all())


def test_corrupt_batch_rate_source_and_padding():
    g = _gen(0)
    B, L, Fn = 64, 10, 6
    valid = torch.rand(B, L) < 0.7
    valid[:, 0] = True
    x = torch.arange(B * L * Fn, dtype=torch.float32).reshape(B, L, Fn)
    e = torch.randn(B, L, 128)
    b = {'x': x, 'valid': valid, 'item_e': e}
    out = Z.corrupt_batch(b, rate=0.2, emb_p=0.3, gen=g)
    assert out['x'] is not x and torch.equal(b['x'], x)
    changed = out['x'] != x
    assert not changed[~valid].any()
    share = changed[valid].float().mean()
    assert 0.15 < share < 0.25
    for f in range(Fn):
        vals = out['x'][..., f][changed[..., f]]
        pool = x[..., f][valid]
        assert torch.isin(vals, pool).all()
    zeroed = (out['item_e'] == 0).all(-1)
    assert not zeroed[~valid].any() and 0.22 < zeroed[valid].float().mean() < 0.38
    assert torch.equal(out['item_e'][~zeroed], e[~zeroed])


def test_contrastive_loss_identity_and_shuffle():
    g = _gen(3)
    B, L, D = 5, 7, 16
    valid = torch.ones(B, L, dtype=torch.bool)
    valid[0, 4:] = False
    valid[1, 1:] = False
    z = torch.randn(B, L, D, generator=g)
    same = Z.contrastive_loss(z, z, valid, tau=0.05)
    assert float(same) < 0.2
    perm = z[:, torch.randperm(L, generator=g)]
    assert float(Z.contrastive_loss(z, perm, valid, tau=0.05)) > float(same) + 1.0

    a, p = F.normalize(z[0, :4], dim=-1), F.normalize(z[0, :4], dim=-1)
    ce = F.cross_entropy(a @ p.T / 0.05, torch.arange(4))
    full = Z.contrastive_loss(z[:1, :4], z[:1, :4], valid[:1, :4], 0.05)
    assert torch.allclose(full, ce, atol=1e-5)
    assert float(Z.contrastive_loss(z[1:2], z[1:2], valid[1:2], 0.1)) == 0.0


def test_diversity_penalty_matches_manual_cosine():
    g = _gen(4)
    s = torch.randn(3, 6, generator=g)
    t = torch.randn(3, 6, generator=g)
    valid = torch.ones(3, 6, dtype=torch.bool)
    valid[2, 3:] = False
    pen = Z.diversity_penalty(s, t, valid)
    man = []
    for i in range(3):
        v = valid[i]
        a, b = s[i][v] - s[i][v].mean(), t[i][v] - t[i][v].mean()
        man.append(float(a @ b / (a.norm() * b.norm())))
    assert abs(float(pen) - np.mean(man)) < 1e-5
    assert float(Z.diversity_penalty(s, s, valid)) > 0.999


def test_ranknet_loss_matches_manual():
    s = torch.tensor([[2.0, 0.5, -1.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    y = torch.tensor([[1, 0, 0, 1], [0, 0, 0, 0]])
    valid = torch.tensor([[True, True, True, False], [True, True, True, True]])
    loss = Z.ranknet_loss(s, y, valid)
    pairs = [(2.0, 0.5), (2.0, -1.0)]
    man = np.mean([float(F.softplus(torch.tensor(n - p))) for p, n in pairs])
    assert abs(float(loss) - man) < 1e-6


def test_newton_schulz_orthogonalises_and_rms_matches():
    g = _gen(5)
    m = torch.randn(96, 32, generator=g)
    o = Z.newton_schulz5(m)
    sv = torch.linalg.svdvals(o)
    assert 0.6 < float(sv.min()) and float(sv.max()) < 1.3
    upd = o * (0.2 * np.sqrt(96))
    rms = float(upd.pow(2).mean().sqrt())
    assert 0.12 < rms < 0.28


def test_muon_param_partition_and_optimizer_runs():
    torch.manual_seed(0)
    model = HistoryFeedRanker(
        2, d=32, hidden=(64,), dropout=0.0, n_layers=1, n_heads=2, max_hist=16, pos_mode='tower', aux_head=True
    )
    mu, rest = Z.muon_params(model)
    names = {id(p): n for n, p in model.named_parameters()}
    mu_names = {names[id(p)] for p in mu}
    assert all(p.ndim == 2 and min(p.shape) >= 16 for p in mu)
    assert 'head.2.weight' not in mu_names and 'pos_tower.net.0.weight' not in mu_names
    assert not any('emb' in n for n in mu_names) and any('in_proj_weight' in n for n in mu_names)
    assert len(mu) + len(rest) == len(list(model.parameters()))
    opt = Z.build_optimizer(model, Z.z_hparams({'opt': 'muon'}), lr=1e-3, weight_decay=0.01)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    store = _toy_store(16, seed=1)
    b = FeedBatcher(store, torch.device('cpu'), _hist(store, seed=1)).batch(np.arange(8), pos_fill=0.0)
    loss = model.outputs(b)['score'].pow(2).mean()
    loss.backward()
    opt.step()
    moved = [n for n, p in model.named_parameters() if not torch.equal(p, before[n])]
    assert any(n in mu_names for n in moved) and any(n not in mu_names for n in moved)
    sd = opt.state_dict()
    assert 'buf' in next(iter(sd['state'].values())) or any('buf' in v for v in sd['state'].values())
    with pytest.raises(ValueError, match='no 2-D'):
        Z.build_optimizer(nn.Sequential(nn.Linear(4, 1)), Z.z_hparams({'opt': 'muon'}), 1e-3, 0.0)


def test_adamw_branch_of_muonadamw_matches_torch_adamw():
    torch.manual_seed(1)
    a, b = nn.Linear(8, 1), nn.Linear(8, 1)
    b.load_state_dict(a.state_dict())
    oa = torch.optim.AdamW(a.parameters(), lr=1e-2, weight_decay=0.1)
    ob = Z.MuonAdamW([{'params': list(b.parameters()), 'muon': False}], lr=1e-2, weight_decay=0.1)
    x = torch.randn(16, 8)
    for _ in range(5):
        for m, o in ((a, oa), (b, ob)):
            o.zero_grad()
            m(x).pow(2).mean().backward()
            o.step()
    assert torch.allclose(a.weight, b.weight, atol=1e-6) and torch.allclose(a.bias, b.bias, atol=1e-6)


def test_new_heads_leave_other_weights_untouched():
    torch.manual_seed(0)
    base = HistoryFeedRanker(
        2, d=32, hidden=(64,), dropout=0.0, n_layers=1, n_heads=2, max_hist=16, pos_mode='tower', aux_head=True
    )
    torch.manual_seed(0)
    withz = HistoryFeedRanker(
        2,
        d=32,
        hidden=(64,),
        dropout=0.0,
        n_layers=1,
        n_heads=2,
        max_hist=16,
        pos_mode='tower',
        aux_head=True,
        kd_head=True,
        cl_dim=16,
    )
    sb, sz = base.state_dict(), withz.state_dict()
    assert set(sz) - set(sb) == {
        'kd_out.weight',
        'kd_out.bias',
        'cl_proj.norm.weight',
        'cl_proj.norm.bias',
        'cl_proj.lin.weight',
        'cl_proj.lin.bias',
    }
    assert all(torch.equal(sb[k], sz[k]) for k in sb)
    store = _toy_store(12, seed=2)
    bt = FeedBatcher(store, torch.device('cpu'), _hist(store, seed=2)).batch(np.arange(6), pos_fill=0.0)
    base.eval()
    withz.eval()
    o1, o2 = base.outputs(bt), withz.outputs(bt)
    assert (
        torch.equal(o1['score'], o2['score'])
        and o1['kdh'] is None
        and o2['kdh'].shape == o2['score'].shape
        and o2['hidden'] is not None
    )
    plain = FeedRanker(2, d=16, hidden=(32,), dropout=0.0)
    assert plain.outputs(FeedBatcher(store, torch.device('cpu')).batch(np.arange(3), pos_fill=0.0))['kdh'] is None


def test_sam_perturb_and_restore():
    torch.manual_seed(0)
    lin = nn.Linear(4, 2)
    before = lin.weight.detach().clone()
    lin(torch.randn(8, 4)).sum().backward()
    moves = Z.sam_perturb(list(lin.parameters()), rho=0.1)
    total = torch.sqrt(sum(e.pow(2).sum() for _, e in moves))
    assert abs(float(total) - 0.1) < 1e-5 and not torch.equal(lin.weight, before)
    Z.sam_restore(moves)
    assert torch.allclose(lin.weight, before, atol=1e-7)


def _train(train, val, feeds, hist, **extra):
    kw = dict(
        hist_train=hist[0],
        hist_val=hist[1],
        d=32,
        dropout=0.0,
        batch_feeds=16,
        lr=3e-3,
        eval_every=3,
        device='cpu',
        seed=0,
        n_layers=1,
        n_heads=2,
        position={'pos_mode': 'tower', 'pos_dropout': 0.3, 'aux_weight': 0.5},
        averaging={'ema_decays': [0.99], 'final': 'last'},
    )
    return train_ranker(train, val, feeds[:10], {'all': feeds}, [0.0], epochs=2, **kw, **extra)


def test_train_ranker_default_path_unchanged_and_every_option_runs():
    train, val = _toy_store(96, seed=4), _toy_store(40, seed=5)
    hist = (_hist(train, seed=1), _hist(val, seed=2))
    feeds = np.arange(val.n_feeds)
    _, base = _train(train, val, feeds, hist)
    _, zero = _train(train, val, feeds, hist, z={'opt': 'adamw'})
    np.testing.assert_array_equal(base['val_scores'], zero['val_scores'])
    rng = np.random.default_rng(0)
    teacher = rng.normal(size=len(train.target)).astype(np.float32)
    from avito_ranker.nn.distill import combine_members

    logp = combine_members([teacher], train.offsets)
    kd = dict(distill={'teacher': 'toy', 'kd_weight': 0.5, 'kd_target': 'relevance'}, teacher_logp=logp)
    runs = {
        'hd2': dict(z={'hd_sample': 0.5, 'hd_item': 0.5}),
        'muon': dict(z={'opt': 'muon'}),
        'fc': dict(z={'fc_rate': 0.2, 'fc_emb': 0.1, 'z_off_frac': 0.25}),
        'cl': dict(z={'fc_rate': 0.2, 'fc_emb': 0.1, 'cl_weight': 0.3, 'z_off_frac': 0.25}),
        'kdh': dict(z={'kd_head': True}, **kd),
        'div': dict(z={'div_weight': 0.3}, **kd),
        'sam': dict(z={'sam_rho': 0.05, 'sam_every': 2}),
        'rn': dict(z={'rn': True}),
        'kda': dict(z={'kd_off_frac': 0.5}, **kd),
    }
    for name, extra in runs.items():
        model, res = _train(train, val, feeds, hist, **extra)
        assert np.isfinite(res['val_scores']).all(), name
        assert not np.array_equal(res['val_scores'], base['val_scores']), name
        if name == 'cl':
            assert any('cl_loss' in r for r in res['log']) and model.cl_proj is not None
        if name == 'div':
            assert any('div_cos' in r for r in res['log'])
        if name == 'kda':
            assert 'kd_loss' in res['log'][0] and 'kd_loss' not in res['log'][-1]
        if name == 'kdh':
            assert 'kdh_val_scores' in res and np.isfinite(res['kdh_val_scores']).all()
            assert not np.allclose(res['kdh_val_scores'], res['val_scores'])
            vb = FeedBatcher(val, torch.device('cpu'), hist[1])
            np.testing.assert_allclose(
                score_store(model, vb, None, [0.0], output='kdh'), res['kdh_val_scores'], atol=1e-5
            )
            hp = {
                'n_num': 2,
                'd': 32,
                'dropout': 0.0,
                'layers': 1,
                'heads': 2,
                'history': True,
                'pos_mode': 'tower',
                'aux_head': True,
                'kd_head': True,
            }
            m2 = ranker_from_hparams(hp, model.state_dict(), max_hist=hist[1].max_len)
            assert m2.kd_out is not None
            with pytest.raises(RuntimeError):
                ranker_from_hparams({**hp, 'kd_head': False}, model.state_dict(), max_hist=hist[1].max_len)
        if name == 'cl':
            hp = {
                'n_num': 2,
                'd': 32,
                'dropout': 0.0,
                'layers': 1,
                'heads': 2,
                'history': True,
                'pos_mode': 'tower',
                'aux_head': True,
                'cl_dim': 64,
            }
            assert ranker_from_hparams(hp, model.state_dict(), max_hist=hist[1].max_len).cl_proj is not None
    with pytest.raises(ValueError, match='need a teacher'):
        _train(train, val, feeds, hist, z={'kd_head': True})
    with pytest.raises(ValueError, match='not combined'):
        _train(train, val, feeds, hist, z={'rn': True}, tricks={'pos_sep': True})
