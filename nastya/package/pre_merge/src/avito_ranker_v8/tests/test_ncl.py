from __future__ import annotations

import numpy as np
import polars as pl
import pytest
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v8 import anchor, train
from avito_ranker_v8.crosspop import build as build_crosspop
from avito_ranker_v8.e4 import E4, E4Store, click_vs_negatives
from avito_ranker_v8.ncl import DuoRanker, anchor_hard_loss, feed_z, ncl_divergence

from test_sf import COMMON, E4_CFG


def _e4_args():
    args = list(COMMON)
    i = args.index('--jx_layers')
    del args[i : i + 2]
    args[args.index('--arch') + 1] = 'e4'
    return args


def _spy(monkeypatch, name):
    seen, real = [], getattr(train, name)

    def spy(*args, **kw):
        out = real(*args, **kw)
        seen.append((float(out[0]), out[1]))
        return out

    monkeypatch.setattr(train, name, spy)
    return seen


def test_feed_z_and_divergence_by_hand():
    g = torch.Generator().manual_seed(0)
    s, r = torch.randn(3, 6, generator=g), torch.randn(3, 6, generator=g)
    v = torch.ones(3, 6, dtype=torch.bool)
    v[2, 4:] = False
    y = torch.zeros(3, 6)
    y[0, 1] = 1
    y[1, 0] = 1
    y[2, 3] = 1
    z = feed_z(s, v)
    for i in range(3):
        x = s[i][v[i]]
        torch.testing.assert_close(
            z[i][v[i]], (x - x.mean()) / (x.var(unbiased=False) + 1e-6).sqrt(), atol=1e-5, rtol=1e-5
        )
    assert (z[2, 4:] == 0).all()
    torch.testing.assert_close(feed_z(3 * s + 7, v), z, atol=1e-4, rtol=1e-4)
    want = []
    for i in range(3):
        d = (feed_z(s, v) - feed_z(r, v))[i]
        neg = v[i] & (y[i] == 0)
        want.append(d[neg].var(unbiased=False))
    torch.testing.assert_close(ncl_divergence(s, r, v, y), torch.stack(want).mean(), atol=1e-5, rtol=1e-5)
    assert float(ncl_divergence(s, s, v, y)) < 1e-8

    k = 2
    want = []
    for i in range(3):
        d = (feed_z(s, v) - feed_z(r, v))[i]
        neg = (v[i] & (y[i] == 0)).nonzero().squeeze(1)
        top = neg[torch.topk(r[i][neg], k).indices]
        want.append(d[top].var(unbiased=False))
    torch.testing.assert_close(ncl_divergence(s, r, v, y, topk=k), torch.stack(want).mean(), atol=1e-5, rtol=1e-5)

    y1 = y.clone()
    y1[0] = 1
    y1[0, 0] = 0
    d = feed_z(s, v) - feed_z(r, v)
    rest = torch.stack([d[i][v[i] & (y1[i] == 0)].var(unbiased=False) for i in (1, 2)]).mean()
    torch.testing.assert_close(ncl_divergence(s, r, v, y1), rest, atol=1e-5, rtol=1e-5)
    rr = r.clone().requires_grad_(True)
    ss = s.clone().requires_grad_(True)
    ncl_divergence(ss, rr, v, y).backward()
    assert rr.grad is None and ss.grad is not None and torch.isfinite(ss.grad).all()


@pytest.fixture(scope='module')
def st(env):
    build_crosspop(chunk=1)
    return E4Store(C.STORE / 'train_0_1', 32, crosspop=True)


def test_duo_towers_start_apart_and_score_per_feed(st):
    torch.manual_seed(0)
    duo = DuoRanker(dict(E4_CFG), seed_b=123).eval()
    pa = dict(duo.a.named_parameters())
    pb = dict(duo.b.named_parameters())
    assert pa.keys() == pb.keys() and any(not torch.equal(pa[k], pb[k]) for k in pa)
    assert not set(map(id, duo.a.parameters())) & set(map(id, duo.b.parameters()))
    torch.manual_seed(0)
    again = DuoRanker(dict(E4_CFG), seed_b=123)
    for (k, p), q in zip(duo.state_dict().items(), again.state_dict().values()):
        assert torch.equal(p, q), k
    b = st.batch(np.arange(9), 'cpu')
    with torch.no_grad():
        whole = duo(b)
        want = 0.5 * (feed_z(duo.a(b), b['c_valid']) + feed_z(duo.b(b), b['c_valid']))
        torch.testing.assert_close(whole[b['c_valid']], want[b['c_valid']], atol=1e-5, rtol=1e-5)
        alone = duo(st.batch(np.array([4]), 'cpu'))
    torch.testing.assert_close(alone[0, : st.M[4]], whole[4, : st.M[4]], atol=5e-5, rtol=5e-5)


def _toy_step_loss(lam, last):
    def step_loss(b, grp=None, net=None, ref=None, ref_valid=None):
        s0 = net(b)
        cv = b['c_valid']
        loss = click_vs_negatives(s0, b['tgt'], cv)
        div = ncl_divergence(s0, ref, cv & ref_valid, b['tgt'])
        loss = loss - lam * div
        last['s0'] = s0.detach().float()
        return loss, {'click': float(loss.detach()), 'ncl_div': float(div.detach())}

    return step_loss


def _grads(duo, b, lam):
    last = {}
    opt = torch.optim.SGD(duo.parameters(), lr=0.0)
    train.duo_step(b, dict(b), _toy_step_loss(lam, last), duo, opt, [], 1, print, last, 'cpu', 'off')
    return (
        {k: p.grad.clone() for k, p in duo.a.named_parameters() if p.grad is not None},
        {k: p.grad.clone() for k, p in duo.b.named_parameters() if p.grad is not None},
    )


def test_duo_step_couples_the_towers_only_through_the_term(st):
    torch.manual_seed(0)
    duo = DuoRanker(dict(E4_CFG), seed_b=5)
    b = st.batch(np.arange(12), 'cpu')
    ga0, _ = _grads(duo, b, 0.0)
    with torch.no_grad():
        for p in duo.b.parameters():
            p.add_(0.05 * torch.randn_like(p))
    ga1, _ = _grads(duo, b, 0.0)
    for k in ga0:
        torch.testing.assert_close(ga1[k], ga0[k], atol=1e-6, rtol=1e-5)
    ga2, _ = _grads(duo, b, 0.5)
    assert any(not torch.allclose(ga2[k], ga1[k], atol=1e-6) for k in ga1)

    torch.manual_seed(1)
    duo.zero_grad()
    _, gb = _grads(duo, b, 0.5)
    duo.zero_grad()
    with torch.no_grad():
        ref_a = duo.a(b).float()
    loss = click_vs_negatives(duo.b(b), b['tgt'], b['c_valid']) - 0.5 * ncl_divergence(
        duo.b(b), ref_a, b['c_valid'], b['tgt']
    )
    loss.backward()
    norm = torch.sqrt(sum((p.grad**2).sum() for p in duo.b.parameters() if p.grad is not None))
    scale = min(1.0, 1.0 / (float(norm) + 1e-6))
    for k, p in duo.b.named_parameters():
        if p.grad is not None:
            torch.testing.assert_close(gb[k], p.grad * scale, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize(
    'bad', [['--ncl', '0.3'], ['--duo', '--accum', '2'], ['--duo', '--anchor', 'x'], ['--duo', '--pos_dropout', '0.5']]
)
def test_cli_rejects(env, bad):
    with pytest.raises(SystemExit):
        train.main(COMMON + ['--tag', 'bad'] + bad)


def _write_anchor(name, fn):
    for t in ('train_0_1', 'train_1_2'):
        st = E4Store(C.STORE / t, 32, crosspop=True)
        np.save(C.STORE / t / f'anchor_{name}.npy', fn(len(st.item)).astype(np.float32))


def test_anchor_from_out_of_fold_files(env, tmp_path):
    build_crosspop(chunk=1)
    st = E4Store(C.STORE / 'train_0_1', 32, crosspop=True)
    want = np.random.default_rng(4).normal(size=len(st.item)).astype(np.float32)
    fold = train.train_fold(st)
    for h in (0, 1):
        feeds = np.flatnonzero(fold != h)
        rows = anchor.rows_of(st, feeds)
        pl.DataFrame(
            {
                'feed_id': np.repeat(np.asarray(st.feed_id)[np.sort(feeds)], st.M[np.sort(feeds)]).astype(np.int64),
                'item_id': np.asarray(st.item)[rows].astype(np.int64),
                'score': want[rows],
                'target': np.zeros(len(rows), np.int8),
            }
        ).write_parquet(tmp_path / f'e4_stats_calibrated_h{h}_s20_oof_train_0_1.parquet')
    anchor.main(['oof', str(tmp_path), '--train', 'train_0_1'])
    np.testing.assert_array_equal(np.load(C.STORE / 'train_0_1' / 'anchor_oof.npy'), want)
    b = E4Store(C.STORE / 'train_0_1', 32, crosspop=True, anchor='oof').batch_np(np.array([3, 0]))
    for r, f in enumerate((3, 0)):
        np.testing.assert_array_equal(b['anc'][r, : st.M[f]], want[st.c_off[f] : st.c_off[f + 1]])
        assert (b['anc'][r, st.M[f] :] == 0).all()
    bad = pl.read_parquet(tmp_path / 'e4_stats_calibrated_h0_s20_oof_train_0_1.parquet')
    bad.reverse().write_parquet(tmp_path / 'e4_stats_calibrated_h0_s20_oof_train_0_1.parquet')
    with pytest.raises(ValueError, match='store order'):
        anchor.main(['oof', str(tmp_path), '--train', 'train_0_1'])


@pytest.mark.parametrize('lam', [0.0, 0.3])
def test_anti_anchor_loss_is_the_recipe_minus_lambda_divergence(env, monkeypatch, lam):
    build_crosspop(chunk=1)
    _write_anchor('rnd', lambda n: np.random.default_rng(2).normal(size=n))
    seen = _spy(monkeypatch, 'accum_step')
    train.main(
        COMMON + ['--tag', f'aa{int(lam * 10)}', '--stop_at', '4', '--anchor', 'rnd', '--ncl', str(lam), '--accum', '2']
    )
    assert len(seen) == 4
    for total, t in seen:
        want = t['click'] + t['click_e'] + t['click_j'] + 5 * (t['order'] + t['order_j']) - lam * t['ncl_div']
        assert t['ncl_div'] > 0 and abs(total - want) < 1e-4 * max(1.0, abs(want)), (total, want, t)


@pytest.mark.parametrize('arch', ['e4', 'e5'])
def test_duo_trains_resumes_and_exports_three_members(env, monkeypatch, capsys, arch):
    build_crosspop(chunk=1)
    seen = _spy(monkeypatch, 'duo_step')
    base = _e4_args() if arch == 'e4' else list(COMMON)
    tag = f'duo{arch}'
    args = base + ['--tag', tag, '--duo', '--ncl', '0.3', '--score_test']
    assert train.main(args + ['--stop_at', '4']) == {'stopped_at': 4}
    done = train.main(args + ['--resume'])
    assert not done['skipped_updates'] and len(seen) == 8
    out = capsys.readouterr().out
    assert 'I570 NCL: Дуэт (two towers' in out and '| ema_a {' in out and '| ema_b {' in out
    for _, t in seen:
        assert {'a_click', 'b_click', 'a_ncl_div', 'b_ncl_div'} <= set(t) and t['a_ncl_div'] > 0
    pre = {
        'duo': f'duo_{tag}',
        'a': (f'e4_{tag}_a' if arch == 'e4' else f'e5_{tag}_a'),
        'b': (f'e4_{tag}_b' if arch == 'e4' else f'e5_{tag}_b'),
    }
    fr = {k: pl.read_parquet(C.art(f'{p}_val.parquet')) for k, p in pre.items()}
    for k, f in fr.items():
        assert f['score'].is_finite().all() and f.height == fr['duo'].height, k
    if arch == 'e5':
        assert C.art(f'e5j_{tag}_a_val.parquet').exists() and C.art(f'e5c_{tag}_b_val.parquet').exists()

    j = fr['duo'].rename({'score': 'd'}).with_columns(a=fr['a']['score'], b=fr['b']['score'])
    z = lambda c: (
        (pl.col(c) - pl.col(c).mean().over('feed_id')) / (pl.col(c).std(ddof=0).over('feed_id') ** 2 + 1e-6).sqrt()
    )
    chk = j.with_columns(want=0.5 * (z('a') + z('b')))
    assert np.corrcoef(chk['d'].to_numpy(), chk['want'].to_numpy())[0, 1] > 0.99
    assert np.abs(chk['d'].to_numpy() - chk['want'].to_numpy()).mean() < 0.05
    net, cfg = train.load_model(tag, 'cpu')
    assert isinstance(net, DuoRanker) and cfg['arch'] == 'duo' and cfg['tower']['arch'] == arch


SMALL_E4 = [
    '--d',
    '24',
    '--heads',
    '4',
    '--lmax',
    '32',
    '--decoder_layers',
    '1',
    '--metrics',
    '2',
    '--metric_dim',
    '8',
    '--hyper',
    '4',
    '--cycles',
    '2',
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
    '--amp',
    'off',
    '--score_budget',
    '600',
]


@pytest.mark.parametrize(
    'arm,flag,lam',
    [
        ('du0', '--duo', '0.3'),
        ('du0c', '--duo', '0'),
        ('aa_g1', '--anchor', '0.3'),
        ('aa_g1c', '--anchor', '0'),
        ('ah_g1', '--anchor', '0'),
        ('aa_e7', '--anchor', '0.3'),
        ('duo_e7', '--duo', '0.3'),
    ],
)
def test_run_e4_ncl_arms(env, tmp_path, arm, flag, lam):
    from test_sf import _last, _recipe

    argv = _recipe(arm, tmp_path, AA_ANCHOR='rnd')
    assert (
        flag in argv
        and _last(argv, '--ncl') == lam
        and _last(argv, '--hyper') == '16'
        and _last(argv, '--cycles') == '5'
    )
    if arm.startswith('du0'):
        assert _last(argv, '--budget') == '45000'
    if flag == '--anchor':
        assert _last(argv, '--anchor') == 'rnd'
    if arm in ('aa_e7', 'duo_e7'):
        assert _last(argv, '--arch') == 'e5' and _last(argv, '--refine_k') == '32'
        return
    build_crosspop(chunk=1)
    _write_anchor('rnd', lambda n: np.random.default_rng(2).normal(size=n))
    argv[argv.index('--tag') + 1] = f'rec_{arm}'
    done = train.main(argv + SMALL_E4 + ['--budget', '600'])
    assert not done['skipped_updates']


def test_anchor_hard_by_hand_and_gradient_only_on_click_and_anchor_mistakes():
    s = torch.tensor(
        [[2.0, 1.0, 0.5, -1.0, 0.0], [0.3, 0.1, 0.2, 0.0, 0.0], [0.5, 0.4, 0.3, 0.0, 0.0], [1.0, 3.0, -2.0, 0.7, 0.0]],
        requires_grad=True,
    )
    ref = torch.tensor(
        [[0.5, 0.1, 0.9, 0.5, 9.0], [2.0, 1.0, 0.0, 0.0, 9.0], [1.0, 2.0, 3.0, 0.0, 0.0], [0.2, 1.5, 0.1, 0.9, 9.0]]
    )
    v = torch.ones(4, 5, dtype=torch.bool)
    v[:, 4] = False
    v[1, 3] = False
    t = torch.zeros(4, 5)
    t[0, 0] = 1
    t[1, 0] = 1
    t[3, 0] = 1
    t[3, 3] = 1
    l, share = anchor_hard_loss(s, ref, v, t)
    e = lambda *x: sum(np.exp(i) for i in x)
    l0 = -np.log(e(2.0) / e(2.0, 0.5, -1.0))
    l3 = -np.log(e(1.0, 0.7) / e(1.0, 0.7, 3.0))
    assert abs(float(l) - (l0 + l3) / 3) < 1e-6 and abs(float(share) - 2 / 3) < 1e-6
    l.backward()
    g = s.grad
    assert torch.isfinite(g).all()
    assert (g[0, [1, 4]] == 0).all() and (g[1] == 0).all() and (g[2] == 0).all() and (g[3, [2, 4]] == 0).all()
    assert g[0, 0] < 0 and (g[0, [2, 3]] > 0).all() and g[3, 1] > 0 and (g[3, [0, 3]] < 0).all()


def test_anchor_hard_is_zero_when_the_anchor_is_right_and_ignores_padding():
    s = torch.randn(3, 6)
    t = torch.zeros(3, 6)
    t[:, 2] = 1
    ref = torch.zeros(3, 6)
    ref[:, 2] = 5.0
    ref[:, 5] = 50.0
    v = torch.ones(3, 6, dtype=torch.bool)
    v[:, 5] = False
    l, share = anchor_hard_loss(s, ref, v, t)
    assert float(l) == 0 and float(share) == 0


def test_ah_g1_is_its_control_plus_one_flag(env, tmp_path):
    from test_sf import _recipe

    ah = _recipe('ah_g1', tmp_path, AA_ANCHOR='rnd', AH_W='0.25')
    c = _recipe('aa_g1c', tmp_path, AA_ANCHOR='rnd')
    i = ah.index('--anchor_hard')
    assert ah[i + 1] == '0.25'
    rest = ah[:i] + ah[i + 2 :]
    tag = lambda a: [x if a[k - 1] != '--tag' else 'T' for k, x in enumerate(a)]
    assert tag(rest) == tag(c)


def test_anchor_hard_needs_an_anchor(env):
    with pytest.raises(SystemExit):
        train.main(COMMON + ['--tag', 'ah_bad', '--stop_at', '1', '--anchor_hard', '0.5'])


@pytest.mark.parametrize('w', [0.0, 0.5])
def test_anchor_hard_loss_is_the_recipe_plus_w_times_the_term(env, monkeypatch, capsys, w):
    build_crosspop(chunk=1)
    _write_anchor('rnd', lambda n: np.random.default_rng(2).normal(size=n))
    seen = _spy(monkeypatch, 'accum_step')
    train.main(
        COMMON
        + ['--tag', f'ah{int(w * 10)}', '--stop_at', '4', '--anchor', 'rnd', '--anchor_hard', str(w), '--accum', '2']
    )
    assert f'lambda 0.0, topk 0, anchor_hard {w}' in capsys.readouterr().out
    assert len(seen) == 4
    for total, t in seen:
        want = t['click'] + t['click_e'] + t['click_j'] + 5 * (t['order'] + t['order_j']) + w * t.get('ah', 0.0)
        assert abs(total - want) < 1e-4 * max(1.0, abs(want)), (total, want, t)
        if w:
            assert t['ah'] > 0 and 0 < t['ah_share'] <= 1
        else:
            assert 'ah' not in t
