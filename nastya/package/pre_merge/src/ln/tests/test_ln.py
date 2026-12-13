import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ln import cluster as CL
from ln import data as D
from ln.feats import build_inputs, zrank
from ln.model import Ranker, click_target, listwise, lr_at, order_target
from ln.optim import Muon, make_optimisers, newton_schulz, split_params
from ln import x2 as X2

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope='module')
def loaded(world):
    dev = torch.device('cpu')
    tab = D.Tables(world['data'], ['train', 'val', 'test'], dev)
    tr = D.Split(world['store'], world['tags'].split(','), tab.off['train'], dev)
    va = D.Split(world['store'], ['val'], tab.off['val'], dev)
    C1, C2 = CL.fit_codebooks(tab, 0, 3000, 4, 4, iters=5)
    codes = CL.assign_codes(tab, C1, C2)
    stats = CL.ClusterStats.build(tab, tr, codes, 16, window=3, log=lambda *a: None)
    return dict(tab=tab, tr=tr, va=va, stats=stats, codes=codes)


def test_split_matches_the_store(world, loaded):
    """flat tensors and padded batches reproduce the stored rows; embedding indices get the part offset"""
    tr, tab = loaded['tr'], loaded['tab']
    f0 = np.load(world['store'] / 'train_0_32' / 'feeds.npz')
    c0 = np.load(world['store'] / 'train_0_32' / 'cand.npz')
    f1 = np.load(world['store'] / 'train_32_64' / 'feeds.npz')
    c1 = np.load(world['store'] / 'train_32_64' / 'cand.npz')
    assert tr.nf == len(f0['feed_id']) + len(f1['feed_id']) and tr.nc == len(c0['item']) + len(c1['item'])
    i = len(f0['feed_id']) + 3
    b = tr.gather(torch.tensor([2, i]))
    m = int(tr.M_np[i])
    s = int(f1['c_off'][3])
    assert b['cm'][1].sum() == m and (b['tgt'][1, :m].numpy() == c1['tgt'][s : s + m]).all()
    assert (
        np.allclose(b['f'][1, :m].numpy(), c1['f'][s : s + m])
        and (b['ceidx'][1, :m].numpy() == c1['eidx'][s : s + m]).all()
    )
    va = loaded['va']
    cv = np.load(world['store'] / 'val' / 'cand.npz')
    e = va.c_eidx.numpy()
    assert ((e == -1) == (cv['eidx'] == -1)).all() and (
        e[cv['eidx'] >= 0] == cv['eidx'][cv['eidx'] >= 0] + tab.off['val']
    ).all()
    assert (b['ceidx'][0, int(tr.M_np[2]) :] == -1).all() and b['f'][0, int(tr.M_np[2]) :].abs().sum() == 0


def test_epoch_plan_covers_every_feed_once_within_budget(loaded):
    tr = loaded['tr']
    feeds = np.arange(tr.nf)[::2]
    plan = D.epoch_plan(tr.M_np, feeds, 7, max_feeds=64, budget=1024)
    assert sorted(np.concatenate(plan).tolist()) == feeds.tolist()
    for g in plan:
        assert len(g) <= 64 and (-(-tr.M_np[g].max() // 16) * 16) * len(g) <= 1024
    assert [g.tolist() for g in plan] == [g.tolist() for g in D.epoch_plan(tr.M_np, feeds, 7, 64, 1024)]
    assert [g.tolist() for g in plan] != [g.tolist() for g in D.epoch_plan(tr.M_np, feeds, 8, 64, 1024)]


def test_scored_mask_and_ndcg():
    u = np.array([5, 5, 0, 0, 7])
    ts = np.array([10, 20, 1, 2, 3])
    assert D.scored_mask(u, ts).tolist() == [False, True, True, True, True]
    off = np.array([0, 3, 5, 7])
    n = D.ndcg_feeds(np.array([3.0, 2.0, 1.0, 0.0, 1.0, 5.0, 4.0]), np.array([0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0]), off)
    assert np.allclose(n, [1 / np.log2(3), 1.0, 1.0])


def test_zrank_is_tie_aware_and_ignores_padding():
    x = torch.tensor([[[1.0], [1.0], [3.0], [0.0], [9.0]]])
    cm = torch.tensor([[True, True, True, True, False]])
    z, r = zrank(x, cm)
    assert torch.allclose(r[0, :, 0], torch.tensor([0.5, 0.5, 1.0, 0.0, 0.0])) and z[0, 4, 0] == 0
    assert abs(float(z[0, :4, 0].mean())) < 1e-5


def test_x2_branch_is_an_exact_zero_initialised_extension(loaded):
    """Before learning, arbitrary X2 values cannot move either network head; gradients reach the direct path and tower output."""
    b, t, _ = _inputs(loaded, [2, 3], 4)
    torch.manual_seed(11)
    m = Ranker(t['X'].shape[-1], d=32, heads=4, drop=0.0, x2_dim=X2.N_FEATURES)
    m.set_norm(t['X'], b['cm'])
    b0 = dict(b, x2=torch.zeros((*b['cm'].shape, X2.N_FEATURES)))
    b1 = dict(b, x2=torch.randn((*b['cm'].shape, X2.N_FEATURES)))
    m.eval()
    s0, o0 = m(b0, t, torch.ones(len(b['fi'])))
    s1, o1 = m(b1, t, torch.ones(len(b['fi'])))
    assert torch.equal(s0, s1) and torch.equal(o0, o1)
    m.train()
    loss = m(b1, t, torch.ones(len(b['fi'])))[0][b['cm']].sum()
    loss.backward()
    assert m.x2_skip.weight.grad.abs().sum() > 0 and m.x2[-1].weight.grad.abs().sum() > 0


def test_x2_construction_is_rng_neutral_for_paired_runs(loaded):
    _, t, _ = _inputs(loaded, [2, 3], 4)
    torch.manual_seed(4451)
    control = Ranker(t['X'].shape[-1], d=32, heads=4, drop=0.0)
    after_control = torch.random.get_rng_state()
    torch.manual_seed(4451)
    treatment = Ranker(t['X'].shape[-1], d=32, heads=4, drop=0.0, x2_dim=X2.N_FEATURES)
    after_treatment = torch.random.get_rng_state()
    ts = treatment.state_dict()
    for name, value in control.state_dict().items():
        assert torch.equal(value, ts[name]), name
    assert torch.equal(after_control, after_treatment)


def _inputs(loaded, feeds, cid_val=None):
    tr, tab, stats = loaded['tr'], loaded['tab'], loaded['stats']
    fi = torch.tensor(feeds)
    b = tr.gather(fi)
    day = torch.from_numpy(tr.day_np)[fi]
    cid = CL.corpus_of_day(day, fi % 2 == 0) if cid_val is None else torch.full((len(feeds),), cid_val)
    return b, build_inputs(b, tab, stats, cid, stats.item_index(tr)), cid


def test_inputs_do_not_depend_on_the_stored_order_of_candidates(loaded):
    """train feeds are stored in display order, val / test in random order: a permutation of the candidates must permute the inputs"""
    tr, tab, stats = loaded['tr'], loaded['tab'], loaded['stats']
    feeds = [int(np.argmax(tr.M_np >= 50)), 3]
    b, t, cid = _inputs(loaded, feeds, 4)
    M = b['cm'].shape[1]
    g = torch.Generator().manual_seed(1)
    perm = torch.stack([torch.cat([torch.randperm(int(m), generator=g), torch.arange(int(m), M)]) for m in b['M']])
    b2 = dict(b)
    for k in ('cm', 'ci', 'ceidx', 'ccat', 'tgt', 'pos'):
        b2[k] = b[k].gather(1, perm)
    b2['f'] = b['f'].gather(1, perm[..., None].expand(-1, -1, 5))
    t2 = build_inputs(b2, tab, stats, cid, stats.item_index(tr))
    X1 = t['X'].gather(1, perm[..., None].expand(-1, -1, t['X'].shape[-1]))
    bad = [(n, float(d)) for n, d in zip(t['names'], (X1 - t2['X']).abs().amax((0, 1))) if d > 1e-4]
    assert not bad, bad
    assert len(t['names']) == t['X'].shape[-1] and torch.isfinite(t['X']).all()
    assert (t['X'][~b['cm']] == 0).all()


def test_model_is_equivariant_and_independent_of_batch_mates(loaded):
    """scores follow a permutation of the candidates, and a feed scores the same alone and next to a longer feed (padding is inert)"""
    tr, tab, stats = loaded['tr'], loaded['tab'], loaded['stats']
    big, small = int(np.argmax(tr.M_np >= 50)), int(np.argmax(tr.M_np < 20))
    b, t, cid = _inputs(loaded, [big, small], 4)
    torch.manual_seed(0)
    m = Ranker(t['X'].shape[-1], d=32, heads=4).eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.abs().sum() == 0:
                p.normal_(std=0.1)
        m.set_norm(t['X'], b['cm'])
        dom = torch.tensor([0.3, 1.0])
        s, o = m(b, t, dom)
        b1, t1, _ = _inputs(loaded, [small], 4)
        s1, o1 = m(b1, t1, dom[1:])
        n = int(tr.M_np[small])
        assert torch.allclose(s[1, :n], s1[0, :n], atol=2e-4) and torch.allclose(o[1, :n], o1[0, :n], atol=2e-4)
        M = b['cm'].shape[1]
        perm = torch.stack([torch.cat([torch.randperm(int(k)), torch.arange(int(k), M)]) for k in b['M']])
        b2 = dict(b)
        for k in ('cm', 'ci', 'ceidx', 'ccat', 'tgt', 'pos'):
            b2[k] = b[k].gather(1, perm)
        b2['f'] = b['f'].gather(1, perm[..., None].expand(-1, -1, 5))
        t2 = build_inputs(b2, tab, stats, cid, stats.item_index(tr))
        s2, _ = m(b2, t2, dom)
        assert torch.allclose(s.gather(1, perm)[b2['cm']], s2[b2['cm']], atol=3e-4)
        assert torch.isfinite(s[b['cm']]).all()


def test_transition_counts_direction_window_and_targets():
    """T[a, b]: a = older event, b = newer event opened from the feed; same item pairs and events without a vector do not count"""

    class S:
        pass

    s = S()
    s.device = torch.device('cpu')

    s.h_eidx = torch.tensor([10, 11, 12, 12, -1, 13], dtype=torch.int32)
    s.h_typ = torch.tensor([1, 1, 1, 1, 1, 4], dtype=torch.uint8)
    s.h_src = torch.tensor([1, 2, 1, 1, 1, 0], dtype=torch.uint8)
    s.H = torch.tensor([6])
    s.h_off = torch.tensor([0])
    codes = torch.zeros(20, dtype=torch.int16)
    codes[10], codes[11], codes[12], codes[13] = 0, 1, 2, 3
    T, uni = CL.transition_counts(s, codes, np.array([0]), 4, window=2)
    exp = torch.zeros(4, 4, dtype=torch.int32)
    exp[1, 0] += 1
    exp[2, 0] += 1
    exp[3, 2] += 1
    assert (T == exp).all(), T
    assert uni.tolist() == [1, 0, 2, 0]
    P = CL.pmi_matrix(T, 1.0)
    assert P[1, 0] > 0 and P[3, 2] > 0 and torch.isfinite(P).all()


def test_corpora_never_include_the_day_of_the_row(loaded):
    """age rule: a train row reads statistics that end before its own day; val regimes map to the cut-offs of the feature pipeline"""
    day = torch.arange(D.DAY0, D.LAST_DAY + 2)
    for coin in (torch.zeros_like(day, dtype=torch.bool), torch.ones_like(day, dtype=torch.bool)):
        cid = CL.corpus_of_day(day, coin)
        for d, c in zip(day.tolist(), cid.tolist()):
            assert c == 0 or CL.CORPORA[c] < d
    assert CL.corpus_of_day(torch.tensor([D.DAY0 + 2, D.DAY0 + 3]), torch.tensor([True, True])).tolist() == [0, 1]
    assert (
        CL.CORPORA[CL.REGIME['k4']] == D.LAST_DAY - 4
        and CL.CORPORA[CL.REGIME['k7']] == D.LAST_DAY - 7
        and CL.CORPORA[CL.REGIME['fresh']] > D.LAST_DAY
    )
    tr = loaded['tr']
    f = CL.corpus_feeds(tr.user_id, tr.ts, tr.day_np, D.DAY0 + 6)
    assert (tr.day_np[f] <= D.DAY0 + 6).all()
    named = f[tr.user_id[f] != 0]
    assert len(np.unique(tr.user_id[named])) == len(named)
    for i in named[:20]:
        same = (tr.user_id == tr.user_id[i]) & (tr.day_np <= D.DAY0 + 6)
        assert tr.ts[i] == tr.ts[same].max()
    assert set(np.flatnonzero((tr.user_id == 0) & (tr.day_np <= D.DAY0 + 6))) <= set(f.tolist())


def test_exposure_counts_only_the_past(loaded):
    tr, stats = loaded['tr'], loaded['stats']
    idx = stats.item_index(tr).numpy()
    assert (stats.items[idx] == tr.item).all()
    row_day = np.repeat(tr.day_np, tr.M_np)
    it = int(tr.item[0])
    n = int(((tr.item == it) & (row_day <= CL.CORPORA[2])).sum())
    days = np.unique(tr.day_np)
    assert int(stats.expo[2, np.searchsorted(stats.items, it)]) == min(
        round(n * 12.0 / (days <= CL.CORPORA[2]).sum()), 255
    )
    assert stats.expo[0].sum() == 0 and stats.pmi[0].abs().sum() == 0
    va = loaded['va']
    iv = stats.item_index(va).numpy()
    known = np.isin(va.item, stats.items)
    assert (iv[~known] == len(stats.items)).all() and (stats.items[iv[known]] == va.item[known]).all()


def test_newton_schulz_and_muon_step():
    torch.manual_seed(0)
    for shape in ((48, 48), (64, 16), (16, 64)):
        sv = torch.linalg.svdvals(newton_schulz(torch.randn(shape)))
        assert 0.6 < float(sv.min()) and float(sv.max()) < 1.3, (shape, sv.min(), sv.max())
    w = torch.nn.Parameter(torch.randn(8, 8))
    target = torch.randn(8, 8)
    opt = Muon([w], lr=0.5, weight_decay=0.0)
    first = float(((w - target) ** 2).sum().detach())
    w0 = w.detach().clone()
    opt.zero_grad()
    ((w - target) ** 2).sum().backward()
    opt.step()
    sv = torch.linalg.svdvals(w.detach() - w0) / (0.5 * 0.2 * 8**0.5)
    assert 0.6 < float(sv.min()) and float(sv.max()) < 1.3
    for _ in range(60):
        opt.zero_grad()
        ((w - target) ** 2).sum().backward()
        opt.step()
    assert float(((w - target) ** 2).sum().detach()) < 0.2 * first


def test_parameter_split_and_targets():
    m = Ranker(20, d=32, heads=4)
    mu, decay, plain = split_params(m)
    assert sum(p.numel() for p in mu + decay + plain) == sum(p.numel() for p in m.parameters())
    assert (
        all(p.dim() == 2 and min(p.shape) > 1 for p in mu)
        and m.e_cat.weight is not None
        and all(p is not m.e_cat.weight for p in mu)
    )
    assert len(make_optimisers(m, 1e-3)) == 2 and len(make_optimisers(m, 1e-3, muon=False)) == 1
    tgt = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    cm = torch.tensor([[True, True, True, False], [True, True, False, False]])
    y, has = click_target(tgt, cm, torch.tensor([[0.0, 5.0, 0.0, 9.0], [1.0, 2.0, 3.0, 4.0]]), 0.5)
    assert (
        abs(float(y[0].sum()) - 1) < 1e-5 and y[0, 3] < 1e-3 and float(y[1].sum()) == 0 and has.tolist() == [1.0, 0.0]
    )
    assert float(y[0, 1]) > 0.4
    assert torch.allclose(click_target(tgt, cm, None, 0.5)[0][0], torch.tensor([0.5, 0.0, 0.5, 0.0]))
    o = order_target(torch.tensor([[0.0, 10.0, 30.0, -1.0]]), cm[:1])
    assert o[0, 3] == 0 and abs(float(o.sum()) - 1) < 1e-5 and o[0, 0] > o[0, 1] > o[0, 2]
    assert float(listwise(torch.tensor([[9.0, 0.0, 0.0, 50.0]]), torch.tensor([[1.0, 0.0, 0.0, 0.0]]), cm[:1])) < 1e-3
    assert lr_at(0, 1000, 1.0, warm=10)[0] == pytest.approx(0.1) and lr_at(500, 1000, 1.0, warm=10) == (1.0, 1.0)
    assert lr_at(999, 1000, 1.0, warm=10)[0] < 0.06 and lr_at(800, 1000, 1.0, warm=10)[1] == 1.0


def _run(world, *args, one_thread=False):
    cmd = [
        sys.executable,
        '-m',
        'ln.train',
        *args,
        '--store',
        str(world['store']),
        '--data',
        str(world['data']),
        '--assets',
        str(world['assets']),
        '--device',
        'cpu',
    ]
    env = (
        {**os.environ, 'OMP_NUM_THREADS': '1', 'VECLIB_MAXIMUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
        if one_thread
        else None
    )
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


FAST = [
    '--tags',
    'train_0_32,train_32_64',
    '--width',
    '32',
    '--k1',
    '4',
    '--k2',
    '4',
    '--window',
    '3',
    '--max-feeds',
    '32',
    '--budget',
    '1024',
    '--warm',
    '2',
    '--eval-every',
    '6',
    '--ckpt-every',
    '3',
    '--holdout',
    '300000',
]


def test_x2_pipeline_fit_continue_score_and_instrument(world):
    """X2 end to end on the stores: a member is fitted with X2; a control without X2 is continued with a new X2 branch (--init-from,
    own learning rate); scoring writes the three val files, test, the switched-off twins and the hold-out instrument."""
    run, ctl, cont = world['root'] / 'x2run', world['root'] / 'x2ctl', world['root'] / 'x2cont'
    HOLD = [a if a != '300000' else '1500000' for a in FAST]
    out = _run(
        world,
        'fit',
        '--out',
        str(run),
        '--epochs',
        '1',
        '--max-steps',
        '6',
        '--x2',
        '--x2-super-pool',
        '1',
        '--x2-probe',
        '64',
        *HOLD,
    )
    assert 'X2 train' in out and 'X2 val' in out and 'horizon bank' in out and 'FINAL' in out and 'covered' in out
    _run(world, 'score', '--out', str(run), '--regimes', 'fresh,k4,k7', '--dump-x2-adj', '--dump-hold')
    for f in ('val_fresh', 'val_k4', 'val_k7', 'test'):
        on, off = np.load(run / f'{f}.npy'), np.load(run / f'{f}_x2off.npy')
        assert np.isfinite(on).all() and np.isfinite(off).all() and np.abs(on - off).max() > 0
    assert not np.array_equal(np.load(run / 'val_k4.npy'), np.load(run / 'val_k7.npy'))
    h = np.load(run / 'hold_rows.npz')
    n = len(h['target'])
    assert (
        n == int(h['M'].sum()) > 0 and len(h['feed']) == len(h['room_future']) and (h['room_future'] <= 96 * 3600).all()
    )
    for f in ('hold_public', 'hold_private', 'hold_x2off_public', 'hold_x2off_private'):
        assert np.load(run / f'{f}.npy').shape == (n,) and np.isfinite(np.load(run / f'{f}.npy')).all()
    sc = json.loads((run / 'scores.json').read_text())
    assert {
        'hold',
        'hold_public',
        'hold_private',
        'hold_x2off_public',
        'hold_x2off_private',
        'val_fresh',
        'val_k4',
        'val_k7',
    } <= set(sc)

    for pol in ('public', 'private'):
        ev = np.load(run / f'hold_ev_{pol}.npy').astype(float)
        assert (ev >= np.load(run / f'hold_cov_{pol}.npy')).all()
        code_ = np.repeat(np.arange(len(h['M'])), h['M'])
        none = np.repeat(np.bincount(code_, ev, minlength=len(h['M'])) == 0, h['M'])
        d = np.load(run / f'hold_{pol}.npy') - np.load(run / f'hold_x2off_{pol}.npy')
        assert np.abs(d[~none]).max() > 0
        if none.any():
            assert np.abs(d[none]).max() < 1e-4

    _run(world, 'fit', '--out', str(ctl), '--epochs', '1', '--max-steps', '4', *HOLD)
    _run(world, 'score', '--out', str(ctl), '--regimes', 'fresh', '--dump-hold')
    assert np.load(ctl / 'hold_natural.npy').shape == (n,) and np.array_equal(
        np.load(ctl / 'hold_rows.npz')['feed_id'], h['feed_id']
    )
    out = _run(
        world,
        'fit',
        '--out',
        str(cont),
        '--epochs',
        '1',
        '--max-steps',
        '3',
        '--x2',
        '--x2-super-pool',
        '1',
        '--x2-probe',
        '64',
        '--init-from',
        str(ctl / 'final.pt'),
        '--x2-lr-mult',
        '10',
        '--lr',
        '1e-4',
        *[a for a in HOLD if a not in ('--lr', '2e-3')],
    )
    assert 'initialised from' in out and 'x2.0.weight' in out
    a0, a1 = (
        torch.load(ctl / 'final.pt', weights_only=False)['model'],
        torch.load(cont / 'final.pt', weights_only=False)['model'],
    )
    assert a1['x2_skip.weight'].abs().sum() > 0 and a1['x2.2.weight'].abs().sum() > 0
    assert 0 < float((a1['cvec.weight'] - a0['cvec.weight']).abs().max()) < 0.05

    lay, rep = world['root'] / 'x2lay', world['root'] / 'x2rep.json'
    io = ['--store', str(world['store']), '--assets', str(world['assets'])]
    r = subprocess.run(
        [
            sys.executable,
            '-m',
            'ln.x2_layer',
            *io,
            '--out',
            str(lay),
            '--tags',
            'train_0_32,train_32_64',
            '--feeds',
            '300',
            '--rounds',
            '30',
            '--min-leaf',
            '5',
            '--holdout',
            '1500000',
            '--delivery',
            'x2gb',
            '--threads',
            '1',
            '--allow-dup-keys',
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    assert np.array_equal(np.load(lay / 'hold_rows.npz')['feed_id'], h['feed_id'])
    for f in ('hold_layer_public', 'hold_layer_private'):
        assert np.load(lay / f'{f}.npy').shape == (n,)
    for f in ('x2gb_val', 'x2gb_val_k4', 'x2gb_val_k7', 'x2gb_test'):
        assert (lay / f'{f}.parquet').exists()
    assert np.load(lay / 'layer_val_fresh.npy').shape == np.load(run / 'val_fresh.npy').shape
    for extra in (['--x', str(run)], []):
        r = subprocess.run(
            [sys.executable, '-m', 'ln.x2_judge', '--ctl', str(ctl), *extra, '--layer', str(lay), '--out', str(rep)],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
        assert 'hold-out:' in r.stdout and json.loads(rep.read_text())['feeds'] == len(h['feed'])


def test_learning_rate_groups_scale_the_step_not_the_gradient():
    """A multiplier must change the size of the update under Muon and under AdamW (both ignore the scale of the gradient)."""
    torch.manual_seed(0)
    for muon in (True, False):
        steps = []
        for m in (1.0, 10.0):
            torch.manual_seed(1)
            net = torch.nn.Sequential(
                torch.nn.Linear(6, 5), torch.nn.GELU(), torch.nn.Linear(5, 4), torch.nn.Linear(4, 1)
            )
            tower = list(net[2].parameters())
            opts = make_optimisers(net, 1e-3, muon=muon, mult={id(p): m for p in tower} if m != 1 else None)
            assert sum(len(g['params']) for o in opts for g in o.param_groups) == len(list(net.parameters()))
            before = [p.detach().clone() for p in net.parameters()]
            net(torch.randn(16, 6)).pow(2).mean().backward()
            for o in opts:
                for g in o.param_groups:
                    g['lr'] = 1e-3 * g.get('mult', 1.0)
                o.step()
            steps.append([float((p.detach() - b).abs().mean()) for p, b in zip(net.parameters(), before)])
        one, ten = steps
        assert ten[2] == pytest.approx(10 * one[2], rel=0.05) and ten[3] == pytest.approx(10 * one[3], rel=0.05)
        assert ten[0] == pytest.approx(one[0], rel=1e-5) and ten[4] == pytest.approx(one[4], rel=1e-5)

    net = torch.nn.Sequential(torch.nn.Linear(6, 5), torch.nn.Linear(5, 1))
    assert [len(o.param_groups) for o in make_optimisers(net, 1e-3)] == [1, 2]


def test_pipeline_member_teacher_student_finetune(world):
    """the whole chain on synthetic data: click member -> its train scores -> teacher -> student (resumed once) -> scores -> fine-tune"""
    root = world['root']
    m1 = root / 'm1'
    out = _run(world, 'fit', '--out', str(m1), '--epochs', '1', '--max-steps', '6', *FAST)
    assert 'FINAL' in out and 'EVAL step 6' in out and (world['assets'] / 'stats_expo_2.pt').exists()
    _run(world, 'score', '--out', str(m1), '--dump-train', '--regimes', 'fresh,k7')
    ts = np.load(m1 / 'train_scores.npy')
    nc = sum(len(np.load(world['store'] / t / 'cand.npz')['item']) for t in ('train_0_32', 'train_32_64'))
    assert len(ts) == nc and np.isfinite(ts).all()
    res = json.loads((m1 / 'scores.json').read_text())
    assert {'val_fresh', 'val_k7', 'hold'} <= set(res)
    v = np.load(m1 / 'val_fresh.npy')
    cv = np.load(world['store'] / 'val' / 'cand.npz')
    rows = np.load(root / 'rows_val.npz')
    assert (rows['item_id'] == cv['item']).all() and len(v) == len(cv['item']) and np.isfinite(v).all()
    assert (
        len(np.load(m1 / 'test.npy'))
        == len(np.load(world['store'] / 'test' / 'cand.npz')['item'])
        == len(np.load(root / 'rows_test.npz')['feed_id'])
    )
    assert not np.allclose(v, np.load(m1 / 'val_k7.npy'))
    assert not (m1 / 'DONE').exists()
    _run(world, 'teacher', '--members', f'{m1},{m1}', '--out', str(root / 'teacher.npy'))
    assert np.allclose(np.load(root / 'teacher.npy').astype(np.float32), ts.astype(np.float32), atol=1e-2)
    s1 = root / 's1'
    _run(
        world,
        'fit',
        '--out',
        str(s1),
        '--epochs',
        '1',
        '--max-steps',
        '3',
        '--teacher',
        str(root / 'teacher.npy'),
        *FAST,
    )
    out = _run(
        world,
        'fit',
        '--out',
        str(s1),
        '--epochs',
        '1',
        '--max-steps',
        '7',
        '--teacher',
        str(root / 'teacher.npy'),
        *FAST,
    )
    assert 'resumed from step 3' in out and 'FINAL' in out
    _run(world, 'score', '--out', str(s1), '--regimes', 'fresh')
    _run(
        world,
        'ft',
        '--out',
        str(s1),
        '--folds',
        '2',
        '--ft-seeds',
        '1',
        '--ft-epochs',
        '3',
        '--ft-lr',
        '3e-3',
        '--regimes',
        'fresh',
    )
    assert not np.allclose(np.load(s1 / 'ft_val_fresh.npy'), np.load(s1 / 'val_fresh.npy'), atol=1e-3)
    assert not np.allclose(np.load(s1 / 'ft_test.npy'), np.load(s1 / 'test.npy'), atol=1e-3)
    assert np.isfinite(np.load(s1 / 'ft_val_fresh.npy')).all() and len(np.load(s1 / 'ft_test.npy')) == len(
        np.load(world['store'] / 'test' / 'cand.npz')['item']
    )
    out = _run(world, 'fit', '--out', str(root / 'full'), '--epochs', '0.05', *FAST)
    assert 'FINAL' in out and (root / 'full' / 'DONE').exists()

    out = _run(
        world,
        'fit',
        '--out',
        str(root / 'guard'),
        '--epochs',
        '1',
        '--max-steps',
        '12',
        '--guard',
        '-1',
        *[x if x != '6' else '3' for x in FAST],
    )
    import torch as _t

    st = _t.load(root / 'guard' / 'final.pt', map_location='cpu', weights_only=False)
    bh = _t.load(root / 'guard' / 'best_hold.pt', map_location='cpu', weights_only=False)
    assert (
        'GUARD' in out
        and st['picked_step'] == bh['step']
        and all(_t.equal(st['model'][k], bh['state'][k]) for k in bh['state'])
    )
    out = _run(world, 'fit', '--out', str(root / 'fullstats'), '--epochs', '1', '--max-steps', '3', '--full', *FAST)
    assert 'FINAL' in out and 'full statistics: built and saved' in out and 'dense block 97 columns' in out
    _run(world, 'score', '--out', str(root / 'fullstats'), '--regimes', 'fresh,k7', '--no-test')
    assert json.loads((root / 'fullstats' / 'scores.json').read_text())['val_fresh'] > 0
    out = _run(world, 'fit', '--out', str(root / 'nostat'), '--epochs', '1', '--max-steps', '2', '--no-expo', *FAST)
    assert 'FINAL' in out and not list(world['assets'].glob('stats_4x4*'))
    out = _run(world, 'fit', '--out', str(root / 'pmi'), '--epochs', '1', '--max-steps', '2', '--pmi', *FAST)
    assert 'FINAL' in out and (world['assets'] / 'stats_4x4_w3_2.pt').exists()
    _run(world, 'score', '--out', str(root / 'pmi'), '--regimes', 'fresh', '--no-test')


def test_dump_feats_covers_every_row_and_only_statistics_differ_by_regime(world):
    """R43-GB inputs: every val / test row is dumped once, in store order; k4 / k7 change only the exposure columns"""
    out = world['root'] / 'dump'
    cmd = [
        sys.executable,
        '-m',
        'ln.dump_feats',
        '--store',
        str(world['store']),
        '--data',
        str(world['data']),
        '--assets',
        str(world['assets']),
        '--device',
        'cpu',
        '--out',
        str(out),
        '--tags',
        'train_0_32,train_32_64',
    ]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    names = json.loads((out / 'names.json').read_text())
    rows = np.load(out / 'rows_val.npz')
    X = {g: np.load(out / f'X_val_{g}.npy') for g in ('fresh', 'k4', 'k7')}
    assert X['fresh'].shape == (len(rows['feed_id']), len(names)) and np.isfinite(X['fresh']).all()
    assert np.load(out / 'X_test_fresh.npy').shape[0] == len(np.load(out / 'rows_test.npz')['feed_id'])
    diff = [names[j] for j in range(len(names)) if not np.array_equal(X['fresh'][:, j], X['k7'][:, j])]
    assert diff and all(('expo' in n) or ('stats' in n) for n in diff), diff


def test_full_statistics_count_only_days_up_to_the_cut_and_match_brute_force(world):
    """R44-FULL: impressions / clicks / first-last day / history hits / click co-visitation per corpus equal a direct recount, and a train
    row's corpus never contains its own day"""
    from ln.fullstats import COV_K, FullStats

    dev = torch.device('cpu')
    tab = D.Tables(world['data'], ['train', 'val', 'test'], dev)
    tr = D.Split(world['store'], world['tags'].split(','), tab.off['train'], dev, with_hitem=True)
    other = [np.load(world['store'] / p / 'cand.npz')['item'] for p in ('val', 'test')]
    fs = FullStats.build(tr, other, log=lambda *a: None)
    rd, it, tg = np.repeat(tr.day_np, tr.M_np), tr.item, tr.c_tgt.numpy()
    rng = np.random.default_rng(3)
    for cid, cut in CL.CORPORA.items():
        for u in rng.choice(np.unique(it), 6, replace=False):
            j = int(np.searchsorted(fs.items, u))
            m = (it == u) & (rd <= cut)
            assert int(fs.imp[cid, j]) == m.sum() and int(fs.clk[cid, j]) == int(tg[m].sum())
            d = rd[m]
            assert int(fs.last[cid, j]) == (d.max() - D.DAY0 + 1 if len(d) else 0) and int(fs.first[cid, j]) == (
                d.min() - D.DAY0 + 1 if len(d) else 0
            )

    cut = CL.CORPORA[2]
    fe = CL.corpus_feeds(tr.user_id, tr.ts, tr.day_np, cut)
    hi, hoff = tr.h_item.numpy(), np.r_[0, np.cumsum(tr.H_np)]
    ev = np.concatenate([hi[hoff[f] : hoff[f + 1]] for f in fe])
    u = int(np.bincount(ev[np.isin(ev, fs.items)]).argmax())
    j = int(np.searchsorted(fs.items, u))
    assert int(fs.h_all[2, j]) == int((ev == u).sum())

    cut = CL.CORPORA[3]
    pairs = []
    for f in range(tr.nf):
        if tr.day_np[f] > cut:
            continue
        for r in range(tr.c_off_np[f], tr.c_off_np[f + 1]):
            if tg[r] > 0:
                for h in hi[hoff[f] : hoff[f] + min(COV_K, tr.H_np[f])]:
                    if h > 0 and h != it[r]:
                        pairs.append((int(h) << 32) | int(it[r]))
    pairs = np.array(pairs)
    k, n = np.unique(pairs, return_counts=True)
    top = k[np.argmax(n)]
    pos = int(np.searchsorted(fs.pk.numpy(), top))
    assert int(fs.pk[pos]) == top and int(fs.pc[3, pos]) == n.max()

    day = torch.from_numpy(tr.day_np)
    cidr = CL.corpus_of_day(day, torch.ones_like(day, dtype=torch.bool))
    cuts = torch.tensor([0] + [CL.CORPORA[c] for c in (1, 2, 3, 4)])
    assert (cuts[cidr][cidr > 0] < day[cidr > 0]).all()


def test_full_inputs_do_not_depend_on_the_stored_order_of_candidates(world):
    from ln.fullstats import FullStats

    dev = torch.device('cpu')
    tab = D.Tables(world['data'], ['train', 'val', 'test'], dev)
    tr = D.Split(world['store'], world['tags'].split(','), tab.off['train'], dev, with_hitem=True)
    va = D.Split(world['store'], ['val'], tab.off['val'], dev, with_hitem=True)
    fs = FullStats.build(tr, [va.item], log=lambda *a: None)
    fidx = fs.index(va)
    feeds = [int(np.argmax(va.M_np >= 30)), 3]
    b = va.gather(torch.tensor(feeds))
    cid = torch.full((2,), 4)
    t = build_inputs(b, tab, None, cid, None, False, False, fs, fidx)
    M = b['cm'].shape[1]
    g = torch.Generator().manual_seed(2)
    perm = torch.stack([torch.cat([torch.randperm(int(m), generator=g), torch.arange(int(m), M)]) for m in b['M']])
    b2 = dict(b)
    for k in ('cm', 'ci', 'ceidx', 'ccat', 'tgt', 'pos', 'citem'):
        b2[k] = b[k].gather(1, perm)
    b2['f'] = b['f'].gather(1, perm[..., None].expand(-1, -1, 5))
    t2 = build_inputs(b2, tab, None, cid, None, False, False, fs, fidx)
    X1 = t['X'].gather(1, perm[..., None].expand(-1, -1, t['X'].shape[-1]))
    bad = [(n, float(d)) for n, d in zip(t['names'], (X1 - t2['X']).abs().amax((0, 1))) if d > 1e-4]
    assert not bad, bad
    fsn = [n for n in t['names'] if n.startswith('fs_')]
    assert len(fsn) == 15 and torch.isfinite(t['X']).all() and (t['X'][~b['cm']] == 0).all()
    assert (
        float(t['X'][..., t['names'].index('fs_imp')].abs().sum()) > 0
        and float(t['X'][..., t['names'].index('fs_cov_sum')].abs().sum()) > 0
    )
    t0 = build_inputs(b, tab, None, torch.zeros(2, dtype=torch.long), None, False, False, fs, fidx)
    assert float(t0['X'][..., [t0['names'].index(n) for n in fsn]].abs().sum()) == 0


def _weights_summary(path):
    st = torch.load(path, map_location='cpu', weights_only=False)['model']
    return {k: [float(st[k].double().sum()), float(st[k].double().abs().sum())] for k in sorted(st)}, st


def test_default_recipe_is_unchanged_by_new_switches(world):
    """golden reading: a short default fit gives the same weights as before the R52 switches were added (they must all be off by default).
    golden_default.json holds sum and absolute sum of every tensor, taken from a run whose rounded-weights hash ("sha") equalled the hash
    made with the code before the switches.  Up to three attempts: with several threads about one run in ten differs by 1e-8 somewhere
    and Adam turns that into 1e-3 on parameters whose gradient is near zero (seen on head.3.bias) - noise of the platform, not of the code.
    (The independent review also compared the code with its pre-R52 copy over a run that reaches the cooldown: bit-identical.)"""
    import platform

    if (platform.system(), platform.machine()) != ('Darwin', 'arm64'):
        pytest.skip(
            'the golden reading is pinned to the float arithmetic of the laptop (Apple arm64); other platforms round differently'
        )
    gold = json.loads((ROOT / 'ln' / 'tests' / 'golden_default.json').read_text())['tensors']
    bad = None
    for attempt in range(3):
        out = world['root'] / f'golden{attempt}'
        _run(world, 'fit', '--out', str(out), '--epochs', '1', '--max-steps', '5', '--seed', '7', *FAST)
        summ, _ = _weights_summary(out / 'final.pt')
        assert set(gold) == set(summ)
        bad = [k for k, v in gold.items() if not np.allclose(summ[k], v, rtol=1e-4, atol=2e-4)]
        if not bad:
            return
    raise AssertionError(f'default recipe differs from the golden reading in three runs: {bad}')


from ln.model import LAMBDA_FLOOR, feed_corr, lambda_loss
from ln import mkweights as MW


def test_history_skip_hides_the_newest_events(loaded):
    """gather(hskip): the history starts k events later, its length shrinks, a skip longer than the history leaves none"""
    tr = loaded['tr']
    fi = torch.tensor(np.flatnonzero(tr.H_np >= 12)[:6])
    full = tr.gather(fi)
    k = torch.tensor([0, 1, 3, 8, 500, 2])
    cut = tr.gather(fi, k)
    for i in range(6):
        h, kk = int(tr.H_np[fi[i]]), min(int(k[i]), int(tr.H_np[fi[i]]))
        assert int(cut['H'][i]) == h - kk and int(cut['hm'][i].sum()) == h - kk
        for name in ('heidx', 'hcat', 'htyp', 'hsrc'):
            assert torch.equal(cut[name][i, : h - kk], full[name][i, kk:h])
            assert (cut[name][i, h - kk :] == (-1 if name == 'heidx' else 0)).all()
    for name in ('ceidx', 'ccat', 'f', 'tgt', 'cm'):
        assert torch.equal(cut[name], full[name])


def test_dropped_candidates_are_padding_for_everything_downstream(loaded):
    """drop_candidates: the kept candidates' inputs and scores do not depend on what the hidden slots held; feed size = kept count"""
    tr, tab, st = loaded['tr'], loaded['tab'], loaded['stats']
    fi = torch.tensor(np.flatnonzero(tr.M_np >= 12)[:5])
    b = tr.gather(fi)
    g = torch.Generator().manual_seed(3)
    keep = (torch.rand(b['cm'].shape, generator=g) > 0.4) | (b['tgt'] > 0)
    b1 = D.drop_candidates(b, keep)
    b2 = dict(b)
    hid = b['cm'] & ~keep
    b2['f'] = torch.where(hid[..., None], torch.rand(b['f'].shape, generator=g), b['f'])
    b2['ccat'] = torch.where(hid, torch.full_like(b['ccat'], 7), b['ccat'])
    b2['ceidx'] = torch.where(hid, torch.zeros_like(b['ceidx']), b['ceidx'])
    b2 = D.drop_candidates(b2, keep)
    cid = torch.full((len(fi),), 2, dtype=torch.long)
    iidx = st.item_index(tr)
    t1, t2 = (build_inputs(x, tab, st, cid, iidx) for x in (b1, b2))
    assert torch.equal(t1['X'], t2['X']) and (t1['X'][~b1['cm']] == 0).all()
    assert torch.equal(b1['M'], (b['cm'] & keep).sum(1)) and (b1['tgt'].sum(1) == b['tgt'].sum(1)).all()
    j = t1['names'].index('log_m')
    assert torch.allclose(t1['X'][..., j][b1['cm']], torch.log(b1['M'].float())[:, None].expand_as(b1['cm'])[b1['cm']])
    torch.manual_seed(0)
    m = Ranker(t1['X'].shape[-1], 32, 4, 0.0, retr=8).eval()
    p = torch.zeros(len(fi))
    s1, _ = m(b1, t1, p)
    s2, _ = m(b2, t2, p)
    assert torch.allclose(s1[b1['cm']], s2[b1['cm']], atol=1e-5)


def test_user_folds_keep_a_user_together_and_split_anonymous_feeds():
    rng = np.random.default_rng(0)
    user = rng.integers(0, 50, 4000)
    user[rng.random(4000) < 0.2] = 0
    feed = np.arange(4000) + 7
    f = D.user_fold(user, feed, 4)
    assert set(f.tolist()) == {0, 1, 2, 3}
    for u in np.unique(user[user > 0]):
        assert len(set(f[user == u].tolist())) == 1
    assert len(set(f[user == 0].tolist())) == 4
    assert np.array_equal(f[:100], D.user_fold(user[:100], feed[:100], 4))
    assert abs(np.bincount(D.user_fold(np.zeros(40000, int), np.arange(40000), 4)) / 40000 - 0.25).max() < 0.02


def test_chronological_plan_covers_every_feed_once_in_day_order(loaded):
    tr = loaded['tr']
    feeds = np.arange(tr.nf)[::2]
    plan = D.epoch_plan_chrono(tr.M_np, feeds, tr.day_np, 5, 16, 512)
    assert np.array_equal(np.sort(np.concatenate(plan)), feeds)
    days = [set(tr.day_np[b].tolist()) for b in plan]
    assert all(len(d) == 1 for d in days) and [min(d) for d in days] == sorted(min(d) for d in days)
    assert len(plan) == len(D.epoch_plan_chrono(tr.M_np, feeds, tr.day_np, 6, 16, 512))
    for b in plan:
        assert len(b) <= max(1, min(16, 512 // int(-(-tr.M_np[b].max() // 16) * 16)))
    n_days = len(np.unique(tr.day_np[feeds]))
    sizes = np.array([len(b) for b in plan])
    cap = np.array([max(1, min(16, 512 // int(-(-tr.M_np[b].max() // 16) * 16))) for b in plan])
    assert (sizes < cap).sum() <= 2 * n_days


def test_older_corpus_is_never_newer_than_allowed():
    top = torch.tensor([0, 1, 2, 3, 3, 2, 1, 0]).repeat(500)
    c = CL.older_corpus(top, torch.rand(len(top), generator=torch.Generator().manual_seed(1)))
    assert ((c <= top) & ((c >= 1) | (top == 0))).all()
    assert set(c[top == 3].tolist()) == {1, 2, 3} and (c[top == 0] == 0).all()
    assert (CL.older_corpus(top, torch.full((len(top),), 0.999999)) == top).all()


def test_feed_correlation_matches_numpy_and_ignores_padding():
    g = torch.Generator().manual_seed(0)
    s, r = torch.randn(4, 9, generator=g), torch.randn(4, 9, generator=g)
    cm = torch.ones(4, 9, dtype=torch.bool)
    cm[1, 6:] = False
    cm[2, 3:] = False
    r[3] = 2.0
    c = feed_corr(s, r, cm)
    for i in range(3):
        n = int(cm[i].sum())
        assert abs(float(c[i]) - np.corrcoef(s[i, :n].numpy(), r[i, :n].numpy())[0, 1]) < 1e-5
    assert float(c[3]) == 0.0
    s2 = s.clone()
    s2[~cm] = 99.0
    assert torch.allclose(feed_corr(s2, r, cm), c)


def test_lambda_loss_matches_brute_force_and_needs_a_click():
    g = torch.Generator().manual_seed(1)
    s = torch.randn(3, 8, generator=g, requires_grad=True)
    tgt = torch.zeros(3, 8)
    tgt[0, 2] = 1
    tgt[1, 0] = 1
    tgt[1, 5] = 1
    cm = torch.ones(3, 8, dtype=torch.bool)
    cm[1, 6:] = False
    out = lambda_loss(s, tgt, cm)
    assert float(out[2].detach()) == 0.0
    for i in (0, 1):
        sv = s[i].detach().numpy()
        n = int(cm[i].sum())
        y = tgt[i, :n].numpy()
        place = np.array([(sv[:n] > sv[j]).sum() for j in range(n)])
        disc = 1 / np.log2(2 + place)
        idcg = (1 / np.log2(2 + np.arange(int(y.sum())))).sum()
        num = den = 0.0
        for a in np.flatnonzero(y > 0):
            for b in np.flatnonzero(y == 0):
                wgt = (abs(disc[a] - disc[b]) + LAMBDA_FLOOR) / idcg
                num += wgt * np.log1p(np.exp(-(sv[a] - sv[b])))
                den += wgt
        assert abs(float(out[i]) - num / den) < 1e-5
    out.sum().backward()
    assert float(s.grad[0, 2]) < 0 and float(s.grad[1, 0]) < 0 and (s.grad[1, 6:] == 0).all() and (s.grad[2] == 0).all()
    z = torch.zeros(1, 16, requires_grad=True)
    tz = torch.zeros(1, 16)
    tz[0, 3] = 1
    lz = lambda_loss(z, tz, torch.ones(1, 16, dtype=torch.bool))
    lz.sum().backward()
    assert abs(float(lz.detach()) - np.log(2)) < 1e-6 and float(z.grad[0, 3]) < 0 and (z.grad[0, :3] > 0).all()


def test_feed_ndcg_of_the_weight_tool_matches_the_reference_reader():
    rng = np.random.default_rng(0)
    M = rng.integers(3, 30, 500)
    n = int(M.sum())
    off = np.r_[0, np.cumsum(M)]
    tgt = np.zeros(n, np.int8)
    for i in range(500):
        if i % 7:
            tgt[off[i] + rng.integers(0, M[i], rng.integers(1, 3))] = 1
    s = rng.normal(size=n)
    a, b = MW.feed_ndcg(s, tgt, M, chunk=37), D.ndcg_feeds(s, tgt.astype(np.float64), off)
    has = np.add.reduceat(tgt.astype(int), off[:-1]) > 0
    assert np.allclose(a[has], b[has]) and np.isnan(a[~has]).all()
    d = lambda k: 1 / np.log2(k + 2)
    one = MW.feed_ndcg(np.array([1.0, 1, 0, 0]), np.array([1, 1, 0, 0], np.int8), np.array([4]))[0]
    tied = MW.feed_ndcg(np.zeros(6), np.array([0, 1, 0, 0, 1, 0], np.int8), np.array([6]))[0]
    assert abs(one - 1.0) < 1e-12 and abs(tied - (d(4) + d(5)) / (d(0) + d(1))) < 1e-12


def test_pipeline_of_the_diversity_switches(world):
    """every switch runs end to end; the fold runs give an out-of-fold reference that takes each row from a member that did not fit its user"""
    root, store = world['root'], world['store']
    tags = world['tags'].split(',')
    fe = MW.feeds_of(store, tags)
    fold = np.repeat(D.user_fold(fe['user_id'], fe['feed_id'], 2), fe['M'])
    runs, n_fit = [], []
    for k in (0, 1):
        r = root / f'h{k}'
        runs.append(r)
        out = _run(
            world, 'fit', '--out', str(r), '--epochs', '1', '--max-steps', '4', '--user-fold', f'2:{k}:in', *FAST
        )
        n_fit.append(int(out.split('train feeds for fitting ')[1].split(',')[0]))
        n_hold = int(out.split('hold-out ')[1].split(',')[0])
        assert n_fit[-1] <= int((D.user_fold(fe['user_id'], fe['feed_id'], 2) == k).sum())
        _run(world, 'score', '--out', str(r), '--dump-train', '--regimes', 'fresh', '--no-test', '--dump-order')
        assert np.isfinite(np.load(r / 'oval_fresh.npy')).all() and not np.allclose(
            np.load(r / 'oval_fresh.npy'), np.load(r / 'val_fresh.npy')
        )
    assert sum(n_fit) == len(fe['feed_id']) - n_hold
    ref = root / 'ref_oof.npy'
    _run(
        world,
        'teacher',
        '--members',
        ','.join(map(str, runs)),
        '--oof',
        '2:in',
        '--out',
        str(ref),
        '--tags',
        world['tags'],
    )
    R, s0, s1 = (
        np.load(ref).astype(np.float32),
        np.load(runs[0] / 'train_scores.npy').astype(np.float32),
        np.load(runs[1] / 'train_scores.npy').astype(np.float32),
    )
    assert np.allclose(R[fold == 0], s1[fold == 0], atol=1e-2) and np.allclose(R[fold == 1], s0[fold == 1], atol=1e-2)
    bad = subprocess.run(
        [
            sys.executable,
            '-m',
            'ln.train',
            'teacher',
            '--members',
            f'{runs[1]},{runs[0]}',
            '--oof',
            '2:in',
            '--out',
            str(root / 'x.npy'),
            '--store',
            str(store),
            '--tags',
            world['tags'],
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0 and 'expected' in bad.stderr
    wb, wr = root / 'w_boost.npz', root / 'w_rake.npz'
    for mode, f, extra in (('boost', wb, ['--ref', str(ref)]), ('rake', wr, [])):
        r = subprocess.run(
            [
                sys.executable,
                '-m',
                'ln.mkweights',
                mode,
                '--store',
                str(store),
                '--tags',
                world['tags'],
                '--out',
                str(f),
                *extra,
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, r.stderr[-2000:]
        z = np.load(f)
        assert (
            len(z['w']) == len(fe['feed_id'])
            and np.isfinite(z['w']).all()
            and (z['w'] > 0).all()
            and (np.diff(z['feed_id']) > 0).all()
        )
    for name, sw in (
        ('v_pool', ['--only-pool', '--pool-min-m', '5']),
        ('v_days', ['--fit-days', '9:14', '--cool-recent', '3', '--chrono', '--cool', '0.9']),
        ('v_aug', ['--age-aug', '--cold-sim', '0.3', '--cand-drop', '0.3', '--hist-cut', '0.5']),
        ('v_seg', ['--fit-m', '20:1000', '--fit-h', '0:40', '--lam-w', '0.5']),
        ('v_ncl', ['--ncl', '1.0', '--ref', str(ref)]),
        ('v_boost', ['--boost', '1.0', '--ref', str(ref)]),
        ('v_w', ['--feed-w', str(wb)]),
        ('v_nohist', ['--no-hist']),
    ):
        out = _run(world, 'fit', '--out', str(root / name), '--epochs', '1', '--max-steps', '4', *sw, *FAST)
        assert 'FINAL' in out, name
        if name == 'v_w':
            assert 'feed weights' in out and 'matched 520 of 520' in out
        n_fit = int(out.split('train feeds for fitting ')[1].split(',')[0])
        day, ok = D.moscow_day(fe['ts']) - D.DAY0, np.ones(len(fe['M']), bool)
        if name == 'v_days':
            assert (
                n_fit <= int(((day >= 9) & (day <= 14)).sum())
                and n_fit >= int(((day >= 9) & (day <= 14)).sum()) - n_hold
                and 'cooldown' in out
            )
        if name == 'v_seg':
            sel = (fe['M'] >= 20) & (fe['H'] <= 40)
            assert int(sel.sum()) - n_hold <= n_fit <= int(sel.sum())
        if name == 'v_pool':
            assert n_fit == int(out.split('random-order pool ')[1].split(',')[0]) and n_fit < len(fe['M']) // 2
    out = _run(world, 'fit', '--out', str(root / 'v_chr'), '--epochs', '1', '--max-steps', '3', '--chrono', *FAST)
    out = _run(world, 'fit', '--out', str(root / 'v_chr'), '--epochs', '1', '--max-steps', '7', '--chrono', *FAST)
    assert 'resumed from step 3' in out and 'FINAL' in out
    st = torch.load(root / 'v_chr' / 'ckpt.pt', map_location='cpu', weights_only=False)
    assert {'pool', 'rec'} <= set(st['rng'])
    for sw in (
        ['--cold-sim', '0.3', '--full'],
        ['--cold-sim', '0.3', '--no-expo'],
        ['--ncl', '1.0'],
        ['--ncl', '1', '--boost', '1', '--ref', str(ref)],
    ):
        r = subprocess.run(
            [
                sys.executable,
                '-m',
                'ln.train',
                'fit',
                '--out',
                str(root / 'v_bad'),
                '--epochs',
                '1',
                '--max-steps',
                '2',
                *sw,
                *FAST,
                '--store',
                str(world['store']),
                '--data',
                str(world['data']),
                '--assets',
                str(world['assets']),
                '--device',
                'cpu',
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert r.returncode != 0 and 'AssertionError' in r.stderr, sw
    _run(world, 'score', '--out', str(root / 'v_nohist'), '--regimes', 'fresh', '--no-test')
    from ln import train as T

    a = T.args_parser().parse_args(['score', '--out', str(root / 'v_nohist')])
    T.run_args(a)
    assert a.no_hist is True


def test_out_of_fold_reference_takes_only_members_that_did_not_fit_the_user(world, tmp_path):
    """teacher --oof for 3 folds, both forms, with fake members that write 1 / 10 / 100; wrong order, a KD member and K = 1 are refused"""
    store, tags = world['store'], world['tags'].split(',')
    fe = MW.feeds_of(store, tags)
    fold = np.repeat(D.user_fold(fe['user_id'], fe['feed_id'], 3), fe['M'])

    def fake(mode, vals, teacher=''):
        runs = []
        for i, v in enumerate(vals):
            r = tmp_path / f'{mode}{i}{"t" if teacher else ""}'
            r.mkdir(exist_ok=True)
            runs.append(str(r))
            torch.save({'args': {'user_fold': f'3:{i}:{mode}', 'teacher': teacher}}, r / 'final.pt')
            np.save(r / 'train_scores.npy', np.full(len(fold), v, np.float16))
        return runs

    def call(members, oof):
        return subprocess.run(
            [
                sys.executable,
                '-m',
                'ln.train',
                'teacher',
                '--members',
                ','.join(members),
                '--oof',
                oof,
                '--out',
                str(tmp_path / 'o.npy'),
                '--store',
                str(store),
                '--tags',
                world['tags'],
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )

    r_in, r_out = fake('in', (1, 10, 100)), fake('out', (1, 10, 100))
    assert call(r_in, '3:in').returncode == 0
    o = np.load(tmp_path / 'o.npy').astype(np.float64)
    assert np.allclose(o[fold == 0], 55) and np.allclose(o[fold == 1], 50.5) and np.allclose(o[fold == 2], 5.5)
    assert call(r_out, '3:out').returncode == 0
    o = np.load(tmp_path / 'o.npy').astype(np.float64)
    assert np.allclose(o[fold == 0], 1) and np.allclose(o[fold == 1], 10) and np.allclose(o[fold == 2], 100)
    assert (
        call(r_out[::-1], '3:out').returncode != 0
        and call(r_in, '3:out').returncode != 0
        and call(r_in[:1], '1:in').returncode != 0
    )
    assert call(fake('in', (1, 10, 100), teacher='t.npy'), '3:in').returncode != 0


def _compact(b, keys=('ceidx', 'ccat', 'f', 'tgt', 'pos', 'ci', 'cm')):
    """physically move the kept slots to the front and cut the padding to a multiple of 16 (independent path for the drop test)"""
    order = torch.argsort((~b['cm']).long(), dim=1, stable=True)
    Mp = -(-int(b['cm'].sum(1).max()) // 16) * 16
    out = dict(b)
    for k in keys:
        x = b[k]
        out[k] = torch.gather(x, 1, order if x.dim() == 2 else order[..., None].expand_as(x))[:, :Mp]
    return out, order[:, :Mp]


def test_dropping_candidates_equals_removing_them_physically(loaded):
    """(from the independent review) a batch with hidden candidates gives the same inputs, scores and losses as the batch rebuilt without them"""
    tr, tab, st = loaded['tr'], loaded['tab'], loaded['stats']
    fi = torch.tensor(np.flatnonzero(tr.M_np >= 20)[:6])
    b = tr.gather(fi)
    g = torch.Generator().manual_seed(5)
    b1 = D.drop_candidates(b, (torch.rand(b['cm'].shape, generator=g) > 0.5) | (b['tgt'] > 0))
    b2, order = _compact(b1)
    assert b2['cm'].shape[1] < b1['cm'].shape[1]
    cid = torch.full((len(fi),), 2, dtype=torch.long)
    iidx = st.item_index(tr)
    t1, t2 = build_inputs(b1, tab, st, cid, iidx), build_inputs(b2, tab, st, cid, iidx)
    X1 = torch.gather(t1['X'], 1, order[..., None].expand(-1, -1, t1['X'].shape[-1]))
    assert torch.allclose(X1, t2['X'], atol=1e-5)
    torch.manual_seed(0)
    m = Ranker(t1['X'].shape[-1], 32, 4, 0.0, retr=8).eval()
    p = torch.zeros(len(fi))
    (s1, o1), (s2, o2) = m(b1, t1, p), m(b2, t2, p)
    assert torch.allclose(torch.gather(s1, 1, order)[b2['cm']], s2[b2['cm']], atol=1e-4)
    y1, _ = click_target(b1['tgt'], b1['cm'], None, 0.0)
    y2, _ = click_target(b2['tgt'], b2['cm'], None, 0.0)
    r1 = torch.randn(b1['cm'].shape, generator=g)
    r2 = torch.gather(r1, 1, order)
    for a_, b_ in (
        (listwise(s1, y1, b1['cm']), listwise(s2, y2, b2['cm'])),
        (lambda_loss(s1, b1['tgt'], b1['cm']), lambda_loss(s2, b2['tgt'], b2['cm'])),
        (
            listwise(o1, order_target(b1['pos'], b1['cm']), b1['cm']),
            listwise(o2, order_target(b2['pos'], b2['cm']), b2['cm']),
        ),
        (feed_corr(s1, r1 * b1['cm'], b1['cm']), feed_corr(s2, r2 * b2['cm'], b2['cm'])),
    ):
        assert torch.allclose(a_, b_, atol=2e-4)


def test_batch_switches_act_only_in_training_and_respect_their_limits(world):
    """(from the independent review) with every batch switch on: scoring batches are identical to the switches-off world and draw no
    random number; training batches never read a corpus that includes the row's day, keep every click, >= 4 candidates, cut <= 8 events"""
    from ln import train as T

    base = [
        'fit',
        '--out',
        'x',
        '--store',
        str(world['store']),
        '--data',
        str(world['data']),
        '--assets',
        str(world['assets']),
        '--device',
        'cpu',
        '--tags',
        world['tags'],
        '--holdout',
        '300000',
    ]
    w = T.World(
        T.args_parser().parse_args(
            base + ['--age-aug', '--cold-sim', '0.5', '--cand-drop', '0.5', '--hist-cut', '1.0']
        ),
        lambda *x: None,
        need=('train', 'val'),
    )
    w0 = T.World(T.args_parser().parse_args(base), lambda *x: None, need=('train', 'val'))
    for part, feeds in (('train', w.fit_feeds[:40]), ('val', np.arange(40))):
        torch.manual_seed(1)
        before = torch.get_rng_state()
        b, t = w.prep(part, feeds, train_mode=False)
        assert torch.equal(torch.get_rng_state(), before)
        b0, t0 = w0.prep(part, feeds, train_mode=False)
        assert torch.equal(t['X'], t0['X']) and torch.equal(b['cm'], b0['cm']) and torch.equal(b['hm'], b0['hm'])
    tr, cap, orig = w.split['train'], {}, T.build_inputs

    def spy(b, tab, stats, cid, *rest):
        cap['cid'], cap['drop'] = cid.clone(), rest[-1]
        return orig(b, tab, stats, cid, *rest)

    T.build_inputs = spy
    try:
        seen, hidden = set(), []
        for r in range(20):
            feeds = np.random.default_rng(r).choice(w.fit_feeds, 64, replace=False)
            b, t = w.prep('train', feeds, train_mode=True)
            for c, d in zip(cap['cid'].tolist(), tr.day_np[feeds].tolist()):
                assert (c == 0 and d <= CL.CORPORA[1]) or (c > 0 and CL.CORPORA[c] < d)
                seen.add(c)
            fb = tr.gather(torch.from_numpy(feeds))
            assert (b['tgt'].sum(1) == fb['tgt'].sum(1)).all() and (
                b['M'] >= torch.minimum(fb['M'], torch.tensor(4))
            ).all()
            assert ((fb['H'] - b['H']) <= 8).all() and ((b['H'] < fb['H']) | (fb['H'] == 0)).all()
            j = t['names'].index('expo_any')
            assert (t['X'][..., j][cap['drop'] & b['cm']] == 0).all()
            hidden.append(float((cap['drop'] & b['cm']).float().sum() / b['cm'].float().sum()))
        assert seen >= {1, 2, 3} and 0.4 < np.mean(hidden) < 0.6
    finally:
        T.build_inputs = orig


def _accelerator():
    if torch.cuda.is_available():
        return 'cuda'
    if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def test_host_data_gives_the_same_batches_as_data_on_the_device(world):
    """--host-data (L4: tables and stores in host memory) must feed the network exactly what the default world feeds it: the same raw
    fields and the same input block, in training (random switches, same seed) and in scoring.  On a machine with an accelerator the
    two worlds live on different devices (the real case); on a CPU-only machine the check still runs the host-data code path."""
    from ln import train as T

    dev = _accelerator()
    base = [
        'fit',
        '--out',
        'x',
        '--store',
        str(world['store']),
        '--data',
        str(world['data']),
        '--assets',
        str(world['assets']),
        '--device',
        dev,
        '--tags',
        world['tags'],
        '--holdout',
        '300000',
        '--age-aug',
        '--cand-drop',
        '0.3',
        '--hist-cut',
        '0.5',
    ]
    wd = T.World(T.args_parser().parse_args(base), lambda *x: None, need=('train', 'val'))
    wh = T.World(T.args_parser().parse_args(base + ['--host-data']), lambda *x: None, need=('train', 'val'))
    assert (
        wh.tab.E.device.type == 'cpu'
        and wh.split['train'].c_f.device.type == 'cpu'
        and wh.iidx['train'].device.type == torch.device(dev).type
    )
    assert np.array_equal(wd.fit_feeds, wh.fit_feeds)
    for part, feeds, train_mode in (
        ('train', wd.fit_feeds[:48], True),
        ('train', wd.fit_feeds[48:96], False),
        ('val', np.arange(48), False),
    ):
        out = []
        for w in (wd, wh):
            torch.manual_seed(7)
            b, t = w.prep(part, feeds, train_mode=train_mode)
            out.append((b, t))
        (bd, td), (bh, th) = out
        assert th['X'].device.type == torch.device(dev).type
        assert torch.equal(td['X'], th['X']) and torch.equal(td['ce'], th['ce']) and torch.equal(td['he'], th['he'])
        for k in ('cm', 'hm', 'ci', 'tgt', 'M', 'H', 'fi'):
            assert torch.equal(bd[k], bh[k]), (part, train_mode, k)
    a = T.args_parser().parse_args(base + ['--host-data', '--full'])
    with pytest.raises(AssertionError, match='host-data'):
        T.World(a, lambda *x: None, need=('val',))


def test_x2_deliver_arithmetic(tmp_path):
    """x2_deliver: adj = mean over runs of (score - x2off), ln = mean of within-feed z; keys and order kept; duplicates refused."""
    import polars as pl

    rng = np.random.default_rng(5)
    fid = np.repeat(np.array([11, 7, 30], np.int64), [4, 3, 5])
    item = np.arange(len(fid), dtype=np.int64) + 100
    for part, f, it in (('val', fid, item), ('test', fid[:7], item[:7])):
        np.savez(tmp_path / f'rows_{part}.npz', feed_id=f, item_id=it)
    runs = []
    for r in ('a', 'b'):
        d = tmp_path / r
        d.mkdir()
        runs.append(d)
        for stem in ('val_fresh', 'val_k4', 'val_k7', 'test'):
            m = 7 if stem == 'test' else len(fid)
            np.save(d / f'{stem}.npy', rng.normal(size=m).astype(np.float32))
            np.save(d / f'{stem}_x2off.npy', rng.normal(size=m).astype(np.float32))
    out = tmp_path / 'deliv'
    r = subprocess.run(
        [sys.executable, '-m', 'ln.x2_deliver', '--runs', f'{runs[0]},{runs[1]}', '--out', str(out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    for suf, stem in (('val_k4', 'val_k4'), ('test', 'test')):
        on = [np.load(d / f'{stem}.npy').astype(np.float64) for d in runs]
        off = [np.load(d / f'{stem}_x2off.npy').astype(np.float64) for d in runs]
        a = pl.read_parquet(out / f'x2adj_{suf}.parquet')
        g = pl.read_parquet(out / f'x2ln_{suf}.parquet')
        f = fid[: len(on[0])]
        assert a['feed_id'].to_list() == f.tolist() and a['item_id'].to_list() == item[: len(f)].tolist()
        assert np.allclose(a['score'].to_numpy(), np.mean([x - y for x, y in zip(on, off)], 0), atol=1e-6)
        z = []
        for x in on:
            zz = np.empty_like(x)
            for v in np.unique(f):
                m = f == v
                zz[m] = (x[m] - x[m].mean()) / x[m].std()
            z.append(zz)
        assert np.allclose(g['score'].to_numpy(), np.mean(z, 0), atol=1e-5)
    np.savez(tmp_path / 'rows_val.npz', feed_id=fid, item_id=np.where(np.arange(len(fid)) == 1, 100, item))
    r = subprocess.run(
        [sys.executable, '-m', 'ln.x2_deliver', '--runs', f'{runs[0]},{runs[1]}', '--out', str(out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert r.returncode != 0 and 'duplicate' in r.stderr


def test_hist_restore_tool_loader_and_member(world, tmp_path):
    """R65 F10.1: hist_restore fills exactly the history events without a vector whose item has a vector in the own part (first) or in
    train; the loader applies it, refuses a wrong folder; a member fitted with --hist-restore scores with it (read from the checkpoint)."""
    out = tmp_path / 'restore'
    r = subprocess.run(
        [
            sys.executable,
            '-m',
            'ln.hist_restore',
            '--store',
            str(world['store']),
            '--out',
            str(out),
            '--tags',
            world['tags'],
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr[-3000:]
    st = world['store']
    tr_tags = world['tags'].split(',')

    def pairs(tags):
        mp = {}
        for t in tags:
            c = np.load(st / t / 'cand.npz')
            h = np.load(st / t / 'hist.npz')
            hi = np.load(st / t / 'hitem.npy')
            for it, e in list(zip(c['item'], c['eidx'])) + list(zip(hi, h['eidx'])):
                if e >= 0 and it > 0:
                    mp[int(it)] = min(mp.get(int(it), 1 << 40), int(e))
        return mp

    trm = pairs(tr_tags)
    for part, tags in (('train', tr_tags), ('val', ['val']), ('test', ['test'])):
        own = trm if part == 'train' else pairs(tags)
        for t in tags:
            z = np.load(out / f'{t}.npz')
            he = np.load(st / t / 'hist.npz')['eidx']
            hi = np.load(st / t / 'hitem.npy')
            exp = {}
            for k in np.flatnonzero((he < 0) & (hi > 0)):
                it = int(hi[k])
                if it in own:
                    exp[int(k)] = (0, own[it])
                elif part != 'train' and it in trm:
                    exp[int(k)] = (1, trm[it])
            got = {int(p): (int(s), int(l)) for p, s, l in zip(z['pos'], z['src'], z['loc'])}
            assert got == exp and len(got) > 0, t

    off = {'train': 0, 'val': 3000, 'test': 3800}
    e = np.where(
        np.load(st / 'val' / 'hist.npz')['eidx'] >= 0, np.load(st / 'val' / 'hist.npz')['eidx'] + 3000, -1
    ).astype(np.int64)
    e2 = D.apply_restore(e, out / 'val.npz', 3000, off)
    z = np.load(out / 'val.npz')
    assert np.array_equal(np.delete(e2, z['pos']), np.delete(e, z['pos']))
    assert np.array_equal(e2[z['pos']], np.where(z['src'] == 0, 3000, 0) + z['loc'])
    with pytest.raises(AssertionError):
        D.apply_restore(e, tmp_path / 'nowhere' / 'val.npz', 3000, off)
    with pytest.raises(AssertionError):
        D.apply_restore(e2, out / 'val.npz', 3000, off)

    run, plain = world['root'] / 'hrun', world['root'] / 'hplain'
    o1 = _run(world, 'fit', '--out', str(run), '--epochs', '1', '--max-steps', '3', '--hist-restore', str(out), *FAST)
    _run(world, 'fit', '--out', str(plain), '--epochs', '1', '--max-steps', '3', *FAST)
    assert 'FINAL' in o1
    _run(world, 'score', '--out', str(run), '--regimes', 'fresh', '--no-test')
    _run(world, 'score', '--out', str(plain), '--regimes', 'fresh', '--no-test')
    assert torch.load(run / 'final.pt', weights_only=False)['args']['hist_restore'] == str(out)
    assert not np.allclose(np.load(run / 'val_fresh.npy'), np.load(plain / 'val_fresh.npy'))


def test_x2_density_range_flag(world):
    """R65 F3.1: the default range keeps the draws bit for bit; another range draws inside it and scales x2_dens by its own top"""
    from ln.data import Split

    sp = Split(world['store'], world['tags'].split(','), 0, torch.device('cpu'))
    e0 = X2.Engine.build([sp], device='cpu', train=True, super_pool=0.08)
    e1 = X2.Engine.build([sp], device='cpu', train=True, super_pool=0.08, mult=(0.6, 1.6))
    e2 = X2.Engine.build([sp], device='cpu', train=True, super_pool=0.2, mult=(1.5, 4.0))
    fid, ts = sp.feed_id[:200], sp.ts[:200]
    d0, d1, d2 = (e.draw(fid, ts, np.zeros(200, bool), policy='train', epoch=3) for e in (e0, e1, e2))
    assert all(np.array_equal(d0[k], d1[k]) for k in ('thr', 'hor', 'past', 'lmult'))
    assert (d2['lmult'] >= np.log(1.5) - 1e-12).all() and (d2['lmult'] <= np.log(4.0) + 1e-12).all()
    assert np.allclose(d2['thr'], 0.016 * np.exp(d2['lmult']))
    with pytest.raises(AssertionError):
        X2.Engine.build([sp], device='cpu', train=True, super_pool=0.08, mult=(1.5, 4.0))
    rows = sp.rows_of(np.arange(5))
    code = torch.from_numpy(np.repeat(np.arange(5), sp.M_np[:5]))
    dd = e2.draw(fid[:5], ts[:5], np.zeros(5, bool), policy='train', epoch=3)
    x = e2.features(
        torch.from_numpy(sp.item[rows]), sp.c_f[torch.from_numpy(rows)], code, fid[:5], ts[:5], sp.user_id[:5], dd
    )
    assert np.allclose(x[:, X2.FI['x2_dens']].numpy(), np.repeat(dd['lmult'] / np.log(4.0), sp.M_np[:5]), atol=1e-6)


def test_arm_judge_reads_pairs(tmp_path):
    """arm_judge: per-feed NDCG with pessimistic ties equals a direct count; x = ctl gives 0; a better x gives > 0"""
    from ln.arm_judge import feed_ndcg

    rng = np.random.default_rng(3)
    M = rng.integers(2, 9, 300)
    n = int(M.sum())
    t = (rng.random(n) < 0.2).astype(np.int8)
    s = np.round(rng.normal(size=n), 1)
    got = feed_ndcg(s, t, M)
    off = np.r_[0, np.cumsum(M)]
    for i in range(len(M)):
        ss, tt = s[off[i] : off[i + 1]], t[off[i] : off[i + 1]]
        if tt.sum() == 0:
            assert np.isnan(got[i])
            continue
        idx = np.arange(len(ss))
        dcg = sum(
            1
            / np.log2(
                1 + 1 + ((ss > ss[j]) | ((ss == ss[j]) & (tt == 0)) | ((ss == ss[j]) & (tt == 1) & (idx < j))).sum()
            )
            for j in np.flatnonzero(tt)
        )
        idcg = sum(1 / np.log2(k + 2) for k in range(int(tt.sum())))
        assert abs(got[i] - dcg / idcg) < 1e-9
    for d, sc in (('c', s), ('x', s + 3.0 * t)):
        (tmp_path / d).mkdir()
        np.savez(
            tmp_path / d / 'hold_rows.npz',
            feed_id=np.repeat(np.arange(300), M),
            item_id=np.arange(n),
            target=t,
            feed=np.arange(300),
            ts=np.full(300, 1789000000),
            M=M,
            user_id=np.arange(300) % 50,
        )
        np.save(tmp_path / d / 'hold_natural.npy', sc.astype(np.float32))
        (tmp_path / d / 'scores.json').write_text(json.dumps({'val_fresh': 0.39 if d == 'c' else 0.391}))
    r = subprocess.run(
        [
            sys.executable,
            '-m',
            'ln.arm_judge',
            '--ctl',
            str(tmp_path / 'c'),
            '--x',
            str(tmp_path / 'x'),
            '--out',
            str(tmp_path / 'j.json'),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    j = json.loads((tmp_path / 'j.json').read_text())
    assert j['hold_diff'] > 0.1 and abs(j['val_fresh'][2] - 0.001) < 1e-9
