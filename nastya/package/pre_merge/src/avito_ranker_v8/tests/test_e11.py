from __future__ import annotations

import json
import os
import pathlib
import subprocess

import numpy as np
import polars as pl
import pytest
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v7.train import plan_batches
from avito_ranker_v8 import domain, train, xhist
from avito_ranker_v8.crosspop import COUNTS, build as build_crosspop
from avito_ranker_v8.domain import MASS_Q, N_MASS, X_SRC, band_weights, cool_plan, hold_metrics, mass_flags, plan_view
from avito_ranker_v8.e4 import E4Store, augment
from avito_ranker_v8.e5 import N_RAW, FusionRanker

from test_accum_exact import DET, _grads_of_first_step, _max_rel
from test_e10 import COMPLEMENT, E8_TINY
from test_sf import COMMON, _last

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
DATA = dict(domain=True, mass_flags=True)
TRAIN = ('train_0_1', 'train_1_2')
SHRINK11 = [
    '--d',
    '24',
    '--heads',
    '4',
    '--lmax',
    '32',
    '--layers',
    '1',
    '--decoder_layers',
    '1',
    '--jx_layers',
    '2',
    '--metrics',
    '2',
    '--metric_dim',
    '8',
    '--pop_age',
    '2',
    '4',
    '--refine_k',
    '8',
    '--refine_layers',
    '1',
    '--hyper',
    '4',
    '--feature_mixer',
    '2',
    '--group_tokens',
    '24',
    '--hyper_blocks',
    '4',
    '--ens_heads',
    '2',
    '--budget',
    '600',
    '--score_budget',
    '600',
    '--cycles',
    '2',
    '--max_steps',
    '8',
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
    '--amp',
    'off',
    '--gate',
    '0',
]
E11 = [
    '--domain',
    't',
    '--mass_flags',
    '--dom_cdrop',
    '--order_weights',
    't',
    '--holdout',
    't',
    '--cool',
    '0.5',
    '--cool_aux',
    '0.2',
    '--cool_dose',
    '0.5',
]


@pytest.fixture(scope='module')
def tables(env):
    """a detector table for the synthetic train feeds -> dom_t / order_w_t / hold_t in both train stores"""
    build_crosspop(chunk=1)
    rng = np.random.default_rng(5)
    ids = np.concatenate([np.load(C.STORE / t / 'feeds.npz')['feed_id'] for t in TRAIN]).astype(np.int64)
    pc = np.where(rng.random(len(ids)) < 0.4, rng.uniform(0.9, 1.0, len(ids)), rng.uniform(0.0, 0.4, len(ids))).astype(
        np.float32
    )
    table = pl.DataFrame({'feed_id': ids, 'pc': pc, 'p': np.clip(pc + 0.05, 0, 1).astype(np.float32)})
    meta = domain.build(
        't',
        table,
        'pc',
        list(TRAIN),
        order_col='p',
        order_name='t',
        holdout=12,
        hold_min=0.9,
        hold_name='t',
        log=lambda m: None,
    )
    return table, meta


def _fusion(seed=3, **data):
    torch.manual_seed(seed)
    return FusionRanker(
        e4=dict(E4_CFG, **data),
        jx=dict(JX_CFG, **{k: v for k, v in data.items() if k != 'xcand'}),
        domain=bool(data.get('domain')),
    )


def _batch(store, idx):
    b = store.batch(np.asarray(idx), 'cpu')
    b.pop('xc_alt', None)
    return b


def test_mass_flags_mark_the_floor_the_ceiling_and_no_data():
    q = np.array(MASS_Q)
    rows = np.stack([1 / q, 1 - 1 / q, np.zeros(5), np.full(5, 0.5), 1 / q + 2e-3]).astype(np.float16)
    xc = torch.from_numpy(np.concatenate([rows, np.ones((5, 3), np.float16)], axis=1))[None]
    valid = torch.tensor([[True, True, True, True, True]])
    f = mass_flags(xc, valid)[0]
    assert f.shape == (5, N_MASS)
    assert f[0].tolist() == [1] * 5 + [0] * 5 + [0, 0]
    assert f[1].tolist() == [0] * 5 + [1] * 5 + [0, 0]
    assert f[2].tolist() == [0] * 10 + [1, 1]
    assert f[3].sum() == 0 and f[4].sum() == 0
    assert mass_flags(xc, torch.zeros(1, 5, dtype=torch.bool)).abs().sum() == 0


def test_data_inputs_start_as_the_network_without_them(tables):
    st = E4Store(C.STORE / 'train_0_1', 32, crosspop=True, domain='t')
    control, model = _fusion(), _fusion(**DATA)
    a, b = control.state_dict(), model.state_dict()
    assert set(a) < set(b) and all(torch.equal(a[k], b[k]) for k in a)
    new = sorted(set(b) - set(a))
    assert (
        all(float(b[k].abs().sum()) == 0 for k in new)
        and any('dom_w' in k for k in new)
        and any('mass' in k for k in new)
    )
    control.eval()
    model.eval()
    batch = _batch(st, [3, 9, 20, 41])
    assert float(batch['dom'].max()) > 0.5
    with torch.no_grad():
        pa, pb = control.parts(batch), model.parts(batch)
    for key in ('score', 's_e', 's_j', 'gate'):
        torch.testing.assert_close(pb[key], pa[key], atol=0, rtol=0)
    again = FusionRanker.from_cfg({'arch': 'e5', 'e4': model.collab.cfg, 'jx': model.content.cfg, 'domain': True})
    assert set(again.state_dict()) == set(b)


def test_domain_and_flags_reach_both_contours_and_the_gate(tables):
    st = E4Store(C.STORE / 'train_0_1', 32, crosspop=True, domain='t')
    model = _fusion(**DATA).eval()
    batch = _batch(st, [3, 9, 20, 41])
    batch['xc'][:, 0, 4] = 1 / 62
    with torch.no_grad():
        for cond in (model.collab.cond, model.content.cond):
            for p in (cond.dom_u, cond.dom_c, cond.mass):
                p.normal_(std=0.5)
        model.dom_w.normal_(std=0.5)
        model.gate_net[2].weight.normal_(std=0.5)
        low, high = model.parts(dict(batch, dom=torch.zeros(4))), model.parts(dict(batch, dom=torch.ones(4)))
    v = batch['c_valid']
    for key in ('s_e', 's_j', 'gate'):
        assert float((high[key] - low[key])[v].abs().max()) > 1e-4, key
    model.zero_grad()
    model.train()
    p = model.parts(dict(batch, dom=torch.full((4,), 0.7)))
    (p['score'][v].square().mean() + p['s_e'][v].square().mean() + p['s_j'][v].square().mean()).backward()
    for cond in (model.collab.cond, model.content.cond):
        for name in ('dom_u', 'dom_c', 'mass'):
            assert float(getattr(cond, name).grad.abs().sum()) > 0, name
    assert float(model.dom_w.grad.abs().sum()) > 0
    with pytest.raises(ValueError, match='domain='):
        model.parts({k: t for k, t in batch.items() if k != 'dom'})


def test_extra_columns_never_reach_the_content_contour(tables):
    rng = np.random.default_rng(1)
    for t in TRAIN:
        n = len(np.load(C.STORE / t / 'cand.npz')['item'])
        np.save(C.STORE / t / 'xcand_t.npy', rng.normal(size=(n, 3)).astype(np.float16))
    st = E4Store(C.STORE / 'train_0_1', 32, crosspop=True, domain='t', xcand='t')
    control, model = _fusion(**DATA), _fusion(xcand=3, **DATA)
    assert model.content.cond.xcand is None and model.collab.cond.xcand is not None
    shared = control.state_dict()
    assert all(torch.equal(shared[k], model.state_dict()[k]) for k in shared)
    batch = _batch(st, [3, 9, 20, 41])
    model.eval()
    with torch.no_grad():
        model.collab.cond.xcand[2].weight.normal_(std=0.5)
        one = model.parts(batch)
        two = model.parts(dict(batch, xk=batch['xk'] + 1.0))
    v = batch['c_valid']
    torch.testing.assert_close(two['s_j'], one['s_j'], atol=0, rtol=0)
    assert float((two['s_e'] - one['s_e'])[v].abs().max()) > 1e-5
    assert float(batch['xk'][~v].abs().sum()) == 0
    from avito_ranker_v8.joint import JointRanker

    direct = JointRanker(**{k: v for k, v in JX_CFG.items() if k != 'arch'}, domain=True, xcand=3)
    assert direct.cond.xcand is None and 'xcand' not in direct.cfg


def test_trainer_gives_the_extra_columns_to_the_collaborative_contour_only(tables):
    rng = np.random.default_rng(2)
    for t in TRAIN + ('val', 'test'):
        n = len(np.load(C.STORE / t / 'cand.npz')['item'])
        np.save(C.STORE / t / 'xcand_t.npy', rng.normal(size=(n, 3)).astype(np.float16))
    res = train.main(COMMON + E8_TINY + COMPLEMENT + ['--xcand', 't', '--tag', 'e11k', '--score_test'])
    model, cfg = train.load_model('e11k', 'cpu')
    assert not res['skipped_updates'] and cfg['xcand'] == 3 and cfg['xcand_name'] == 't' and cfg['e4']['xcand'] == 3
    assert 'xcand' not in cfg['jx'] and model.content.cond is None and model.collab.cond.xcand is not None
    assert float(model.collab.cond.xcand[2].weight.abs().sum()) > 0
    assert pl.read_parquet(C.art('e5c_e11k_test.parquet'))['score'].is_finite().all()


def test_domain_tables(tables):
    table, meta = tables
    want = dict(zip(table['feed_id'].to_list(), table['pc'].to_list()))
    held = 0
    for t in TRAIN:
        st = E4Store(C.STORE / t, 32, crosspop=True, domain='t', order_w='t')
        np.testing.assert_allclose(st.dom, [want[int(f)] for f in st.feed_id], atol=1e-7)
        np.testing.assert_allclose(st.order_w, np.clip(1 - (st.dom + 0.05), 0, 1), atol=1e-6)
        hold = domain.load_hold(C.STORE / t, 't', st)
        assert (st.dom[hold] >= 0.9).all() and (st.npos[hold] > 0).all() and (st.M[hold] >= 5).all()
        held += int(hold.sum())
        idx = np.array([7, 0, 33])
        np.testing.assert_array_equal(st.batch_np(idx)['dom'], st.dom[idx])
    assert (
        held == 12 == meta['holdout']['feeds']
        and json.loads((C.STORE / 'domain_t.json').read_text())['holdout']['feeds'] == 12
    )
    val = E4Store(C.STORE / 'val', 32, crosspop=True, domain='t', dom_eval=0.8)
    assert set(val.batch_np(np.arange(4))['dom'].tolist()) == {np.float32(0.8)}
    assert 'dom' not in E4Store(C.STORE / 'val', 32, crosspop=True).batch_np(np.arange(4))
    domain.build('t2', table, 'pc', list(TRAIN), holdout=12, hold_min=0.9, hold_name='t2', log=lambda m: None)
    for t in TRAIN:
        np.testing.assert_array_equal(np.load(C.STORE / t / 'hold_t2.npy'), np.load(C.STORE / t / 'hold_t.npy'))
    with pytest.raises(ValueError, match='eligible'):
        domain.build('t3', table, 'pc', list(TRAIN), holdout=10**6, hold_name='t3', log=lambda m: None)
    with pytest.raises(ValueError, match='wrong table'):
        domain.build('t3', table.head(5), 'pc', list(TRAIN), log=lambda m: None)


def test_hold_metrics_and_band_weights():
    m, ref = np.array([5, 5, 5, 200]), np.array([5, 200, 200, 200])
    w = band_weights(m, ref)
    assert abs(w.mean() - 1) < 1e-12 and abs(w[3] / w[0] - 9) < 1e-9
    df = pl.DataFrame(
        {
            'feed_id': [1, 1, 2, 2, 2, 3, 3],
            'score': [2.0, 1.0, 0.1, 0.2, 0.3, 1.0, 0.0],
            'target': [1, 0, 1, 0, 0, 0, 0],
        }
    )
    out = hold_metrics([df], np.array([2, 2, 3]))
    assert out['hold_feeds'] == 2 and abs(out['hold'] - (1 + 0.5) / 2) < 1e-5 and 'hold_w' in out
    assert hold_metrics([]) == {'hold': None, 'hold_feeds': 0}


def test_test_domain_feeds_keep_full_lists(tables):
    st = E4Store(C.STORE / 'train_0_1', 32, crosspop=True, domain='t')
    idx = np.arange(24)

    def run(keep):
        b = _batch(st, idx)
        augment(b, 0.9, 0.3, torch.Generator().manual_seed(11), keep)
        return b

    plain, zero = run(None), run(torch.zeros(len(idx)))
    assert torch.equal(plain['c_valid'], zero['c_valid']) and torch.equal(plain['xc'], zero['xc'])
    full = run(torch.ones(len(idx)))
    assert torch.equal(full['c_valid'], _batch(st, idx)['c_valid']) and torch.equal(full['xc'], plain['xc'])
    assert int(plain['c_valid'].sum()) < int(full['c_valid'].sum())
    half = run(torch.full((len(idx),), 0.5))
    assert int(plain['c_valid'].sum()) < int(half['c_valid'].sum()) <= int(full['c_valid'].sum())


def test_cool_plan_replaces_only_cooldown_steps_with_test_domain_batches(tables):
    stores = [E4Store(C.STORE / t, 32, crosspop=True, domain='t') for t in TRAIN]
    holds = [domain.load_hold(C.STORE / t, 't', st) for t, st in zip(TRAIN, stores)]
    rng = np.random.default_rng(0)
    plan = [(i, bb, ep) for ep in range(2) for i, st in enumerate(stores) for bb in plan_batches(st, 600, rng, max_b=8)]
    first, new, n = cool_plan(plan, stores, holds, 0.5, 0.5, 0.5, 600, 8, 7, plan_batches)
    assert first == len(plan) - round(len(plan) * 0.5) + 1 and len(new) == len(plan) and 0 < n < len(plan) - first + 1
    changed = [s for s in range(len(plan)) if new[s] is not plan[s]]
    assert len(changed) == n and min(changed) >= first - 1
    for s in changed:
        i, bb, ep = new[s]
        assert (stores[i].dom[bb] >= 0.5).all() and not holds[i][bb].any() and ep == plan[-1][2]
    again = cool_plan(plan, stores, holds, 0.5, 0.5, 0.5, 600, 8, 7, plan_batches)
    assert again[0] == first and all(x[0] == y[0] and np.array_equal(x[1], y[1]) for x, y in zip(again[1], new))
    assert cool_plan(plan, stores, holds, 0.5, 0.0, 0.5, 600, 8, 7, plan_batches)[1] is plan
    with pytest.raises(ValueError, match='nothing to draw'):
        cool_plan(plan, stores, holds, 0.5, 0.5, 1.5, 600, 8, 7, plan_batches)


def test_e11_trains_resumes_and_exports(tables, capsys, monkeypatch):
    trained, order_w = [], []
    real_batch = E4Store.batch_np

    def spy(self, idx, epoch=None, **kw):
        if epoch is not None and self.is_train:
            trained.append((self.feed_id[np.asarray(idx)].copy(), self.dom[np.asarray(idx)].copy()))
        return real_batch(self, idx, **({} if epoch is None else {'epoch': epoch}), **kw)

    monkeypatch.setattr(E4Store, 'batch_np', spy)
    real_accum = train.accum_step
    monkeypatch.setattr(train, 'accum_step', lambda *a, **k: (order_w.append(None), real_accum(*a, **k))[1])
    args = COMMON + E8_TINY + COMPLEMENT + E11 + ['--accum', '2', '--score_test']
    res = train.main(args + ['--tag', 'e11t'])
    out = capsys.readouterr().out
    assert (
        'E11 data recipe (I616): domain t' in out
        and 'cool-down from step 5 of 8' in out
        and 'holdout t: 12 train feeds' in out
    )
    assert not res['skipped_updates'] and len(order_w) == 8
    held = np.concatenate(
        [np.load(C.STORE / t / 'feeds.npz')['feed_id'][np.load(C.STORE / t / 'hold_t.npy')] for t in TRAIN]
    )
    seen = np.concatenate([f for f, _ in trained])
    assert len(seen) and not np.isin(seen, held).any()
    assert any((d >= 0.5).all() for _, d in trained[len(trained) // 2 :])
    for pre in ('e5', 'e5c', 'e5j'):
        for split in ('val', 'test'):
            df = pl.read_parquet(C.art(f'{pre}_e11t_{split}.parquet'))
            assert df.height > 0 and df['score'].is_finite().all()
        hold = pl.read_parquet(C.art(f'{pre}_e11t_hold.parquet'))
        assert set(hold['feed_id'].unique().to_list()) == set(held.tolist()) and hold['score'].is_finite().all()
        assert res[f'hold_{pre}']['hold_feeds'] == 12 and 0 < res[f'hold_{pre}']['hold'] <= 1
    assert all('ema_hold' in c for c in res['cycles'].values())
    cfg = torch.load(C.art('model_e11t.pt'), map_location='cpu', weights_only=False)['cfg']
    assert (
        cfg['domain']
        and cfg['dom_eval'] == 1.0
        and cfg['e4']['mass_flags']
        and cfg['jx']['domain']
        and 'xcand' not in cfg['jx']
    )

    before = pl.read_parquet(C.art('e5_e11t_val.parquet'))
    train.main(['--predict_e4', 'e11t', '--device', 'cpu', '--workers', '1', '--score_budget', '600'])
    np.testing.assert_allclose(
        pl.read_parquet(C.art('e5_e11t_val.parquet'))['score'].to_numpy(), before['score'].to_numpy(), atol=1e-5
    )

    train.main(
        ['--predict_e4', 'e11t', '--predict_dom', '0', '--device', 'cpu', '--workers', '1', '--score_budget', '600']
    )
    np.testing.assert_allclose(
        pl.read_parquet(C.art('e5_e11t_val.parquet'))['score'].to_numpy(), before['score'].to_numpy(), atol=1e-5
    )
    as_prod = pl.read_parquet(C.art('e5_e11t_d000_val.parquet'))
    assert (
        as_prod.height == before.height
        and float(np.abs(as_prod['score'].to_numpy() - before['score'].to_numpy()).max()) > 1e-6
    )

    train.main(args + ['--tag', 'e11r', '--stop_at', '4'])
    train.main(args + ['--tag', 'e11r', '--resume'])
    a, b = (
        torch.load(C.art(f'model_{t}.pt'), map_location='cpu', weights_only=False)['state'] for t in ('e11t', 'e11r')
    )
    for k in a:
        torch.testing.assert_close(b[k], a[k], atol=1e-5, rtol=1e-4)


def test_cooldown_lowers_the_order_weight_only_in_its_window(tables):
    base = COMMON + E8_TINY + COMPLEMENT + ['--domain', 't', '--cool_dose', '0']

    def run(tag, extra):
        train.main(base + extra + ['--tag', tag, '--stop_at', '4'])
        mid = torch.load(C.art(f'ckpt_{tag}.pt'), map_location='cpu', weights_only=False)['model']
        train.main(base + extra + ['--tag', tag, '--resume'])
        return mid, torch.load(C.art(f'model_{tag}.pt'), map_location='cpu', weights_only=False)['state']

    (m0, f0), (m1, f1), (m2, f2) = (
        run('cw0', []),
        run('cw1', ['--cool', '0.5', '--cool_aux', '1.0']),
        run('cw2', ['--cool', '0.5']),
    )
    same = lambda a, b: all(torch.equal(a[k], b[k]) for k in a)
    assert same(m0, m1) and same(f0, f1)
    assert same(m0, m2) and not same(f0, f2)


def test_holdout_feeds_are_read_with_the_domain_of_the_test(tables):
    st = E4Store(C.STORE / 'train_0_1', 32, crosspop=True, domain='t')
    model = _fusion(**DATA).eval()
    with torch.no_grad():
        for cond in (model.collab.cond, model.content.cond):
            cond.dom_c.normal_(std=0.5)
            cond.dom_u.normal_(std=0.5)
    feeds = np.flatnonzero(st.dom < 0.4)[:6]
    own = train.score_feeds(model, st, feeds, 'cpu', 'off', 1, 600)
    forced = train.score_feeds(model, st, feeds, 'cpu', 'off', 1, 600, dom=1.0)
    assert float(np.abs(own['score'].to_numpy() - forced['score'].to_numpy()).max()) > 1e-4
    batch = _batch(st, np.sort(feeds))
    with torch.no_grad():
        want = model(dict(batch, dom=torch.ones(len(feeds))))
    got = forced['score'].to_numpy()
    np.testing.assert_allclose(got, want[batch['c_valid']].numpy(), atol=2e-4, rtol=2e-4)


def test_e11_starts_as_e10_and_the_recipe_changes_the_training(tables):
    """same seed: the E11 network before its first step IS the E10 network; after four steps the weights differ"""
    base = COMMON + E8_TINY + COMPLEMENT
    train.main(base + ['--tag', 'p10', '--stop_at', '4'])
    train.main(base + E11 + ['--tag', 'p11', '--stop_at', '4'])
    a, b = (torch.load(C.art(f'ckpt_{t}.pt'), map_location='cpu', weights_only=False)['model'] for t in ('p10', 'p11'))
    assert set(a) < set(b)
    assert any(not torch.equal(a[k], b[k]) for k in a)
    assert any(float(b[k].abs().sum()) > 0 for k in set(b) - set(a))


def test_exact_accumulation_with_the_data_recipe(tables, monkeypatch):
    flags = [f for f in E11 if f not in ('--dom_cdrop',)] + ['--cdrop', '0']
    whole = _grads_of_first_step(monkeypatch, 'e11a1', flags + ['--accum', '1'])
    chunked = _grads_of_first_step(monkeypatch, 'e11a3', flags + ['--accum', '3'])
    assert _max_rel(whole, chunked) < 1e-5


@pytest.mark.parametrize(
    'bad',
    [
        ['--dom_cdrop'],
        ['--cool', '0.2'],
        ['--domain', 't', '--duo', '--pos_dropout', '1'],
        ['--holdout', 't', '--user_half', '0'],
        ['--domain', 't', '--domain_eval', '1.5'],
        ['--xhist', 't', '--xlen', '0'],
        ['--predict_dom', '0'],
    ],
)
def test_cli_rejects(tables, bad):
    with pytest.raises(SystemExit):
        train.main(COMMON + ['--tag', 'bad'] + bad)


@pytest.fixture(scope='module')
def recovered(tables):
    return xhist.build('t', list(TRAIN) + ['val', 'test'], xlen=6, k_feeds=3, log=lambda m: None)


def _reference(split, feed_id, raw_train, raw_own, xlen, k):
    """brute force: the K nearest strictly earlier train feeds of the user, nearest first; newest first inside a feed"""
    me = raw_own.filter(pl.col('feed_id') == feed_id).row(0, named=True)
    if me['user_id'] <= 0:
        return []
    earlier = raw_train.filter((pl.col('user_id') == me['user_id']) & (pl.col('timestamp') < me['timestamp']))
    earlier = earlier.sort(['timestamp', 'feed_id'], descending=True).head(k)
    own, out, seen = set(me['history__item_id']), [], set()
    for row in earlier.iter_rows(named=True):
        for item, e, c, t in zip(
            row['history__item_id'],
            row['history__item_id__embedding_idx'],
            row['history__category_id'],
            row['history__event_type'],
        ):
            if e >= 0 and item not in own and item not in seen:
                seen.add(item)
                out.append((e, c, t))
    return out[:xlen]


def test_recovered_history_matches_the_brute_force(recovered):
    raw_train = pl.concat([pl.read_parquet(f) for f in C.impression_files('train')])
    total = 0
    for s in list(TRAIN) + ['val', 'test']:
        split = 'train' if s.startswith('train') else s
        raw_own = raw_train if split == 'train' else pl.concat([pl.read_parquet(f) for f in C.impression_files(split)])
        x = np.load(C.STORE / s / f'xhist_t.npz')
        feeds = np.load(C.STORE / s / 'feeds.npz')['feed_id']
        assert x['x_off'].shape == (len(feeds) + 1,)
        for i, f in enumerate(feeds):
            want = _reference(split, int(f), raw_train, raw_own, 6, 3)
            got = list(zip(*(x[k][x['x_off'][i] : x['x_off'][i + 1]].tolist() for k in ('eidx', 'cat', 'typ'))))
            assert got == want, (s, int(f))
            total += len(got)
    assert total > 50 and recovered['val']['covered'] > 0


def test_store_appends_recovered_events_and_scores_do_not_depend_on_the_batch(recovered):
    st = E4Store(C.STORE / 'val', 32, crosspop=True, domain='t', xhist='t', xlen=6)
    plain = E4Store(C.STORE / 'val', 32, crosspop=True, domain='t')
    idx = np.argsort(-st.X)[:6]
    assert st.X[idx[0]] > 0
    got, base = st.batch_np(idx), plain.batch_np(idx)
    L, X, Lm = st.L[idx], st.X[idx], base['h_any'].shape[1]
    np.testing.assert_array_equal(got['h_any'].sum(1), L + X)
    for r in range(len(idx)):
        np.testing.assert_array_equal(got['h_emb'][r, : L[r]], base['h_emb'][r, : L[r]])
        sl = slice(st.x_off[idx[r]], st.x_off[idx[r]] + X[r])
        np.testing.assert_array_equal(got['h_emb'][r, L[r] : L[r] + X[r]], st.x_emb[st.x_eidx[sl]])
        assert (got['h_src'][r, L[r] : L[r] + X[r]] == X_SRC).all() and got['h_x'][r, L[r] : L[r] + X[r]].all()
        np.testing.assert_array_equal(got['h_pos'][r, L[r] : L[r] + X[r]], 32 + np.arange(X[r]))
        assert not got['h_x'][r, : L[r]].any() and (got['h_pos'][r, : L[r]] == np.arange(L[r])).all()
    view = plan_view(st)
    np.testing.assert_array_equal(view.L, st.L + st.X)
    assert plan_view(plain) is plain
    model = _fusion(xhist=6, **DATA).eval()
    with torch.no_grad():
        for cond in (model.collab.cond, model.content.cond):
            cond.x_rec.normal_(std=0.5)
            cond.x_tok.normal_(std=0.5)
        together = model(_batch(st, idx))
        for r, f in enumerate(idx):
            alone = model(_batch(st, [f]))
            torch.testing.assert_close(alone[0, : st.M[f]], together[r, : st.M[f]], atol=2e-4, rtol=2e-4)
        without = model(_batch(plain, idx))
    assert float((together - without)[_batch(st, idx)['c_valid']].abs().max()) > 1e-4


def test_trainer_runs_with_recovered_history(recovered, capsys):
    res = train.main(
        COMMON
        + E8_TINY
        + COMPLEMENT
        + ['--domain', 't', '--mass_flags', '--xhist', 't', '--xlen', '6', '--tag', 'e11x', '--score_test']
    )
    assert 'xhist t (<= 6)' in capsys.readouterr().out and not res['skipped_updates']
    cfg = torch.load(C.art('model_e11x.pt'), map_location='cpu', weights_only=False)['cfg']
    assert cfg['xhist'] == 6 and cfg['xhist_name'] == 't' and cfg['jx']['xhist'] == 6
    assert pl.read_parquet(C.art('e5j_e11x_test.parquet'))['score'].is_finite().all()


def _recipe(arm: str, tmp_path, **env_vars) -> list[str]:
    stub, out = tmp_path / f'py_{arm}.sh', tmp_path / f'argv_{arm}.txt'
    stub.write_text(f'#!/bin/sh\nprintf \'%s\\n\' "$@" > {out}\n')
    stub.chmod(0o755)
    script = pathlib.Path(__file__).resolve().parents[1] / 'scripts' / 'run_e4.sh'
    inherited = {
        k: v for k, v in os.environ.items() if not k.startswith(('SF_', 'KD_', 'E7V2_', 'AA_', 'DU_', 'E10_', 'E11_'))
    }
    env = dict(
        inherited, PYTHON=str(stub), E4_TRAIN_STORES='train_0_1 train_1_2', **{k: str(v) for k, v in env_vars.items()}
    )
    subprocess.run(['bash', str(script), arm, '82'], check=True, env=env)
    argv = out.read_text().splitlines()
    assert argv[:2] == ['-m', 'avito_ranker_v8.train']
    return argv[2:]


def test_run_e4_e11_is_e10_plus_the_data_recipe(recovered, tmp_path):
    e10, e11 = _recipe('e10', tmp_path), _recipe('e11', tmp_path)
    extra = [
        '--accum',
        '1',
        '--domain',
        'pc',
        '--domain_eval',
        '1.0',
        '--order_weights',
        'det1',
        '--mass_flags',
        '--dom_cdrop',
        '--holdout',
        'h30',
        '--cool',
        '0.2',
        '--cool_aux',
        '0.2',
        '--cool_dose',
        '0.02',
    ]
    swap = lambda argv: [x.replace('e10_s82', 'ARM').replace('e11_s82', 'ARM') for x in argv]
    assert swap(e11) == swap(e10) + extra
    argv = _recipe(
        'e11', tmp_path, E11_DOM='t', E11_OW='t', E11_HOLD='t', E11_ACCUM=2, E11_XHIST='t', E11_XLEN=6, E11_COOL=0.5
    )
    assert _last(argv, '--xhist') == 't' and _last(argv, '--xlen') == '6' and _last(argv, '--accum') == '2'
    from avito_ranker_v8 import agepop

    agepop.build(ages=(2, 4), ks=(0, 4, 7), chunk=1)
    argv[argv.index('--tag') + 1] = 'e11arm'
    res = train.main(argv + SHRINK11)
    for prefix in ('e5', 'e5c', 'e5j'):
        for split in ('val', 'test', 'val_k4', 'val_k7', 'hold'):
            assert pl.read_parquet(C.art(f'{prefix}_e11arm_{split}.parquet'))['score'].is_finite().all(), (
                prefix,
                split,
            )
    assert not res['skipped_updates'] and res['hold_e5']['hold_feeds'] == 12
