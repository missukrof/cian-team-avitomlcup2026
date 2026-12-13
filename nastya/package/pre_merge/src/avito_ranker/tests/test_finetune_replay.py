import copy
import json

import numpy as np
import polars as pl
import pytest
import torch
from click.testing import CliRunner

from avito_ranker.nn.extra import load_store
from avito_ranker.nn.finetune import finetune, replay_loss, split_feeds
from avito_ranker.nn.histories import HistoryStore
from avito_ranker.nn.numeric import num_emb_hparams
from avito_ranker.nn.production import production_order_loss
from avito_ranker.nn.ranker import FeedBatcher, HistoryFeedRanker, listwise_loss, load_ranker_checkpoint, train_ranker
from avito_ranker.nn.replay import _npz_memmap, load_hist_feeds, load_store_feeds, npz_rows, replay_sample
from tests.test_finetune import _shifted_val
from tests.test_nn_ranker import _toy_store
from tests.test_nn_stage_b import _toy_hist
from tests.test_numeric import _cli_setup

CPU = torch.device('cpu')
POS = {'pos_dropout': 0.3, 'aux_weight': 0.5, 'aux_depth': 30}
TRAIN_DAYS = np.arange(20708, 20716)


def _model(n_num=2, seed=0, **kw):
    torch.manual_seed(seed)
    return HistoryFeedRanker(n_num, d=16, hidden=(32,), dropout=0.1, n_layers=1, n_heads=2, max_hist=6, **kw)


def _train_store(n_feeds=96, seed=7):
    s = _toy_store(n_feeds, seed=seed)
    s.day = TRAIN_DAYS[np.arange(n_feeds) % len(TRAIN_DAYS)].astype(np.int16)
    return s


class _Spy:
    def __init__(self, batcher, model, name='val', trace=None):
        self.b, self.model, self.calls, self.name, self.trace = batcher, model, [], name, trace

    def __getattr__(self, name):
        return getattr(self.b, name)

    def batch(self, feeds, **kw):
        self.calls.append((self.model.training, np.array(feeds), dict(kw)))
        if self.trace is not None and self.model.training:
            self.trace.append(self.name)
        return self.b.batch(feeds, **kw)

    def trained(self):
        return [(f, kw) for training, f, kw in self.calls if training]


def _original_loop(model, store, hist, train_feeds, fills, epochs, lr, weight_decay, batch_feeds, pos_mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    b = FeedBatcher(store, CPU, hist, None)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    epoch_losses = []
    for _ in range(epochs):
        model.train()
        order = rng.permutation(train_feeds)
        losses = []
        for i in range(0, len(order), batch_feeds):
            feeds = order[i : i + batch_feeds]
            t = b.batch(feeds, pos_rng=rng) if pos_mode == 'perm' else b.batch(feeds, pos_fill=float(rng.choice(fills)))
            loss = listwise_loss(model.score(t).float(), t['target'], t['valid'])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        epoch_losses.append(round(float(np.mean(losses)), 4))
    model.eval()
    return epoch_losses


@pytest.mark.parametrize('pos_mode', ['fill-batch', 'perm'])
def test_defaults_are_the_loop_as_it_was_bit_for_bit(pos_mode):
    val = _shifted_val(90, seed=3)
    vh = _toy_hist(val, L=6, signal=False)
    tr, held = split_feeds(val.day, 20720, 'val-a')
    base = _model()
    ref, new = copy.deepcopy(base), copy.deepcopy(base)
    want = _original_loop(
        ref,
        val,
        vh,
        tr,
        [0.0, 0.25, 0.5],
        epochs=3,
        lr=1e-3,
        weight_decay=0.01,
        batch_feeds=8,
        pos_mode=pos_mode,
        seed=5,
    )
    res = finetune(
        new,
        val,
        vh,
        tr,
        held,
        [0.0, 0.25, 0.5],
        CPU,
        epochs=3,
        lr=1e-3,
        batch_feeds=8,
        pos_mode=pos_mode,
        seed=5,
        log=lambda *_: None,
    )
    assert [e['loss'] for e in res.epochs] == want and all(
        set(e) == {'epoch', 'loss', 'seconds', 'heldout', 'delta', 'delta_se'} for e in res.epochs
    )
    for (k, a), b in zip(ref.state_dict().items(), new.state_dict().values()):
        assert torch.equal(a, b), k
    assert any(not torch.equal(a, b) for a, b in zip(base.state_dict().values(), new.state_dict().values()))


def _replay_case(seed=0):
    val = _shifted_val(96, seed=3)
    vh = _toy_hist(val, L=6, signal=False)
    train = _train_store()
    th = _toy_hist(train, L=6, signal=False)
    tr, held = split_feeds(val.day, 20720, 'val-a')
    model = _model(pos_mode='tower', aux_head=True)
    r_idx, days, pool = replay_sample(train.day, 20, 2, seed)
    return val, vh, train, th, tr, held, model, r_idx, days, pool


def test_replay_mixes_train_batches_in_and_never_trains_on_the_held_out_half():
    val, vh, train, th, tr, held, model, r_idx, days, _ = _replay_case()
    start = copy.deepcopy(model.state_dict())
    plain_model = copy.deepcopy(model)
    trace = []
    vb, rb = (
        _Spy(FeedBatcher(val, CPU, vh), model, 'val', trace),
        _Spy(FeedBatcher(train, CPU, th), model, 'train', trace),
    )
    res = finetune(
        model,
        val,
        vh,
        tr,
        held,
        [0.0, 0.5],
        CPU,
        epochs=2,
        lr=1e-3,
        batch_feeds=8,
        seed=1,
        batcher=vb,
        log=lambda *_: None,
        replay={'batcher': rb, 'feeds': r_idx, 'position': POS},
        warmup_share=0.1,
    )
    val_trained = np.concatenate([f for f, _ in vb.trained()])
    assert set(val_trained.tolist()) == set(tr.tolist()) and not set(val_trained.tolist()) & set(held.tolist())
    assert np.array_equal(np.bincount(val_trained, minlength=val.n_feeds)[tr], np.full(len(tr), 2))
    assert all('pos_fill' in kw for _, kw in vb.trained())
    scored = np.concatenate([f for training, f, _ in vb.calls if not training])
    assert set(scored.tolist()) == set(held.tolist())

    assert all(training and not kw for training, _, kw in rb.calls)
    rep = np.concatenate([f for _, f, _ in rb.calls])
    assert np.array_equal(np.bincount(rep, minlength=train.n_feeds)[r_idx], np.full(len(r_idx), 2)) and set(
        rep.tolist()
    ) == set(r_idx.tolist())
    assert set(train.day[rep].tolist()) == set(days) == {20714, 20715}
    assert [e['replay_batches'] for e in res.epochs] == [3, 3] and all(e['replay_loss'] > 0 for e in res.epochs)
    assert any(not torch.equal(a, b) for a, b in zip(start.values(), model.state_dict().values()))

    pb = _Spy(FeedBatcher(val, CPU, vh), plain_model)
    finetune(
        plain_model,
        val,
        vh,
        tr,
        held,
        [0.0, 0.5],
        CPU,
        epochs=2,
        lr=1e-3,
        batch_feeds=8,
        seed=1,
        batcher=pb,
        log=lambda *_: None,
    )
    assert len(pb.trained()) == len(vb.trained()) == 12
    for (f1, k1), (f2, k2) in zip(pb.trained(), vb.trained()):
        assert np.array_equal(f1, f2) and k1 == k2

    assert len(trace) == 18 and all(sorted(trace[i : i + 9]) == ['train'] * 3 + ['val'] * 6 for i in (0, 9))
    assert trace[:9] != ['val'] * 6 + ['train'] * 3 and trace[:9] != trace[9:]


def test_zero_learning_rate_leaves_weights_and_scores_unchanged():
    val, vh, train, th, tr, held, model, r_idx, _, _ = _replay_case()
    start = copy.deepcopy(model.state_dict())
    res = finetune(
        model,
        val,
        vh,
        tr,
        held,
        [0.0, 0.5],
        CPU,
        epochs=2,
        lr=0.0,
        batch_feeds=8,
        seed=1,
        log=lambda *_: None,
        replay={'batcher': FeedBatcher(train, CPU, th), 'feeds': r_idx, 'position': POS},
        warmup_share=0.05,
    )
    for (k, a), b in zip(start.items(), model.state_dict().values()):
        assert torch.equal(a, b), k
    np.testing.assert_array_equal(res.heldout, res.base_heldout)
    assert res.delta == (0.0, 0.0) and len(res.epochs) == 2


def test_warmup_raises_the_learning_rate_linearly_then_keeps_it(monkeypatch):
    val, vh, _, _, tr, held, model, _, _, _ = _replay_case()
    seen = []

    class Recorder(torch.optim.AdamW):
        def step(self, *a, **kw):
            seen.append(self.param_groups[0]['lr'])
            return super().step(*a, **kw)

    monkeypatch.setattr(torch.optim, 'AdamW', Recorder)
    finetune(
        model,
        val,
        vh,
        tr,
        None,
        [0.0],
        CPU,
        epochs=2,
        lr=1e-3,
        batch_feeds=8,
        seed=1,
        log=lambda *_: None,
        warmup_share=0.25,
    )
    assert len(seen) == 12 and np.allclose(seen, [1e-3 / 3, 2e-3 / 3] + [1e-3] * 10)
    seen.clear()
    finetune(model, val, vh, tr, None, [0.0], CPU, epochs=1, lr=1e-3, batch_feeds=8, seed=1, log=lambda *_: None)
    assert seen == [1e-3] * 6
    with pytest.raises(ValueError, match='warmup_share'):
        finetune(model, val, vh, tr, None, [0.0], CPU, warmup_share=1.0, log=lambda *_: None)


def test_replay_sample_draws_from_the_last_days_and_ignores_midnight_tails():

    day = np.r_[np.full(150, 20709), np.full(150, 20710), [20711], np.full(150, 20714), np.full(150, 20715), [20716]]
    day = day[np.random.default_rng(0).permutation(len(day))]
    idx, days, pool = replay_sample(day, 50, 2, seed=0)
    assert days == [20714, 20715] and pool == 301 and len(idx) == 50 and np.all(np.diff(idx) > 0)
    assert set(day[idx].tolist()) <= {20714, 20715, 20716}
    assert np.array_equal(idx, replay_sample(day, 50, 2, seed=0)[0]) and not np.array_equal(
        idx, replay_sample(day, 50, 2, seed=1)[0]
    )
    everything, _, _ = replay_sample(day, 10_000, 2)
    assert len(everything) == 301 and np.array_equal(everything, np.flatnonzero(day >= 20714))
    _, days3, pool3 = replay_sample(day, 10, 3)
    assert days3 == [20710, 20714, 20715] and pool3 == 452
    assert replay_sample(day, 10, 99)[1] == [20709, 20710, 20714, 20715]
    with pytest.raises(ValueError):
        replay_sample(day, 0, 2)


def test_replay_loss_is_the_loss_of_the_nn_train_step():
    train, val = _toy_store(48, seed=1), _toy_store(20, seed=2)
    th, vh = _toy_hist(train, L=6, signal=False), _toy_hist(val, L=6, signal=False)
    po = {'pos_mode': 'tower', **POS}
    kw = dict(d=16, hidden=(32,), dropout=0.0, n_layers=1, n_heads=2)
    _, res = train_ranker(
        train,
        val,
        np.arange(10),
        {},
        [0.0],
        epochs=1,
        batch_feeds=48,
        lr=1e-3,
        eval_every=1,
        device='cpu',
        seed=3,
        max_steps=1,
        hist_train=th,
        hist_val=vh,
        position=po,
        **kw,
    )
    torch.manual_seed(3)
    model = HistoryFeedRanker(
        train.n_num, max_hist=6, **kw, **num_emb_hparams({}), pos_mode='tower', aux_head=True, columns=train.columns
    ).train()
    t = FeedBatcher(train, CPU, th).batch(np.random.default_rng(3).permutation(48))
    loss = replay_loss(model, t, POS, CPU)
    assert round(float(loss.detach()), 4) == res['log'][0]['loss']

    model.eval()
    out = model.outputs(t)
    aux = production_order_loss(out['aux'], t['pos_rel'], t['m'], t['valid'], 30)
    assert round(float(aux.detach()), 4) == res['log'][0]['aux_loss']
    click = listwise_loss(out['score'] + model.pos_tower(t['pos_rel'], t['m']), t['target'], t['valid'])
    assert torch.allclose(replay_loss(model, t, POS, CPU), click + 0.5 * aux, atol=1e-6)
    assert not torch.allclose(
        replay_loss(model, t, POS, CPU), listwise_loss(out['score'], t['target'], t['valid']) + 0.5 * aux, atol=1e-4
    )
    model.train()
    assert not torch.allclose(replay_loss(model, t, POS, CPU), replay_loss(model, t, POS, CPU), atol=1e-7)

    plain = _model().eval()
    assert torch.allclose(
        replay_loss(plain, t, {'pos_dropout': 0.0, 'aux_weight': 0.0, 'aux_depth': 30}, CPU),
        listwise_loss(plain.score(t), t['target'], t['valid']),
    )


def _blocks(tmp_path, out, stores):
    """An extra block `blk` (one column that carries the label, plus noise) encoded for every split."""
    from avito_ranker.nn.extra import encode_extra

    src = {}
    for s, st in stores.items():
        feed = np.repeat(st.feed_id, np.diff(st.offsets))
        p = tmp_path / f'blk_{s}.parquet'
        pl.DataFrame(
            {
                'feed_id': feed,
                'item_id': st.item_id,
                'sig': st.target + np.random.default_rng(0).normal(0, 0.3, len(feed)),
            }
        ).write_parquet(p)
        src[s] = [p]
    encode_extra(out, 'blk', src)


def _replay_cli_setup(tmp_path):
    out, cfg = _cli_setup(tmp_path)
    train = load_store(out, 'train')
    train.day = TRAIN_DAYS[np.arange(train.n_feeds) % len(TRAIN_DAYS)].astype(np.int16)
    train.save(out / 'feeds_train.npz')
    _blocks(tmp_path, out, {s: load_store(out, s) for s in ('train', 'val', 'test')})
    return out, cfg


def test_cut_store_equals_the_subset_of_the_full_store_with_its_blocks(tmp_path, monkeypatch):
    out, _ = _replay_cli_setup(tmp_path)
    full = load_store(out, 'train', ['blk'])
    fh = HistoryStore.load(out / 'hist_train.npz')
    feeds = np.array([3, 4, 17, 40, 41, 79])
    for f, k in (
        ('feeds_train', 'x'),
        ('feeds_train', 'emb'),
        ('feeds_train', 'item_tok'),
        ('xext_train_blk', 'x'),
        ('hist_train', 'tok'),
    ):
        mm = _npz_memmap(out / f'{f}.npz', k)
        with np.load(out / f'{f}.npz') as z:
            assert mm is not None and mm.dtype == z[k].dtype and np.array_equal(mm, z[k]), (f, k)
    sub = full.subset(full.feed_id[feeds])
    b = FeedBatcher(full, CPU, fh).batch(feeds)

    for share in (float('inf'), 0.25):
        how = {}
        cut = load_store_feeds(out, 'train', ['blk'], feeds, max_share=share, how=how)
        assert list(how) == ['feeds_train.x', 'xext_train_blk.x'] and all(
            (v == 'mapped') == (share > 1) for v in how.values()
        ), how
        ch = load_hist_feeds(out / 'hist_train.npz', feeds, cut.feed_id, max_share=share)
        assert cut.columns == sub.columns == full.columns and cut.columns[-1].startswith('x_blk_')
        for k in ('feed_id', 'offsets', 'day', 'm', 'user_emb', 'x', 'pos_rel', 'cat', 'target', 'item_id', 'x_extra'):
            v, w = getattr(cut, k), getattr(sub, k)
            assert v.dtype == w.dtype and type(v) is np.ndarray and np.array_equal(v, w), (k, share)
        assert np.array_equal(cut.item_tok >= 0, sub.item_tok >= 0) and np.array_equal(
            cut.emb[cut.item_tok], sub.emb[sub.item_tok]
        )
        assert len(cut.emb) == len(np.unique(sub.item_tok)) < len(full.emb) and len(ch.emb) < len(fh.emb)
        a = FeedBatcher(cut, CPU, ch).batch(np.arange(len(feeds)))
        for k in (
            'x',
            'pos_rel',
            'cat',
            'item_e',
            'user_e',
            'valid',
            'target',
            'm',
            'h_e',
            'h_type',
            'h_source',
            'h_cat',
            'h_valid',
        ):
            assert torch.equal(a[k], b[k]), (k, share)

    big = tmp_path / 'big.npz'
    np.savez(big, t=np.arange(400_000 * 16, dtype=np.int16).reshape(400_000, 16))
    calls = []
    real = np.load
    monkeypatch.setattr(np, 'load', lambda *a, **k: calls.append(a[0]) or real(*a, **k))
    near, far = np.arange(1000, 3000), np.arange(0, 400_000, 100)
    for rows in (near, far):
        got = npz_rows(big, 't', rows)
        assert np.array_equal(got[:, 0], (rows * 16).astype(np.int16)) and got.shape == (len(rows), 16)
    assert calls == [big]
    monkeypatch.undo()

    with np.load(out / 'feeds_train.npz') as z:
        np.savez_compressed(tmp_path / 'c.npz', x=z['x'])
    rows = np.array([0, 5, 6, 200])
    assert _npz_memmap(tmp_path / 'c.npz', 'x') is None and np.array_equal(
        npz_rows(tmp_path / 'c.npz', 'x', rows), full.x[rows]
    )
    assert np.array_equal(npz_rows(out / 'feeds_train.npz', 'x', rows), full.x[rows]) and np.array_equal(
        npz_rows(out / 'feeds_train.npz', 'x'), full.x
    )
    with pytest.raises(ValueError, match='increasing'):
        load_store_feeds(out, 'train', [], np.array([5, 3]))
    with pytest.raises(ValueError, match='not aligned'):
        load_hist_feeds(out / 'hist_train.npz', feeds, cut.feed_id + 1)
    with pytest.raises(FileNotFoundError):
        load_store_feeds(out, 'train', ['nope'], feeds)


def test_nn_finetune_cli_with_replay_records_it_and_lr_zero_reproduces_the_checkpoint_scores(tmp_path):
    from avito_ranker.cli import main

    out, cfg = _replay_cli_setup(tmp_path)
    run = lambda *a: CliRunner().invoke(main, ['--config', str(cfg), *a])
    r = run(
        'nn-train',
        '--label',
        'T',
        '--history',
        '--epochs',
        '1',
        '--extra',
        'blk',
        '--pos-mode',
        'tower',
        '--pos-dropout',
        '0.3',
        '--aux-weight',
        '0.5',
    )
    assert r.exit_code == 0, r.output
    stem = 'T_b_hist_xblk_tower_pd0.3_aux0.5_s0'
    ft = ('nn-finetune', '--model', str(out / f'{stem}.pt'), '--batch-feeds', '8')

    r = run(*ft, '--on', 'val-b', '--epochs', '1')
    assert r.exit_code == 0 and 'replay' not in r.output, r.output
    info = json.loads((out / f'{stem}_ft-val-b-fill-batch-s0_log.json').read_text())
    assert set(info['finetune']) == {
        'base',
        'on',
        'epochs',
        'lr',
        'batch_feeds',
        'weight_decay',
        'pos_mode',
        'seed',
        'train_feeds',
    }
    assert set(info['epochs'][0]) == {'epoch', 'loss', 'seconds', 'heldout', 'delta', 'delta_se'}

    r = run(*ft, '--on', 'val-a', '--epochs', '1', '--lr', '1e-3', '--replay-feeds', '12', '--replay-last-days', '2')
    assert r.exit_code == 0, r.output
    assert 'replay: 12 train feeds' in r.output and 'tower dropout 0.3' in r.output and 'lr warm-up over 5%' in r.output
    label = f'{stem}_ft-val-a-fill-batch-rp12d2-s0'
    info = json.loads((out / f'{label}_log.json').read_text())
    fi = info['finetune']
    assert fi['replay_feeds'] == 12 and fi['replay_last_days'] == 2 and fi['warmup_share'] == 0.05
    assert fi['replay']['feeds'] == 12 and fi['replay']['days'] == [20714, 20715] and fi['replay']['pool_feeds'] == 20
    assert fi['replay']['position'] == {'pos_mode': 'tower', **POS} and fi['replay']['not_replayed'] == []
    assert info['epochs'][0]['replay_batches'] == 2 and info['epochs'][0]['replay_loss'] > 0
    hp, _ = load_ranker_checkpoint(out / f'{label}.pt')
    assert hp['finetune'] == fi and hp['extra'] == ['blk']
    val = load_store(out, 'val')
    held = pl.read_parquet(out / f'{label}_heldout_val.parquet')
    assert set(held['feed_id'].to_list()) == set(val.feed_id[val.day >= 20720].tolist())
    assert (out / f'{label}_test.parquet').exists() and 'replay 12 train feeds' in pl.read_csv(
        tmp_path / 'art' / 'experiments.csv'
    )['notes'][-1]
    scores = lambda name: pl.read_parquet(out / f'{name}_val.parquet')['score'].to_numpy()
    assert not np.allclose(scores(label), scores(stem), atol=1e-4) and 'read: feeds_train.x' in r.output

    r = run(
        *ft,
        '--on',
        'all',
        '--epochs',
        '1',
        '--lr',
        '0',
        '--replay-feeds',
        '500',
        '--replay-last-days',
        '3',
        '--label',
        'zero',
    )
    assert r.exit_code == 0 and 'replay: 30 train feeds' in r.output, r.output
    for split in ('val', 'test'):
        np.testing.assert_allclose(
            pl.read_parquet(out / f'zero_{split}.parquet')['score'].to_numpy(),
            pl.read_parquet(out / f'{stem}_{split}.parquet')['score'].to_numpy(),
            rtol=0,
            atol=1e-6,
        )
    assert not (out / 'zero_heldout_val.parquet').exists()

    for args in (['--replay-feeds', '-1'], ['--replay-feeds', '5', '--replay-last-days', '0'], ['--warmup-share', '1']):
        r = run(*ft, '--on', 'all', *args)
        assert r.exit_code == 2 and 'Usage' in r.output, (args, r.output)
    (out / 'hist_train.npz').rename(out / 'hist_train.bak')
    r = run(*ft, '--on', 'all', '--replay-feeds', '5', '--label', 'nohist')
    assert r.exit_code == 2 and 'hist_train.npz' in r.output, r.output
