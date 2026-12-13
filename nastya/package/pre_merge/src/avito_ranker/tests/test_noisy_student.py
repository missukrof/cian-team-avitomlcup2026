import numpy as np
import pytest
import torch
from click.testing import CliRunner

from avito_ranker.nn.distill import per_feed_log_softmax
from avito_ranker.nn.ranker import (
    FeedBatcher,
    UnlabeledBatcher,
    drop_history_events,
    load_ranker_checkpoint,
    train_ranker,
    unlabeled_batches,
)
from tests.test_nn_ranker import _toy_store
from tests.test_nn_stage_b import _pure_history_toy, _toy_hist
from tests.test_numeric import _cli_setup


def test_history_events_are_dropped_with_the_given_rate_and_the_batch_is_not_modified():
    g = torch.Generator().manual_seed(0)
    b = {'h_valid': torch.ones(100, 100, dtype=torch.bool), 'h_e': torch.ones(100, 100, 4)}
    assert drop_history_events(b, 0.0, g) is b
    out = drop_history_events(b, 0.3, g)
    share = 1 - out['h_valid'].float().mean().item()
    assert 0.27 < share < 0.33
    assert torch.all(out['h_e'][~out['h_valid']] == 0) and torch.all(out['h_e'][out['h_valid']] == 1)
    assert b['h_valid'].all() and torch.all(b['h_e'] == 1)
    assert drop_history_events({'x': torch.zeros(1)}, 0.5, g)['x'].shape == (1,)


def test_unlabeled_batches_follow_the_store_sizes_and_draw_without_replacement():
    rng = np.random.default_rng(0)
    sizes = [np.arange(10), np.arange(100, 190)]
    bs = unlabeled_batches(sizes, 2000, 8, rng)
    ks = np.array([k for k, _ in bs])
    assert 0.07 < (ks == 0).mean() < 0.13
    for k, f in bs:
        assert len(f) == 8 and len(set(f.tolist())) == 8 and set(f.tolist()) <= set(sizes[k].tolist())
    assert unlabeled_batches(sizes, 0, 8, rng) == [] and unlabeled_batches([np.arange(0)], 5, 8, rng) == []


def test_with_teacher_shares_released_tables_and_the_unlabeled_batcher_dispatches():
    s = _toy_store(12, seed=3)
    h = _toy_hist(s, L=6)
    b = FeedBatcher(s, torch.device('cpu'), h, release_host=True)
    t = np.linspace(-1, 0, len(s.target)).astype(np.float32)
    bt = b.with_teacher(t)
    assert bt.emb is b.emb and b.teacher is None
    with pytest.raises(ValueError, match='teacher'):
        b.with_teacher(t[:-1])
    ub = UnlabeledBatcher([bt])
    out = ub.batch((0, np.array([0, 2])))
    rows = out['rows']
    np.testing.assert_allclose(out['teacher'][out['idx']].numpy(), t[rows])
    with pytest.raises(ValueError, match='teacher labels'):
        UnlabeledBatcher([b])


def _oracle(store):
    return per_feed_log_softmax(5.0 * store.target.astype(np.float64), store.offsets)


def test_teacher_labels_on_unlabeled_feeds_teach_a_signal_the_few_labelled_feeds_cannot():
    train, ht = _pure_history_toy(200, 1)
    pool, hp = _pure_history_toy(1500, 3)
    pool.target[:] = 0
    val, hv = _pure_history_toy(300, 2)
    es, rest = np.arange(0, 60), np.arange(60, 300)
    kw = dict(
        d=32,
        hidden=(64,),
        dropout=0.0,
        epochs=40,
        batch_feeds=32,
        lr=3e-3,
        eval_every=1000,
        device='cpu',
        seed=1,
        hist_train=ht,
        hist_val=hv,
        n_layers=1,
        n_heads=2,
        position={'pos_mode': 'none'},
        distill={'teacher': 'oracle', 'kd_weight': 0.5, 'kd_target': 'relevance'},
        teacher_logp=_oracle(train),
    )
    full = _pure_history_toy(1500, 3)[0]
    _, base = train_ranker(train, val, es, {'rest': rest}, [0.0], **kw)
    _, ns = train_ranker(
        train,
        val,
        es,
        {'rest': rest},
        [0.0],
        **kw,
        unlabeled=[{'store': pool, 'hist': hp, 'teacher': _oracle(full), 'feeds': np.arange(pool.n_feeds)}],
        u_batch_feeds=64,
    )

    assert ns['rest'] > 0.85 and ns['rest'] > base['rest'] + 0.2, (base['rest'], ns['rest'])
    assert 'u_loss' in ns['log'][-1]
    with pytest.raises(ValueError, match='relevance teacher'):
        train_ranker(
            train,
            val,
            es,
            {'rest': rest},
            [0.0],
            **{**kw, 'distill': None, 'teacher_logp': None},
            unlabeled=[{'store': pool, 'hist': hp, 'teacher': _oracle(full), 'feeds': np.arange(10)}],
        )


def test_nn_train_transductive_flags_tags_records_and_guards(tmp_path):
    from avito_ranker.cli import main

    out, cfg = _cli_setup(tmp_path)
    run = lambda *a: CliRunner().invoke(main, ['--config', str(cfg), *a])
    S = ['--history', '--epochs', '1', '--pos-mode', 'tower']
    r = run('nn-train', '--label', 'M', *S)
    assert r.exit_code == 0, r.output
    member = out / 'M_b_hist_tower_s0.pt'
    r = run('nn-train', '--label', 'N', '--seed', '1', *S)
    assert r.exit_code == 0, r.output
    other = out / 'N_b_hist_tower_s1.pt'
    for split in ('train', 'val'):
        r = run('nn-teacher', '--name', 'tt', '--target', 'relevance', '--model', str(member), '--split', split)
        assert r.exit_code == 0, r.output
    KD = ['--teacher', 'tt', '--kd-weight', '0.5']
    r = run('nn-train', '--label', 'S', *S, *KD, '--transductive', 'test')
    assert r.exit_code != 0 and 'nn-teacher' in r.output
    r = run('nn-teacher', '--name', 'tt', '--target', 'relevance', '--model', str(other), '--split', 'test')
    assert r.exit_code == 0
    r = run('nn-train', '--label', 'S', *S, *KD, '--transductive', 'test')
    assert r.exit_code != 0 and 'other members' in r.output
    r = run('nn-teacher', '--name', 'tt', '--target', 'relevance', '--model', str(member), '--split', 'test')
    assert r.exit_code == 0
    r = run(
        'nn-train', '--label', 'S', *S, *KD, '--transductive', 'val', '--transductive', 'test', '--hist-drop', '0.1'
    )
    assert r.exit_code == 0, r.output
    assert 'transductive test+val' in r.output and 'history-event dropout 0.1' in r.output
    hp, _ = load_ranker_checkpoint(out / 'S_b_hist_tower_kd0.5_tt_ns0.5vt_hd0.1_s0.pt')
    assert hp['transductive'] == ['test', 'val'] and hp['u_weight'] == 0.5 and hp['hist_drop'] == 0.1
    assert (out / 'S_b_hist_tower_kd0.5_tt_ns0.5vt_hd0.1_s0_test.parquet').exists()
    r = run(
        'nn-train', '--label', 'S', *S, *KD, '--transductive', 'val', '--transductive-val', 'B', '--u-batch-feeds', '8'
    )
    assert r.exit_code == 0, r.output
    assert (out / 'S_b_hist_tower_kd0.5_tt_ns0.5vBb8_s0.pt').exists()
    for bad, msg in (
        (['--transductive', 'test'], 'relevance teacher'),
        ([*KD, '--transductive-val', 'A'], 'applies to --transductive val'),
        ([*KD, '--hist-drop', '1'], 'hist-drop'),
    ):
        r = run('nn-train', '--label', 'S', *S, *bad)
        assert r.exit_code != 0 and msg in r.output, r.output
