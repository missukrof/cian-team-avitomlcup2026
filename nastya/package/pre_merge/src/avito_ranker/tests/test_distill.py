import json

import numpy as np
import polars as pl
import pytest
import torch
from click.testing import CliRunner

from avito_ranker.nn.distill import (
    affine_distill_loss,
    affine_labels,
    combine_members,
    distill_loss,
    kd_hparams,
    kd_term,
    load_teacher,
    per_feed_log_softmax,
    save_teacher,
    softness,
    store_fingerprint,
)
from avito_ranker.nn.ranker import FeedBatcher, FeedRanker, score_store, train_ranker
from tests.test_nn_ranker import _toy_store
from tests.test_numeric import _cli_setup


def _manual_log_softmax(scores, offsets):
    out = np.empty(len(scores))
    for a, b in zip(offsets[:-1], offsets[1:]):
        s = scores[a:b].astype(np.float64)
        out[a:b] = s - np.log(np.exp(s - s.max()).sum()) - s.max()
    return out


def test_per_feed_log_softmax_and_combination_match_hand_computations():
    rng = np.random.default_rng(0)
    offsets = np.array([0, 3, 4, 9, 15])
    s1, s2 = rng.normal(size=15) * 5, rng.normal(size=15)
    got = per_feed_log_softmax(s1, offsets, chunk_feeds=3)
    np.testing.assert_allclose(got, _manual_log_softmax(s1, offsets), atol=1e-6)
    assert got[3] == 0.0
    shifted = s1 + np.repeat([100.0, -7.0, 3.0, 0.5], np.diff(offsets))
    np.testing.assert_allclose(per_feed_log_softmax(shifted, offsets), got, atol=1e-5)
    want = _manual_log_softmax((_manual_log_softmax(s1, offsets) + _manual_log_softmax(s2, offsets)) / 2, offsets)
    np.testing.assert_allclose(combine_members([s1, s2], offsets), want, atol=1e-6)
    np.testing.assert_allclose(combine_members([s1], offsets), got, atol=1e-6)
    p = np.exp(combine_members([s1, s2], offsets))
    np.testing.assert_allclose(np.add.reduceat(p, offsets[:-1]), 1.0, atol=1e-6)
    for bad, msg in (
        ((s1[:-1], offsets), 'scores for'),
        ((np.r_[s1[:-1], np.nan], offsets), 'NaN'),
        ((s1, np.array([0, 3, 3, 9, 15])), 'empty'),
    ):
        with pytest.raises(ValueError, match=msg):
            per_feed_log_softmax(*bad)
    sf = softness(got, (np.arange(15) % 4 == 0).astype(np.int8), offsets)
    assert 0 < sf['click_mass'] <= 1 and sf['entropy'] <= sf['log_m'] + 1e-9


def test_distill_loss_matches_a_hand_kl_with_padding_and_temperature():
    torch.manual_seed(0)
    logits, teacher = torch.randn(3, 5) * 2, torch.randn(3, 5)
    valid = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 0, 0, 0], [1, 0, 0, 0, 0]], dtype=torch.bool)
    logits[~valid], teacher[~valid] = 50.0, -50.0
    for t in (1.0, 2.0):
        kls = []
        for i in range(2):
            n = int(valid[i].sum())
            p = np.exp(_manual_log_softmax(teacher[i, :n].numpy() / t, np.array([0, n])))
            log_q = _manual_log_softmax(logits[i, :n].numpy() / t, np.array([0, n]))
            kls.append((p * (np.log(p) - log_q)).sum())
        assert distill_loss(logits, teacher, valid, t).item() == pytest.approx(np.mean(kls) * t * t, rel=1e-5)
    same = teacher + torch.tensor([[3.0], [-1.0], [0.0]])
    assert distill_loss(same, teacher, valid).item() == pytest.approx(0.0, abs=1e-6)
    s = torch.zeros(1, 3, requires_grad=True)
    distill_loss(s, torch.tensor([[2.0, 0.0, -2.0]]), torch.ones(1, 3, dtype=torch.bool)).backward()
    assert s.grad[0, 0] < 0 < s.grad[0, 2]
    one = torch.zeros(2, 3, requires_grad=True)
    out = distill_loss(one, torch.zeros(2, 3), torch.tensor([[1, 0, 0], [0, 0, 0]], dtype=torch.bool))
    out.backward()
    assert out.item() == 0.0 and torch.all(one.grad == 0)


def test_affine_labels_and_loss_match_hand_computations():
    teacher = torch.tensor(
        [
            [0.0, -0.5, -1.5, -3.0, 9.0],
            [-2.0, -2.0, 7.0, 7.0, 7.0],
            [-1.0, 0.0, 0.0, 0.0, 0.0],
            [5.0, 5.0, 5.0, 5.0, 5.0],
        ]
    )
    valid = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 0, 0, 0], [1, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
    y = affine_labels(teacher, valid, 2.0)
    want = torch.tensor([[2.0, 1.5, 0.5, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0], [0.0] * 5])
    want[:3] /= want[:3].sum(-1, keepdim=True)
    torch.testing.assert_close(y, want)
    shifted = teacher + torch.tensor([[4.0], [-3.0], [0.5], [1.0]])
    torch.testing.assert_close(affine_labels(shifted, valid, 2.0), y)
    flat = affine_labels(teacher, valid, 1e4)
    torch.testing.assert_close(flat[0, :4], torch.full((4,), 0.25), atol=1e-3, rtol=0)
    torch.manual_seed(0)
    logits = (torch.randn(4, 5) * 2).requires_grad_(True)
    loss = affine_distill_loss(logits, teacher, valid, 2.0)
    kls, grads = [], torch.zeros(4, 5)
    for i in range(2):
        n = int(valid[i].sum())
        q = y[i, :n].numpy().astype(np.float64)
        log_s = _manual_log_softmax(logits[i, :n].detach().numpy(), np.array([0, n]))
        nz = q > 0
        kls.append((q[nz] * (np.log(q[nz]) - log_s[nz])).sum())
        grads[i, :n] = torch.tensor((np.exp(log_s) - q) / 2, dtype=torch.float32)
    assert loss.item() == pytest.approx(np.mean(kls), rel=1e-5)
    loss.backward()
    torch.testing.assert_close(logits.grad, grads, atol=1e-6, rtol=1e-5)
    with torch.no_grad():
        moved = logits + torch.tensor([[3.0], [-2.0], [0.0], [1.0]])
        assert affine_distill_loss(moved, teacher, valid, 2.0).item() == pytest.approx(loss.item(), rel=1e-5)
    one = torch.zeros(2, 3, requires_grad=True)
    out = affine_distill_loss(one, torch.zeros(2, 3), torch.tensor([[1, 0, 0], [0, 0, 0]], dtype=torch.bool), 2.0)
    out.backward()
    assert out.item() == 0.0 and torch.all(one.grad == 0)


def test_kd_term_dispatches_and_keeps_the_softmax_path():
    torch.manual_seed(1)
    logits, teacher = torch.randn(3, 6), torch.randn(3, 6)
    valid = torch.rand(3, 6) > 0.2
    for temp in (1.0, 2.0):
        kd = kd_hparams({'teacher': 't', 'kd_weight': 0.5, 'kd_temp': temp})
        assert kd['kd_transform'] == 'softmax'
        assert torch.equal(kd_term(logits, teacher, valid, kd), distill_loss(logits, teacher, valid, temp))
    kd = kd_hparams({'teacher': 't', 'kd_weight': 0.5, 'kd_transform': 'affine', 'kd_margin': 1.5})
    assert torch.equal(kd_term(logits, teacher, valid, kd), affine_distill_loss(logits, teacher, valid, 1.5))


def test_within_category_weight_splits_the_kl_by_the_chain_rule():
    rng = np.random.default_rng(3)
    logits = torch.tensor(rng.normal(size=(2, 6)), dtype=torch.float32)
    teacher = torch.tensor(rng.normal(size=(2, 6)), dtype=torch.float32)
    valid = torch.tensor([[True] * 6, [True] * 4 + [False] * 2])
    cat = torch.tensor([[0, 0, 1, 1, 1, 2], [5, 5, 7, 7, 0, 0]])
    plain = distill_loss(logits, teacher, valid)
    assert distill_loss(logits, teacher, valid, cat=cat, within=1.0).item() == pytest.approx(plain.item(), rel=1e-6)
    kl_cat = []
    for b in range(2):
        v = valid[b]
        lp, lq = torch.log_softmax(teacher[b][v], -1), torch.log_softmax(logits[b][v], -1)
        c = cat[b][v]
        pc = torch.stack([lp[c == k].exp().sum() for k in c.unique()])
        qc = torch.stack([lq[c == k].exp().sum() for k in c.unique()])
        kl_cat.append((pc * (pc.log() - qc.log())).sum())
    only_cat = distill_loss(logits, teacher, valid, cat=cat, within=0.0)
    assert only_cat.item() == pytest.approx(torch.stack(kl_cat).mean().item(), rel=1e-5)
    two = distill_loss(logits, teacher, valid, cat=cat, within=2.0)
    assert two.item() == pytest.approx(only_cat.item() + 2 * (plain.item() - only_cat.item()), rel=1e-5)
    kd = kd_hparams({'teacher': 't', 'kd_weight': 0.5, 'kd_within': 2.0})
    assert kd_term(logits, teacher, valid, kd, cat).item() == pytest.approx(two.item(), rel=1e-6)
    with pytest.raises(ValueError):
        distill_loss(logits, teacher, valid, within=2.0)
    with pytest.raises(ValueError):
        kd_hparams({'teacher': 't', 'kd_weight': 0.5, 'kd_within': -1.0})


def test_settings_validation():
    assert kd_hparams(None) == {
        'teacher': None,
        'kd_weight': 0.0,
        'kd_temp': 1.0,
        'kd_target': 'click',
        'kd_transform': 'softmax',
        'kd_margin': 2.0,
        'kd_within': 1.0,
    }
    with pytest.raises(ValueError, match='kd_target'):
        kd_hparams({'teacher': 't', 'kd_weight': 0.5, 'kd_target': 'exposure'})
    assert kd_hparams({'teacher': 't5', 'kd_weight': 0.5})['kd_temp'] == 1.0
    for bad, msg in (
        ({'kd_weight': 0.5}, 'needs a teacher'),
        ({'teacher': 't', 'kd_weight': 1.5}, r'\[0, 1\]'),
        ({'teacher': 't', 'kd_weight': 0.5, 'kd_temp': 0}, '> 0'),
        ({'kd_wieght': 1}, 'unknown'),
        ({'teacher': 't', 'kd_weight': 0.5, 'kd_transform': 'rank'}, 'kd_transform'),
        ({'teacher': 't', 'kd_weight': 0.5, 'kd_transform': 'affine', 'kd_margin': 0}, 'kd_margin'),
        ({'teacher': 't', 'kd_weight': 0.5, 'kd_transform': 'affine', 'kd_temp': 2}, 'no temperature'),
    ):
        with pytest.raises(ValueError, match=msg):
            kd_hparams(bad)


def test_teacher_file_is_bound_to_its_store(tmp_path):
    a, b = _toy_store(10, seed=1), _toy_store(10, seed=2)
    logp = per_feed_log_softmax(np.random.default_rng(0).normal(size=len(a.target)), a.offsets)
    path = tmp_path / 'teacher_x_train.npy'
    save_teacher(path, logp, {'fingerprint': store_fingerprint(a.feed_id, a.offsets, a.item_id), 'positions': 'stored'})
    got, meta = load_teacher(path, a.feed_id, a.offsets, a.item_id)
    np.testing.assert_array_equal(got, logp)
    assert meta['positions'] == 'stored'
    with pytest.raises(ValueError, match='another store'):
        load_teacher(path, b.feed_id, b.offsets, b.item_id)
    other_negatives = a.item_id.copy()
    other_negatives[1] += 10**9
    with pytest.raises(ValueError, match='another store'):
        load_teacher(path, a.feed_id, a.offsets, other_negatives)
    with pytest.raises(FileNotFoundError, match='nn-teacher'):
        load_teacher(tmp_path / 'teacher_y_train.npy', a.feed_id, a.offsets, a.item_id)


def test_batcher_carries_teacher_rows_and_scoring_at_stored_positions():
    store = _toy_store(12, seed=3)
    teacher = np.arange(len(store.target), dtype=np.float32) / 10
    bt = FeedBatcher(store, torch.device('cpu'), teacher=teacher)
    b = bt.batch(np.array([4, 1, 7]))
    np.testing.assert_allclose(b['teacher'][b['idx']].numpy(), teacher[b['rows']])
    assert torch.all(b['teacher'][~b['valid']] == 0)
    assert 'teacher' not in FeedBatcher(store, torch.device('cpu')).batch(np.array([0]))
    with pytest.raises(ValueError, match='teacher has'):
        FeedBatcher(store, torch.device('cpu'), teacher=teacher[:-1])
    torch.manual_seed(0)
    model = FeedRanker(2, d=8, hidden=(16,), dropout=0.0).eval()
    plain = FeedBatcher(store, torch.device('cpu'))
    stored = score_store(model, plain, None, None, batch_feeds=5)
    with torch.no_grad():
        full = plain.batch(np.arange(store.n_feeds))
        want = model.score(full)[full['idx']].numpy()
    np.testing.assert_allclose(stored, want, rtol=1e-5, atol=1e-6)
    assert not np.allclose(stored, score_store(model, plain, None, [0.0], batch_feeds=5))
    with pytest.raises(ValueError, match='non-empty'):
        score_store(model, plain, None, [], batch_feeds=5)


def _oracle(store):
    emb = store.emb.astype(np.float64) / 30
    user = store.user_emb.astype(np.float64) / 30
    feed_of_row = np.repeat(np.arange(store.n_feeds), np.diff(store.offsets))
    agree = np.einsum('nd,nd->n', emb[store.item_tok], user[feed_of_row]) / emb.shape[1]
    return per_feed_log_softmax(3 * (store.x[:, 0].astype(np.float64) - 0.5) + 8 * agree, store.offsets)


def _fit(train, val, distill=None, teacher=None, epochs=3):
    feeds = np.arange(val.n_feeds)
    return train_ranker(
        train,
        val,
        feeds[:20],
        {'all': feeds},
        [0.0],
        d=8,
        hidden=(16,),
        dropout=0.0,
        epochs=epochs,
        batch_feeds=8,
        lr=3e-3,
        eval_every=20,
        device='cpu',
        seed=0,
        distill=distill,
        teacher_logp=teacher,
    )


def test_train_ranker_default_unchanged_and_an_oracle_teacher_is_learned():
    train, val = _toy_store(200, seed=4), _toy_store(60, seed=5)
    teacher = _oracle(train)
    _, plain = _fit(train, val)
    _, zero = _fit(train, val, {'teacher': 'o', 'kd_weight': 0.0}, teacher)
    np.testing.assert_array_equal(zero['val_scores'], plain['val_scores'])
    assert 'kd_loss' not in plain['log'][-1]
    _, kd = _fit(train, val, {'teacher': 'o', 'kd_weight': 1.0}, teacher)
    assert 'kd_loss' in kd['log'][-1] and kd['log'][-1]['kd_loss'] < kd['log'][0]['kd_loss']
    oracle_val = _oracle(val)
    corr = lambda s: np.corrcoef(s, oracle_val)[0, 1]
    assert corr(kd['val_scores']) > corr(plain['val_scores']) + 0.05, (
        corr(kd['val_scores']),
        corr(plain['val_scores']),
    )
    with pytest.raises(ValueError, match='needs teacher_logp'):
        _fit(train, val, {'teacher': 'o', 'kd_weight': 0.5}, None, epochs=1)
    _, same = _fit(train, val, {'teacher': 'o', 'kd_weight': 1.0, 'kd_transform': 'softmax'}, teacher)
    np.testing.assert_array_equal(same['val_scores'], kd['val_scores'])


def test_affine_labels_teach_the_oracle_ranking():
    train, val = _toy_store(200, seed=4), _toy_store(60, seed=5)
    teacher = _oracle(train)
    _, plain = _fit(train, val)
    _, aff = _fit(train, val, {'teacher': 'o', 'kd_weight': 1.0, 'kd_transform': 'affine', 'kd_margin': 2.0}, teacher)
    assert 'kd_loss' in aff['log'][-1] and aff['log'][-1]['kd_loss'] < aff['log'][0]['kd_loss']
    oracle_val = _oracle(val)
    corr = lambda s: np.corrcoef(s, oracle_val)[0, 1]
    assert corr(aff['val_scores']) > corr(plain['val_scores']) + 0.05, (
        corr(aff['val_scores']),
        corr(plain['val_scores']),
    )


def test_nn_teacher_then_nn_train_with_distillation(tmp_path):
    from avito_ranker.cli import main
    from avito_ranker.nn.feeds import FeedStore
    from avito_ranker.nn.ranker import load_ranker_checkpoint

    out, cfg = _cli_setup(tmp_path)
    run = lambda *a: CliRunner().invoke(main, ['--config', str(cfg), *a])
    for seed in ('0', '1'):
        r = run('nn-train', '--label', 'M', '--history', '--epochs', '1', '--seed', seed)
        assert r.exit_code == 0, r.output
    members = [str(out / f'M_b_hist_s{s}.pt') for s in (0, 1)]
    r = run(
        'nn-teacher', '--name', 'tt', '--model', members[0], '--model', members[1], '--split', 'train', '--split', 'val'
    )
    assert r.exit_code == 0, r.output
    assert (
        'train labels: mass on clicks' in r.output
        and 'ensemble' in r.output
        and 'scored train (click at stored)' in r.output
    )
    train = FeedStore.load(out / 'feeds_train.npz')
    meta = json.loads((out / 'teacher_tt_train.json').read_text())
    assert meta['positions'] == 'stored' and len(meta['members']) == 2 and meta['n_rows'] == len(train.target)
    cached = [np.load(out / 'teacher_cache' / f'M_b_hist_s{s}_train.npy') for s in (0, 1)]
    np.testing.assert_allclose(np.load(out / 'teacher_tt_train.npy'), combine_members(cached, train.offsets), atol=1e-6)
    r = run('nn-teacher', '--name', 'tt', '--model', members[0], '--model', members[1])
    assert r.exit_code == 0 and r.output.count('cached scores') == 2
    r = run('nn-train', '--label', 'S', '--history', '--epochs', '1', '--teacher', 'tt', '--kd-weight', '0.5')
    assert r.exit_code == 0, r.output
    assert 'distill tt (2 members, target click) weight 0.5 T 1' in r.output and ' kd ' in r.output
    hp, _ = load_ranker_checkpoint(out / 'S_b_hist_kd0.5_tt_s0.pt')
    assert (hp['teacher'], hp['kd_weight'], len(hp['teacher_members'])) == ('tt', 0.5, 2)
    assert (out / 'S_b_hist_kd0.5_tt_s0_val.parquet').exists() and (out / 'S_b_hist_kd0.5_tt_s0_test.parquet').exists()
    log = pl.read_csv(tmp_path / 'art' / 'experiments.csv')
    assert log['variant'][-1] == 'b_hist_kd0.5_tt_s0' and 'distill tt (click) w 0.5' in log['notes'][-1]
    r = run(
        'nn-train',
        '--label',
        'W',
        '--history',
        '--epochs',
        '1',
        '--teacher',
        'tt',
        '--kd-weight',
        '0.5',
        '--kd-within',
        '2',
        '--skip-test',
    )
    assert r.exit_code == 0, r.output
    assert 'within-category KL x2' in r.output and (out / 'W_b_hist_kd0.5w2_tt_s0_val.parquet').exists()
    assert load_ranker_checkpoint(out / 'W_b_hist_kd0.5w2_tt_s0.pt')[0]['kd_within'] == 2.0

    for args, msg in (
        (['--kd-weight', '0.5'], 'needs a teacher'),
        (['--teacher', 'nope', '--kd-weight', '0.5'], 'not found'),
        (['--teacher', 'tt'], 'without --kd-weight'),
    ):
        r = run('nn-train', '--history', '--epochs', '1', *args)
        assert r.exit_code != 0 and msg in r.output, r.output
    for f in ('npy', 'json'):
        (out / f'teacher_bad_train.{f}').write_bytes((out / f'teacher_tt_val.{f}').read_bytes())
    r = run('nn-train', '--history', '--epochs', '1', '--teacher', 'bad', '--kd-weight', '0.5')
    assert r.exit_code != 0 and 'another store' in r.output
    r = run('nn-teacher', '--name', 'bad_name', '--model', members[0])
    assert r.exit_code != 0 and '--name' in r.output


def test_kd_tag_defaults():
    from avito_ranker.cli import _kd_tag, _nn_train_cfg

    tc = _nn_train_cfg({})
    assert _kd_tag(kd_hparams({k: tc[k] for k in ('teacher', 'kd_weight', 'kd_temp')})) == ''
    assert _kd_tag(kd_hparams({'teacher': 't5', 'kd_weight': 0.5, 'kd_temp': 2})) == '_kd0.5t2_t5'
    assert _kd_tag(kd_hparams({'teacher': 'n22rel', 'kd_weight': 0.5})) == '_kd0.5_n22rel'
    assert _kd_tag(kd_hparams({'teacher': 't5', 'kd_weight': 0.5, 'kd_transform': 'affine'})) == '_kd0.5a2_t5'
    assert (
        _kd_tag(kd_hparams({'teacher': 't5', 'kd_weight': 0.5, 'kd_transform': 'affine', 'kd_margin': 1.5}))
        == '_kd0.5a1.5_t5'
    )
    assert (tc['kd_transform'], tc['kd_margin']) == ('softmax', 2.0)


def test_click_output_is_score_plus_tower_at_the_stored_positions():
    store = _toy_store(12, seed=7)
    torch.manual_seed(0)
    tower = FeedRanker(2, d=8, hidden=(16,), dropout=0.0, pos_mode='tower').eval()
    plain = FeedRanker(2, d=8, hidden=(16,), dropout=0.0).eval()
    b = FeedBatcher(store, torch.device('cpu'))
    with torch.no_grad():
        full = b.batch(np.arange(store.n_feeds))
        want = (tower.score(full) + tower.pos_tower(full['pos_rel'], full['m']))[full['idx']].numpy()
    np.testing.assert_allclose(
        score_store(tower, b, None, None, batch_feeds=5, output='click'), want, rtol=1e-5, atol=1e-6
    )
    assert not np.allclose(
        score_store(tower, b, None, None, batch_feeds=5, output='click'),
        score_store(tower, b, None, None, batch_feeds=5),
    )

    np.testing.assert_array_equal(
        score_store(plain, b, None, None, batch_feeds=5, output='click'),
        score_store(plain, b, None, None, batch_feeds=5),
    )
    with pytest.raises(ValueError, match='fills=None'):
        score_store(tower, b, None, [0.0], output='click')


def test_relevance_distillation_trains_the_position_free_score():
    train, val = _toy_store(200, seed=4), _toy_store(60, seed=5)
    teacher = _oracle(train)
    feeds = np.arange(val.n_feeds)
    common = dict(
        d=8,
        hidden=(16,),
        dropout=0.0,
        epochs=3,
        batch_feeds=8,
        lr=3e-3,
        eval_every=20,
        device='cpu',
        seed=0,
        position={'pos_mode': 'tower'},
    )
    _, plain = train_ranker(train, val, feeds[:20], {'all': feeds}, [0.0], **common)
    _, rel = train_ranker(
        train,
        val,
        feeds[:20],
        {'all': feeds},
        [0.0],
        **common,
        distill={'teacher': 'o', 'kd_weight': 1.0, 'kd_target': 'relevance'},
        teacher_logp=teacher,
    )
    oracle_val = _oracle(val)
    corr = lambda s: np.corrcoef(s, oracle_val)[0, 1]
    assert corr(rel['val_scores']) > corr(plain['val_scores']) + 0.05, (
        corr(rel['val_scores']),
        corr(plain['val_scores']),
    )
    with pytest.raises(ValueError, match='pos_mode tower or none'):
        train_ranker(
            train,
            val,
            feeds[:20],
            {'all': feeds},
            [0.0],
            d=8,
            hidden=(16,),
            epochs=1,
            device='cpu',
            distill={'teacher': 'o', 'kd_weight': 0.5, 'kd_target': 'relevance'},
            teacher_logp=teacher,
        )


def test_nn_teacher_targets_with_tower_members_and_student_checks(tmp_path):
    from avito_ranker.cli import main
    from avito_ranker.nn.ranker import load_ranker_checkpoint

    out, cfg = _cli_setup(tmp_path)
    run = lambda *a: CliRunner().invoke(main, ['--config', str(cfg), *a])
    tower = ['--pos-mode', 'tower', '--pos-dropout', '0.3', '--aux-weight', '0.5']
    for seed in ('0', '1'):
        r = run('nn-train', '--label', 'T', '--history', '--epochs', '1', '--seed', seed, *tower)
        assert r.exit_code == 0, r.output
    members = [str(out / f'T_b_hist_tower_pd0.3_aux0.5_s{s}.pt') for s in (0, 1)]
    r = run('nn-teacher', '--name', 'rel', '--target', 'relevance', '--model', members[0], '--model', members[1])
    assert r.exit_code == 0, r.output
    assert 'target relevance' in r.output and '(score at fills' in r.output
    meta = json.loads((out / 'teacher_rel_train.json').read_text())
    assert (meta['target'], meta['output']) == ('relevance', 'score')
    r = run('nn-teacher', '--name', 'clk', '--target', 'click', '--model', members[0], '--model', members[1])
    assert r.exit_code == 0 and '(click at stored)' in r.output
    rel = np.load(out / 'teacher_rel_train.npy')
    clk = np.load(out / 'teacher_clk_train.npy')
    assert not np.allclose(rel, clk)
    r = run('nn-train', '--label', 'S', '--history', '--epochs', '1', *tower, '--teacher', 'rel', '--kd-weight', '0.5')
    assert r.exit_code == 0, r.output
    assert 'target relevance' in r.output
    hp, _ = load_ranker_checkpoint(out / 'S_b_hist_tower_pd0.3_aux0.5_kd0.5_rel_s0.pt')
    assert hp['kd_target'] == 'relevance'
    bad = run('nn-train', '--history', '--epochs', '1', '--teacher', 'rel', '--kd-weight', '0.5')
    assert bad.exit_code != 0 and '--pos-mode tower or none' in bad.output


def test_nn_train_affine_student_and_the_overwrite_guard(tmp_path):
    from avito_ranker.cli import main
    from avito_ranker.nn.ranker import load_ranker_checkpoint

    out, cfg = _cli_setup(tmp_path)
    run = lambda *a: CliRunner().invoke(main, ['--config', str(cfg), *a])
    tower = ['--pos-mode', 'tower', '--pos-dropout', '0.3', '--aux-weight', '0.5']
    for seed in ('0', '1'):
        r = run('nn-train', '--label', 'T', '--history', '--epochs', '1', '--seed', seed, *tower)
        assert r.exit_code == 0, r.output
    r = run(
        'nn-teacher',
        '--name',
        'rel',
        '--target',
        'relevance',
        '--model',
        str(out / 'T_b_hist_tower_pd0.3_aux0.5_s0.pt'),
        '--model',
        str(out / 'T_b_hist_tower_pd0.3_aux0.5_s1.pt'),
    )
    assert r.exit_code == 0, r.output
    kd = ['--teacher', 'rel', '--kd-weight', '0.5']
    r = run(
        'nn-train',
        '--label',
        'S',
        '--history',
        '--epochs',
        '1',
        *tower,
        *kd,
        '--kd-transform',
        'affine',
        '--kd-margin',
        '1.5',
        '--ema-decay',
        '0.9',
    )
    assert r.exit_code == 0, r.output
    assert (
        'distill rel (2 members, target relevance) weight 0.5 affine labels margin 1.5' in r.output
        and ' kd ' in r.output
    )
    stem = 'S_b_hist_tower_pd0.3_aux0.5_kd0.5a1.5_rel_wa_s0'
    hp, _ = load_ranker_checkpoint(out / f'{stem}.pt')
    assert (hp['kd_transform'], hp['kd_margin'], hp['kd_temp']) == ('affine', 1.5, 1.0)
    for f in (
        '_val.parquet',
        '_test.parquet',
        '_ema0.9_val.parquet',
        '_ema0.9_test.parquet',
        '_ema0.9.pt',
        '_last_val.parquet',
    ):
        assert (out / f'{stem}{f}').exists(), f
    log = pl.read_csv(tmp_path / 'art' / 'experiments.csv')
    assert (
        log['variant'][-1] == stem.removeprefix('S_')
        and 'distill rel (relevance) w 0.5 affine labels margin 1.5' in log['notes'][-1]
    )
    r = run('nn-train', '--label', 'S', '--history', '--epochs', '1', *tower, *kd)
    assert r.exit_code == 0 and 'weight 0.5 T 1' in r.output, r.output
    assert load_ranker_checkpoint(out / 'S_b_hist_tower_pd0.3_aux0.5_kd0.5_rel_s0.pt')[0]['kd_transform'] == 'softmax'
    for args, msg in (
        (['--kd-transform', 'affine', '--kd-temp', '2'], 'no temperature'),
        (['--kd-margin', '3'], 'applies to --kd-transform affine'),
    ):
        r = run('nn-train', '--history', '--epochs', '1', *tower, *kd, *args)
        assert r.exit_code != 0 and msg in r.output, r.output
    r = run('nn-train', '--history', '--epochs', '1', *tower, '--kd-transform', 'affine')
    assert r.exit_code != 0 and 'without distillation' in r.output, r.output

    first = (out / 'T_b_hist_tower_pd0.3_aux0.5_s0.pt').read_bytes()
    for args, msg in (
        (['--d', '8'], 'd 16 there, 8 now'),
        (['--layers', '2'], 'layers 1 there, 2 now'),
        (['--epochs', '2'], 'epochs 1 there, 2 now'),
    ):
        r = run(
            'nn-train',
            '--label',
            'T',
            '--history',
            '--seed',
            '0',
            *tower,
            *(['--epochs', '1'] if '--epochs' not in args else []),
            *args,
        )
        assert r.exit_code != 0 and msg in r.output and 'own --label' in r.output, r.output
        assert 'step ' not in r.output
    assert (out / 'T_b_hist_tower_pd0.3_aux0.5_s0.pt').read_bytes() == first
    r = run('nn-train', '--label', 'T', '--history', '--epochs', '1', '--seed', '0', *tower)
    assert r.exit_code == 0, r.output
    r = run('nn-train', '--label', 'Td8', '--history', '--epochs', '1', '--seed', '0', *tower, '--d', '8')
    assert r.exit_code == 0 and load_ranker_checkpoint(out / 'Td8_b_hist_tower_pd0.3_aux0.5_s0.pt')[0]['d'] == 8, (
        r.output
    )
