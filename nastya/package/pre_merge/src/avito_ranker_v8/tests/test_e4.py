import numpy as np
import polars as pl
import pytest
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v2.model import to_device
from avito_ranker_v2.stats import build_stats
from avito_ranker_v8 import train
from avito_ranker_v8.crosspop import build as build_crosspop, half, histories, impressions, latest_ids, write_cache
from avito_ranker_v8.e4 import (
    E4,
    E4Store,
    augment,
    calendar_phase,
    click_vs_negatives,
    order_loss,
    slate_features,
    within_category_loss,
)


def test_set_scores_ignore_padding_batch_and_candidate_order(env):
    st = E4Store(C.STORE / 'val', 32)
    model = E4(
        n_x=5,
        d=24,
        heads=4,
        layers=1,
        decoder_layers=2,
        lmax=32,
        metrics=2,
        nearest=4,
        dropout=0,
        slate_geometry=True,
        item_mlp=True,
    ).eval()
    with torch.no_grad():
        model.category_head.weight.fill_(0.05)
        model.decoder[0].category_scale.fill_(0.2)

    one = st.batch(np.array([0]), 'cpu')
    with torch.no_grad():
        ref = model(one)
        score = model(st.batch(np.arange(10), 'cpu'))
        torch.testing.assert_close(ref[0], score[0, : st.M[0]], atol=1e-5, rtol=1e-5)
        longer = st.batch(np.array([5]), 'cpu')
        perm = torch.arange(st.M[5] - 1, -1, -1)
        expected = model(longer)[:, perm]
        for field in ('c_valid', 'c_emb', 'c_has', 'c_cat', 'xc', 'pos', 'tgt'):
            longer[field] = longer[field][:, perm]
        longer.pop('pos')
        longer.pop('tgt')
        torch.testing.assert_close(expected, model(longer), atol=1e-5, rtol=1e-5)


def test_mask_and_loss_use_only_visible_candidates():
    valid = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
    target = torch.tensor([[1, 0, 1, 0], [1, 0, 0, 0]])
    b = {'c_valid': valid, 'tgt': target, 'xc': torch.ones(2, 4, 8)}
    augment(b, 0.99, 0.6, torch.Generator().manual_seed(17))
    assert (b['c_valid'] & (target == 1)).equal(valid & (target == 1))
    assert (b['c_valid'] & (target == 0)).sum(1).tolist() == [1, 1]
    assert (b['xc'][..., :5] == 1).all()
    assert (b['xc'][..., 5:] == 0).any()

    s = torch.tensor([[1.0, 2.0, 3.0, 100.0], [4.0, 5.0, -2.0, -3.0]], requires_grad=True)
    cat = torch.tensor([[2, 2, 3, 2], [3, 3, 3, 3]])

    want = torch.nn.functional.softplus(torch.tensor(1.0))
    loss = within_category_loss(s, cat, target, valid)
    torch.testing.assert_close(loss, want)
    loss.backward()
    assert torch.isfinite(s.grad).all()
    assert s.grad[0, 2:].abs().sum() == 0 and s.grad[1, 2:].abs().sum() == 0

    pos = torch.tensor([[1, 5, 7, 900], [0, 1, 2, 3]])
    logits = -pos.float() / 10
    torch.testing.assert_close(order_loss(logits, pos, valid, target, 10, True), torch.tensor(0.0))
    bad = logits.detach().neg().requires_grad_(True)
    order_loss(bad, pos, valid, target, 10, True).backward()
    assert bad.grad[0, :2].abs().sum() > 0
    assert bad.grad[0, 2:].abs().sum() == 0 and bad.grad[1].abs().sum() == 0
    assert order_loss(bad, pos, valid, torch.zeros_like(target), 10, True) == 0


def test_click_vs_negatives_matches_separate_softmaxes():
    scores = torch.tensor(
        [[1.0, -1.0, 2.0, 0.0, 50.0], [1.0, 2.0, 4.0, 0.0, 1.0], [1.0, 0.0, 2.0, 3.0, 4.0]], requires_grad=True
    )
    target = torch.tensor([[1, 0, 1, 0, 0], [1, 1, 1, 0, 0], [0, 0, 0, 0, 0]])
    valid = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    a = -scores[0, [0, 1, 3]].log_softmax(0)[0]
    b = -scores[0, [2, 1, 3]].log_softmax(0)[0]
    expected = (a + b) / 6
    torch.testing.assert_close(click_vs_negatives(scores, target, valid), expected)
    (numeric_grad,) = torch.autograd.grad(expected, scores, retain_graph=True)
    (actual_grad,) = torch.autograd.grad(click_vs_negatives(scores, target, valid), scores)
    torch.testing.assert_close(actual_grad, numeric_grad)
    assert (actual_grad[1:] == 0).all() and actual_grad[0, -1] == 0


def test_slate_geometry_excludes_self_and_dropped_candidates():
    x = torch.tensor([[[1.0, 0.0], [0.6, 0.8], [1.0, 0.0], [-1.0, 0.0]]], requires_grad=True)
    f = torch.zeros(1, 4, 6)
    f[0, :, 0] = torch.tensor([2.0, 1.0, 100.0, 6.0])
    f[0, :, 5] = torch.tensor([1.0, 7.0, 100.0, 2.0])
    batch = {
        'xc': f,
        'c_cat': torch.tensor([[1, 1, 1, 2]]),
        'c_valid': torch.tensor([[1, 1, 0, 1]]).bool(),
        'c_has': torch.ones(1, 4, dtype=torch.bool),
    }
    features = slate_features(batch, x, x)
    torch.testing.assert_close(features[0, 0, :6], torch.tensor([1.0, 0.0, -0.2, 0.6, 0.6, 0.6]))
    assert (features[0, 2] == 0).all() and (features[0, 3, 4:6] == 0).all()
    features.sum().backward()
    assert torch.isfinite(x.grad).all() and (x.grad[0, 2] == 0).all()


def test_relational_attention_starts_paired_and_learns(env):
    st = E4Store(C.STORE / 'val', 32)
    batch = st.batch(np.arange(8), 'cpu')
    cfg = dict(n_x=5, d=24, heads=4, layers=1, decoder_layers=2, lmax=32, metrics=4, dropout=0)
    torch.manual_seed(17)
    baseline = E4(**cfg).eval()
    torch.manual_seed(17)
    model = E4(**cfg, cross_relations=True).eval()
    for key, value in baseline.state_dict().items():
        torch.testing.assert_close(value, model.state_dict()[key], atol=0, rtol=0)
    s, aux = model(batch, return_aux=True)
    torch.testing.assert_close(s, baseline(batch), atol=0, rtol=0)
    (s[batch['c_valid']].square().mean() + aux[batch['c_valid']].square().mean()).backward()
    for block in model.decoder:
        assert block.relation.shape == (4, 6)
        assert torch.isfinite(block.relation.grad).all() and block.relation.grad.abs().sum() > 0


def test_separate_order_head_starts_paired_and_routes_gradients(env):
    st = E4Store(C.STORE / 'val', 32)
    batch = st.batch(np.arange(8), 'cpu')
    cfg = dict(n_x=5, d=24, heads=4, layers=1, decoder_layers=1, lmax=32, dropout=0, cross_relations=True)
    torch.manual_seed(17)
    control = E4(**cfg).eval()
    torch.manual_seed(17)
    model = E4(**cfg, separate_order_head=True).eval()
    for key, value in control.state_dict().items():
        torch.testing.assert_close(value, model.state_dict()[key], atol=0, rtol=0)
    s, aux = model(batch, return_aux=True)
    old_s, old_aux = control(batch, return_aux=True)
    torch.testing.assert_close(s, old_s, atol=0, rtol=0)
    torch.testing.assert_close(aux, old_aux, atol=0, rtol=0)
    aux[batch['c_valid']].square().mean().backward()
    assert all(p.grad is None for p in [*model.mlp.parameters(), *model.h_norm.parameters()])
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.order_mlp.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.decoder.parameters())


@pytest.mark.parametrize('tag', ['ecat', 'estats', 'erecipe', 'eenhanced', 'erelations', 'eseparate'])
def test_e4_training_resume_and_export(env, tag):
    use_stats = tag != 'ecat'
    common = [
        '--arch',
        'e4',
        '--train',
        'train_0_1',
        '--tag',
        tag,
        '--lmax',
        '32',
        '--d',
        '24',
        '--heads',
        '4',
        '--layers',
        '1',
        '--decoder_layers',
        '1',
        '--metrics',
        '1',
        '--nearest',
        '4',
        '--metric_bias',
        '--category_loss',
        '0.25',
        '--aux_form',
        'listsm',
        '--aux_prefix',
        '--aux',
        '1',
        '--cdrop',
        '0.35',
        '--budget',
        '500',
        '--score_budget',
        '500',
        '--cycles',
        '1',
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
    ]
    if use_stats:
        build_stats(log=lambda *_: None)
        common += ['--stats', '--stats_drop', '0.3', '--aged_scores']
    if tag in ('erecipe', 'eenhanced', 'erelations', 'eseparate'):
        common.remove('--aux_prefix')
        common += ['--click_form', 'vs_negatives', '--aux', '5', '--category_loss', '0']
    if tag in ('eenhanced', 'erelations', 'eseparate'):
        common += ['--slate_geometry', '--item_mlp', '--continuous_lr', '--pos_dropout', '1', '--cycles', '2']
    if tag in ('erelations', 'eseparate'):
        common += ['--cross_relations', '--official_eval']
    if tag == 'eseparate':
        common += ['--separate_order_head']
    assert train.main(common + ['--stop_at', '4']) == {'stopped_at': 4}
    done = train.main(common + ['--resume', '--score_test'])
    cycles = {'c1', 'c2'} if tag in ('eenhanced', 'erelations', 'eseparate') else {'c1'}
    assert not done['skipped_updates'] and set(done['cycles']) == cycles
    _, cfg = train.load_model(tag, 'cpu')
    assert cfg['arch'] == 'e4' and cfg['stats'] == use_stats
    if tag in ('erelations', 'eseparate'):
        assert cfg['cross_relations'] and 'all' in done
    if tag == 'eseparate':
        assert cfg['separate_order_head']
    for split in ('val', 'test', 'val_s2', 'val_s5'):
        pred = pl.read_parquet(C.art(f'e4_{tag}_{split}.parquet'))
        assert pred['score'].is_finite().all()
        assert pred.select('feed_id', 'item_id').n_unique() == pred.height
    first = pl.read_parquet(C.art(f'e4_{tag}_val.parquet'))
    if use_stats:
        aged = pl.read_parquet(C.art(f'e4_{tag}_val_s5.parquet'))
        assert not aged['score'].equals(first['score'])
    train.main(['--predict_e4', tag, '--device', 'cpu', '--workers', '1', '--score_budget', '500'])
    assert pl.read_parquet(C.art(f'e4_{tag}_val.parquet')).equals(first)
    if tag == 'eenhanced':
        source = C.art(f'model_{tag}_c1.pt')
        original = torch.load(source, weights_only=True)
        for optional in ('crosspop', 'metric_dim', 'numeric_encoding', 'time_context', 'future', 'offset'):
            original['cfg'].pop(optional, None)
        torch.save(original, source)
        target = np.load(C.STORE / 'train_0_1' / 'cand.npz')['tgt'].astype(np.float32)
        np.save(C.STORE / 'train_0_1' / 'teacher_local.npy', target)
        tuned = train.main(
            common
            + [
                '--tag',
                'distill',
                '--init_e4',
                str(source),
                '--teacher',
                'local',
                '--kd',
                '0.5',
                '--aux',
                '0.5',
                '--cycles',
                '1',
            ]
        )
        assert not tuned['skipped_updates']


def test_full_ndcg_uses_all_positives_and_pessimistic_ties():
    q = np.ones(45)
    y = np.r_[np.ones(34), np.zeros(11)]
    w = 1 / np.log2(np.arange(2, 47))
    n = C.ndcg_per_feed(q, q, y, pessimistic=True, full_depth=True)
    np.testing.assert_allclose(n[0], w[11:].sum() / w[:34].sum())


def test_gate_saves_first_cycle_and_only_val(env):
    result = train.main(
        [
            '--arch',
            'e4',
            '--train',
            'train_0_1',
            '--tag',
            'egated',
            '--d',
            '24',
            '--heads',
            '4',
            '--layers',
            '1',
            '--decoder_layers',
            '1',
            '--lmax',
            '32',
            '--cycles',
            '2',
            '--max_steps',
            '4',
            '--budget',
            '500',
            '--workers',
            '1',
            '--device',
            'cpu',
            '--cross_relations',
            '--official_eval',
            '--gate',
            '1.01',
            '--score_test',
        ]
    )
    assert result['stopped_by_gate'] == 1.01 and set(result['cycles']) == {'c1'}
    assert C.art('model_egated_c1.pt').exists() and C.art('e4_egated_val.parquet').exists()
    assert not C.art('e4_egated_test.parquet').exists()


def test_crosspop_uses_other_users_and_scores_both_folds(env, tmp_path):
    import polars as pl

    users = np.array([1, 2, 1], np.int32)
    feed = np.array([10, 11, 12])
    last = latest_ids(feed, users, np.array([100, 100, 200]))
    assert last.tolist() == [11, 12]
    raw = pl.DataFrame(
        {
            'feed_id': feed,
            'user_id': users,
            'history__item_id': [[99], [77], [77]],
            'history__event_type': [[1], [2], [5]],
        }
    )
    h = histories(raw, last)
    assert h.filter(pl.col('item') == 99).is_empty()
    assert h['history'].sum() == 2 and h['events2to4'].sum() == h['events5plus'].sum() == 1
    g = half(np.arange(1, 20))
    two = np.array([np.flatnonzero(g == k)[0] + 1 for k in (0, 1)])
    counts = impressions(np.array([7, 7]), np.array([1, 0]), half(two)).sort('half')
    assert counts['clicks'].to_list() == [1, 0]
    np.savez(tmp_path / 'feeds.npz', user_id=two, c_off=[0, 1, 2])
    np.savez(tmp_path / 'cand.npz', item=[7, 7])
    tables = [(np.array([7]), np.full((1, 6), k + 1, np.float16)) for k in (0, 1)]
    write_cache(tmp_path, tables, True)
    np.testing.assert_array_equal(np.load(tmp_path / 'crosspop.npy')[:, 0], [2, 1])
    write_cache(tmp_path, tables, False)
    np.testing.assert_array_equal(np.load(tmp_path / 'crosspop.npy')[:, 0], [1, 1])
    np.testing.assert_array_equal(np.load(tmp_path / 'crosspop_alt.npy')[:, 0], [2, 2])

    build_crosspop(chunk=1)
    st = E4Store(C.STORE / 'val', 32, crosspop=True)
    batch = st.batch(np.arange(4), 'cpu')
    assert st.n_x == 11 and batch['xc'].shape == batch['xc_alt'].shape
    model = E4(n_x=11, d=24, heads=4, layers=1, decoder_layers=1, lmax=32, dropout=0).eval()
    with torch.no_grad():
        want = (model(batch) + model({**batch, 'xc': batch['xc_alt']})) / 2
    all_scores = train.score_store(model, st, torch.device('cpu'), workers=1)
    np.testing.assert_allclose(all_scores[: st.c_off[4]], want[batch['c_valid']].numpy(), atol=2e-5)


def test_geometry_time_context_and_checkpoint(env):
    st = E4Store(C.STORE / 'val', 32)
    b = st.batch(np.arange(8), 'cpu')
    cfg = dict(
        n_x=5,
        d=24,
        heads=4,
        layers=1,
        decoder_layers=1,
        lmax=32,
        dropout=0,
        metrics=4,
        metric_dim=8,
        metric_bias=True,
        numeric_encoding=True,
        slate_geometry=True,
        cross_relations=True,
        time_context=True,
    )
    model = E4(**cfg)
    assert model.metric.shape == (4, 128, 8) and not torch.equal(model.metric[0], model.metric[1])
    x = model(b)
    x[b['c_valid']].square().mean().backward()
    assert torch.isfinite(x).all() and torch.isfinite(model.metric.grad).all()
    assert (model.metric.grad.abs().sum((1, 2)) > 0).all()
    assert model.calendar.weight.grad.abs().sum() > 0
    timestamp = b['timestamp']
    torch.testing.assert_close(calendar_phase(timestamp), calendar_phase(timestamp + 7 * 86400))
    loaded = E4.from_cfg(model.cfg)
    loaded.load_state_dict(model.state_dict())
    torch.testing.assert_close(loaded(b), x)


def test_calibrated_e4_masks_context_and_trains_order_head(env):
    st = E4Store(C.STORE / 'val', 32)
    model = E4(
        n_x=5,
        d=24,
        heads=4,
        layers=1,
        decoder_layers=1,
        lmax=32,
        dropout=0,
        metrics=4,
        metric_dim=8,
        numeric_encoding=True,
        time_context=True,
        cross_relations=True,
        calibrated=True,
    ).eval()
    b = st.batch(np.arange(8), 'cpu')
    s, order = model(b, return_aux=True)
    single = model(st.batch(np.array([0]), 'cpu'))
    torch.testing.assert_close(single[0], s[0, : st.M[0]], atol=2e-5, rtol=2e-5)
    valid = b['c_valid']
    (s[valid].square().mean() + order[valid].square().mean()).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.aux_out.parameters())
