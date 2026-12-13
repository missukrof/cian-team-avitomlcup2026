import numpy as np
import polars as pl
import pytest
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v8 import train
from avito_ranker_v8.e4 import E4Store
from avito_ranker_v8.joint import N_TYPES, JointRanker, TypedRelationBias, token_types

CFG = dict(
    n_x=5,
    d=24,
    heads=4,
    layers=2,
    lmax=32,
    dropout=0,
    metrics=2,
    metric_dim=8,
    numeric_encoding=True,
    time_context=True,
    calibrated=True,
)


def model(**extra):
    torch.manual_seed(3)
    return JointRanker(**{**CFG, **extra}).eval()


def test_scores_ignore_batch_padding_and_candidate_order(env):
    st = E4Store(C.STORE / 'val', 32)
    assert st.n_x == 5 and st.stats is None and st.crosspop is None
    net = model()
    with torch.no_grad():
        net.category_head.weight.fill_(0.05)
        net.relations.offset.normal_(0, 0.3)
        batch = net(st.batch(np.arange(10), 'cpu'))
        for i in (0, 1, 5):
            alone = net(st.batch(np.array([i]), 'cpu'))
            torch.testing.assert_close(alone[0], batch[i, : st.M[i]], atol=2e-5, rtol=2e-5)
        one = st.batch(np.array([5]), 'cpu')
        perm = torch.arange(st.M[5] - 1, -1, -1)
        expected = net(one)[:, perm]
        for field in ('c_valid', 'c_emb', 'c_has', 'c_cat', 'xc', 'pos', 'tgt'):
            one[field] = one[field][:, perm]
        torch.testing.assert_close(net(one), expected, atol=2e-5, rtol=2e-5)


def test_typed_blocks_match_a_per_pair_loop():
    torch.manual_seed(0)
    sizes = (1, 3, 4)
    bias = TypedRelationBias(layers=2, heads=2, channels=5)
    with torch.no_grad():
        bias.weight.normal_()
        bias.offset.normal_()
    rel = torch.randn(2, sum(sizes), sum(sizes), 5)
    out = bias.layer(bias(rel, sizes), 1)
    types = token_types(sizes[1], sizes[2], 'cpu')
    for i in range(sum(sizes)):
        for j in range(sum(sizes)):
            pair = types[i] * N_TYPES + types[j]
            want = rel[:, i, j] @ bias.weight[1, pair].T + bias.offset[1, pair]
            torch.testing.assert_close(out[:, :, i, j], want)
    empty = bias.layer(bias(torch.randn(1, 5, 5, 5), (1, 0, 4)), 0)
    assert empty.shape == (1, 2, 5, 5)


def test_typed_equals_shared_when_pairs_are_tied(env):
    st = E4Store(C.STORE / 'val', 32)
    b = st.batch(np.arange(6), 'cpu')
    shared, typed = model(relation_form='shared'), model()
    with torch.no_grad():
        shared.relations.weight.normal_(0, 0.5)
        shared.relations.offset.normal_(0, 0.5)
    state = shared.state_dict()
    for name in ('relations.weight', 'relations.offset'):
        state[name] = state[name].repeat_interleave(N_TYPES * N_TYPES, dim=1)
    typed.load_state_dict(state)
    with torch.no_grad():
        torch.testing.assert_close(typed(b), shared(b), atol=1e-5, rtol=1e-5)


def test_history_states_read_the_feed(env):
    st = E4Store(C.STORE / 'val', 32)
    i = int(np.flatnonzero(st.h_off[1:] - st.h_off[:-1] > 3)[0]) if hasattr(st, 'h_off') else 5
    b = st.batch(np.array([i]), 'cpu')
    assert b['h_valid'].any()
    net = model()
    seen = {}
    net.blocks[-1].register_forward_hook(
        lambda m, inp, out: seen.__setitem__('h', out[:, 1 : 1 + b['h_valid'].shape[1]].clone())
    )
    with torch.no_grad():
        net(b)
        before = seen['h']
        changed = dict(b, c_emb=b['c_emb'].flip(-1))
        net(changed)
    assert not torch.allclose(before, seen['h'])


def test_gradients_reach_every_pair_type_metrics_and_heads(env):
    st = E4Store(C.STORE / 'val', 32)
    b = st.batch(np.arange(10), 'cpu')
    net = model().train()
    s, order = net(b, return_aux=True)
    valid = b['c_valid']
    (s[valid].square().mean() + order[valid].square().mean()).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
    g = net.relations.weight.grad
    assert (g.abs().sum((0, 2, 3)) > 0).all(), 'a token-type pair receives no gradient'
    assert (g[..., 3:].abs().sum() > 0) and (net.metric.grad.abs().sum((1, 2)) > 0).all()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in net.aux_out.parameters())


def test_no_statistic_inputs_and_config_roundtrip(env):
    net = model()
    loaded = JointRanker.from_cfg(net.cfg)
    loaded.load_state_dict(net.state_dict())
    assert net.cfg['arch'] == 'jx' and net.cfg['decoder_layers'] == 0 and len(net.decoder) == 0
    st = E4Store(C.STORE / 'val', 32)
    b = st.batch(np.arange(4), 'cpu')
    with torch.no_grad():
        torch.testing.assert_close(loaded(b), net(b))
    with pytest.raises(ValueError):
        JointRanker(**{**CFG, 'calibrated': False})
    with pytest.raises(ValueError):
        JointRanker(**{**CFG, 'nearest': 4})


def test_training_resume_and_member_files(env):
    common = [
        '--arch',
        'jx',
        '--train',
        'train_0_1',
        '--train',
        'train_1_2',
        '--tag',
        'jxs',
        '--calibrated',
        '--numeric_encoding',
        '--time_context',
        '--metrics',
        '2',
        '--metric_dim',
        '8',
        '--lmax',
        '32',
        '--d',
        '24',
        '--heads',
        '4',
        '--layers',
        '2',
        '--click_form',
        'vs_negatives',
        '--aux',
        '5',
        '--aux_form',
        'listsm',
        '--pos_dropout',
        '1',
        '--cdrop',
        '0.5',
        '--budget',
        '600',
        '--score_budget',
        '600',
        '--cycles',
        '2',
        '--continuous_lr',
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
        '--official_eval',
        '--bf16_seeded_eval',
    ]
    assert train.main(common + ['--stop_at', '4']) == {'stopped_at': 4}
    done = train.main(common + ['--resume', '--score_test'])
    assert not done['skipped_updates'] and set(done['cycles']) == {'c1', 'c2'} and 'all' in done
    net, cfg = train.load_model('jxs', 'cpu')
    assert isinstance(net, JointRanker) and cfg['arch'] == 'jx' and not cfg['stats'] and not cfg['crosspop']
    val = pl.read_parquet(C.art('jx_jxs_val.parquet'))
    for split in ('test', 'val_s2', 'val_s5'):
        pred = pl.read_parquet(C.art(f'jx_jxs_{split}.parquet'))
        assert pred['score'].is_finite().all()
        assert pred.select('feed_id', 'item_id').n_unique() == pred.height
    assert pl.read_parquet(C.art('jx_jxs_val_s5.parquet')).equals(val)
    train.main(['--predict_e4', 'jxs', '--device', 'cpu', '--workers', '1', '--score_budget', '600'])
    again = pl.read_parquet(C.art('jx_jxs_val.parquet'))
    assert again.select('feed_id', 'item_id').equals(val.select('feed_id', 'item_id'))
    np.testing.assert_allclose(again['score'].to_numpy(), val['score'].to_numpy(), atol=1e-6)


@pytest.mark.parametrize(
    'bad',
    [
        ['--metrics', '2', '--metric_dim', '8'],
        ['--calibrated', '--metrics', '2'],
        ['--calibrated', '--metrics', '2', '--metric_dim', '8', '--nearest', '4'],
    ],
)
def test_cli_rejects_incompatible_jx_flags(env, bad):
    with pytest.raises(SystemExit):
        train.main(['--arch', 'jx', '--train', 'train_0_1', '--device', 'cpu'] + bad)


def test_user_half_trains_on_one_fold_and_scores_the_other(env):
    args = [
        '--arch',
        'jx',
        '--train',
        'train_0_1',
        '--train',
        'train_1_2',
        '--tag',
        'jxh',
        '--calibrated',
        '--numeric_encoding',
        '--time_context',
        '--metrics',
        '2',
        '--metric_dim',
        '8',
        '--lmax',
        '32',
        '--d',
        '24',
        '--heads',
        '4',
        '--layers',
        '2',
        '--click_form',
        'vs_negatives',
        '--aux',
        '5',
        '--budget',
        '600',
        '--score_budget',
        '600',
        '--cycles',
        '1',
        '--max_steps',
        '3',
        '--warmup',
        '1',
        '--workers',
        '1',
        '--device',
        'cpu',
        '--user_half',
        '0',
        '--score_test',
    ]
    train.main(args)
    net, _ = train.load_model('jxh', 'cpu')
    for tag in ('train_0_1', 'train_1_2'):
        st = E4Store(C.STORE / tag, 32)
        fold = train.train_fold(st)
        assert 0 < (fold == 0).sum() < st.n
        oof = pl.read_parquet(C.art(f'jx_jxh_oof_{tag}.parquet'))
        want = set(np.asarray(st.feed_id)[fold == 1].tolist())
        assert set(oof['feed_id'].unique().to_list()) == want
        assert oof.height == int(st.M[fold == 1].sum()) and oof.select('feed_id', 'item_id').n_unique() == oof.height
        full = train.frame(st, train.score_store(net, st, 'cpu', 'off', 1, 600))
        both = oof.join(full.rename({'score': 'full'}), on=['feed_id', 'item_id'], how='left', validate='1:1')
        np.testing.assert_allclose(both['score'].to_numpy(), both['full'].to_numpy(), atol=1e-5)
        assert oof['target'].sum() > 0
