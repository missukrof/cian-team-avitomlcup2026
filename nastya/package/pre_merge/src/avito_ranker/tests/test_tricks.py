import math

import numpy as np
import pytest
import torch
from click.testing import CliRunner

from avito_ranker.nn.ranker import listwise_loss, load_ranker_checkpoint
from avito_ranker.nn.tricks import (
    clean_list_mask,
    click_loss,
    feed_weights,
    hard_negative_logw,
    lambda_pair_loss,
    listwise_terms,
    rdrop_kl,
    trick_tag,
    tricks_hparams,
    tricks_on,
    truncate_history,
)
from tests.test_numeric import _cli_setup


def _lse(*xs):
    return math.log(sum(math.exp(x) for x in xs))


def _batch():
    s = torch.tensor([[2.0, 0.5, 1.0, -1.0, 9.0], [0.3, 1.2, -0.4, 0.0, 0.0]])
    target = torch.tensor([[1, 0, 1, 0, 0], [0, 1, 0, 0, 0]])
    valid = torch.tensor([[True, True, True, True, False], [True, True, True, False, False]])
    return s, target, valid


def test_listwise_terms_default_is_listwise_loss_and_pos_sep_drops_the_other_positives():
    s, target, valid = _batch()
    terms, has = listwise_terms(s, target, valid)
    assert terms[has].mean().item() == pytest.approx(listwise_loss(s, target, valid).item(), rel=1e-6)
    rng = np.random.default_rng(0)
    r = torch.tensor(rng.normal(size=(3, 7)), dtype=torch.float32)
    t = torch.tensor(rng.integers(0, 2, size=(3, 7)))
    v = torch.ones(3, 7, dtype=torch.bool)
    assert listwise_terms(r, t, v)[0][listwise_terms(r, t, v)[1]].mean().item() == pytest.approx(
        listwise_loss(r, t, v).item(), rel=1e-6
    )
    sep, _ = listwise_terms(s, target, valid, pos_sep=True)
    want0 = ((_lse(2.0, 0.5, -1.0) - 2.0) + (_lse(1.0, 0.5, -1.0) - 1.0)) / 2
    assert sep[0].item() == pytest.approx(want0, rel=1e-6)
    assert sep[1].item() == pytest.approx(terms[1].item(), rel=1e-6)


def test_hard_negatives_are_those_closer_to_the_history_than_the_best_positive():
    _, target, valid = _batch()
    col = torch.tensor([[0.4, 0.9, 0.6, 0.5, 5.0], [0.1, 0.2, 0.3, 9.0, 9.0]])
    lw = hard_negative_logw(col, target, valid, 1.0)
    want = torch.tensor([[0, math.log(2), 0, 0, 0], [0, 0, math.log(2), 0, 0]])
    assert torch.allclose(lw, want.float())
    s, _, _ = _batch()
    terms, _ = listwise_terms(s, target, valid, neg_logw=lw)
    want1 = _lse(0.3, 1.2, -0.4 + math.log(2)) - 1.2
    assert terms[1].item() == pytest.approx(want1, rel=1e-6)


def test_clean_lists_drop_only_negatives_below_the_deepest_click():
    _, target, valid = _batch()
    pos_rel = torch.tensor([[0.1, 0.2, 0.5, 0.8, 0.0], [0.4, 0.3, 0.9, 0.0, 0.0]])
    m = clean_list_mask(valid, target, pos_rel)
    assert m.tolist() == [[True, True, True, False, False], [False, True, False, False, False]]
    none = clean_list_mask(valid, torch.zeros_like(target), pos_rel)
    assert torch.equal(none, valid)


def test_lambda_pair_loss_hand_value_gradient_and_empty_batch():
    s = torch.tensor([[0.0, 1.0]], requires_grad=True)
    target, valid = torch.tensor([[1, 0]]), torch.ones(1, 2, dtype=torch.bool)
    loss = lambda_pair_loss(s, target, valid)
    assert loss.item() == pytest.approx(math.log1p(math.exp(1.0)), rel=1e-6)
    loss.backward()
    assert s.grad[0, 0] < 0 < s.grad[0, 1]
    z = torch.zeros(1, 3, requires_grad=True)
    out = lambda_pair_loss(z, torch.zeros(1, 3, dtype=torch.long), torch.ones(1, 3, dtype=torch.bool))
    assert out.item() == 0.0
    s3 = torch.tensor([[0.0, 3.0, 2.0, -5.0]])
    w_loss = lambda_pair_loss(s3, torch.tensor([[1, 0, 0, 0]]), torch.ones(1, 4, dtype=torch.bool))
    d = [abs(1 / math.log2(3 + 1) - 1 / math.log2(r + 1)) for r in (1, 2, 4)]
    l = [math.log1p(math.exp(x)) for x in (3.0, 2.0, -5.0)]
    assert w_loss.item() == pytest.approx(sum(a * b for a, b in zip(d, l)) / sum(d), rel=1e-5)


def test_history_truncation_keeps_the_newest_events():
    hv = torch.ones(4, 6, dtype=torch.bool)
    b = {'h_valid': hv, 'h_e': torch.ones(4, 6, 3)}
    gen = torch.Generator().manual_seed(0)
    assert truncate_history(b, 0.0, gen) is b
    out = truncate_history(b, 1.0, gen)
    for row in out['h_valid']:
        k = int(row.sum())
        assert 0 <= k <= 5 and bool(row[6 - k :].all()) and not bool(row[: 6 - k].any())
    assert torch.equal(out['h_e'].sum(-1) > 0, out['h_valid'])
    assert bool(b['h_valid'].all())


def test_feed_weights_and_the_weighted_click_loss():
    s, target, valid = _batch()
    tr = tricks_hparams({'recency_tau': 2.0})
    w = feed_weights(s, target, valid, torch.tensor([10.0, 8.0]), tr, last_day=10.0)
    assert torch.allclose(w, torch.tensor([1.0, math.exp(-1.0)]))
    b = {
        'target': target,
        'valid': valid,
        'feeds': torch.tensor([0, 1]),
        'pos_rel': torch.zeros(2, 5),
        'x': torch.zeros(2, 5, 1),
    }
    terms, _ = listwise_terms(s, target, valid)
    got = click_loss(s, b, tr, torch.tensor([10.0, 8.0]), 10.0)
    assert got.item() == pytest.approx(((terms[0] + math.exp(-1.0) * terms[1]) / (1 + math.exp(-1.0))).item(), rel=1e-6)
    off = tricks_hparams({})
    assert click_loss(s, b, off).item() == pytest.approx(listwise_loss(s, target, valid).item(), rel=1e-6)
    f = feed_weights(s, target, valid, None, tricks_hparams({'feed_focal': 1.0}), 0.0)
    p = torch.softmax(s.masked_fill(~valid, -1e4), -1)
    assert f[1].item() == pytest.approx(1 - p[1, 1].item(), rel=1e-6)


def test_ndcg_weight_is_n_over_idcg_and_combines_with_recency():
    s, target, valid = _batch()
    n = ((target > 0) & valid).sum(-1)
    idcg = [sum(1 / math.log2(k + 2) for k in range(int(c))) for c in n]
    w = feed_weights(s, target, valid, None, tricks_hparams({'ndcg_weight': True}), 0.0)
    assert torch.allclose(w, torch.tensor([float(c) / i if c else 1.0 for c, i in zip(n, idcg)]))
    both = feed_weights(
        s, target, valid, torch.tensor([10.0, 8.0]), tricks_hparams({'ndcg_weight': True, 'recency_tau': 2.0}), 10.0
    )
    assert torch.allclose(both, w * torch.tensor([1.0, math.exp(-1.0)]))
    assert trick_tag(tricks_hparams({'ndcg_weight': True})) == '_nw'


def test_rdrop_kl_is_zero_for_equal_passes_and_positive_otherwise():
    s, _, valid = _batch()
    assert rdrop_kl(s, s, valid).item() == pytest.approx(0.0, abs=1e-7)
    assert rdrop_kl(s, s + torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0]] * 2), valid).item() > 0


def test_hparams_validation_and_tags():
    assert not tricks_on(tricks_hparams({})) and trick_tag(tricks_hparams({})) == ''
    tr = tricks_hparams(
        {
            'clean_lists': True,
            'hard_neg_weight': 1.0,
            'pos_sep': True,
            'lambda_weight': 0.5,
            'recency_tau': 7.0,
            'feed_focal': 1.0,
            'hist_trunc': 0.3,
            'rdrop': 1.0,
        }
    )
    assert trick_tag(tr) == '_cl_hn1_ps_lam0.5_rec7_ff1_ht0.3_rd1'
    assert trick_tag(tricks_hparams({'hard_neg_weight': -0.5})) == '_hn-0.5'
    for bad in ({'rdrop': -1.0}, {'hist_trunc': 1.5}, {'nope': 1}, {'hard_neg_weight': -1.0}):
        with pytest.raises(ValueError):
            tricks_hparams(bad)


def test_nn_train_tricks_are_off_by_default_tagged_and_recorded(tmp_path):
    from avito_ranker.cli import main

    out, cfg = _cli_setup(tmp_path)
    args = ['--config', str(cfg), 'nn-train', '--label', 'T', '--history', '--epochs', '1', '--pos-mode', 'tower']
    r = CliRunner().invoke(
        main,
        args
        + [
            '--clean-lists',
            '--hard-neg-weight',
            '1',
            '--hard-neg-col',
            'x1',
            '--pos-sep',
            '--lambda-weight',
            '0.5',
            '--recency-tau',
            '7',
            '--feed-focal',
            '1',
            '--hist-trunc',
            '0.3',
            '--rdrop',
            '1',
        ],
    )
    assert r.exit_code == 0, r.output
    stem = 'T_b_hist_tower_cl_hn1x1_ps_lam0.5_rec7_ff1_ht0.3_rd1_s0'
    hp, _ = load_ranker_checkpoint(out / f'{stem}.pt')
    assert hp['tricks']['rdrop'] == 1.0 and hp['tricks']['hard_neg_col'] == 'x1'
    assert (out / f'{stem}_val.parquet').exists() and 'tricks clean_lists' in r.output
    r = CliRunner().invoke(main, args)
    assert r.exit_code == 0, r.output
    hp0, _ = load_ranker_checkpoint(out / 'T_b_hist_tower_s0.pt')
    assert 'tricks' not in hp0
    r = CliRunner().invoke(main, args + ['--hard-neg-weight', '1', '--hard-neg-col', 'no_such_column'])
    assert r.exit_code != 0
    r = CliRunner().invoke(
        main, ['--config', str(cfg), 'nn-train', '--label', 'T', '--epochs', '1', '--hist-trunc', '0.3']
    )
    assert r.exit_code != 0 and 'hist-trunc' in r.output


def test_skip_test_writes_val_scores_only(tmp_path):
    from avito_ranker.cli import main

    out, cfg = _cli_setup(tmp_path)
    r = CliRunner().invoke(
        main, ['--config', str(cfg), 'nn-train', '--label', 'T', '--history', '--epochs', '1', '--skip-test']
    )
    assert r.exit_code == 0, r.output
    assert (out / 'T_b_hist_s0_val.parquet').exists() and not (out / 'T_b_hist_s0_test.parquet').exists()


def test_val_clicks_train_on_one_half_and_are_recorded(tmp_path):
    from avito_ranker.cli import main

    out, cfg = _cli_setup(tmp_path)
    base = [
        '--config',
        str(cfg),
        'nn-train',
        '--label',
        'T',
        '--history',
        '--epochs',
        '1',
        '--pos-mode',
        'tower',
        '--skip-test',
    ]
    r = CliRunner().invoke(main, base + ['--val-clicks', 'B', '--val-weight', '0.5', '--val-batch-feeds', '4'])
    assert r.exit_code == 0, r.output
    hp, _ = load_ranker_checkpoint(out / 'T_b_hist_tower_vcB0.5b4_s0.pt')
    assert (hp['val_clicks'], hp['val_weight'], hp['val_batch_feeds']) == ('B', 0.5, 4)
    assert 'val-B clicks' in r.output
    r = CliRunner().invoke(main, base + ['--val-clicks', 'A', '--val-weight', '0'])
    assert r.exit_code != 0


def test_pos_marg_is_minus_log_of_the_mass_on_the_clicks_and_equals_the_plain_loss_for_one_click():
    s, target, valid = _batch()
    marg, has = listwise_terms(s, target, valid, pos_marg=True)
    plain, _ = listwise_terms(s, target, valid)
    lse0 = _lse(2.0, 0.5, 1.0, -1.0)
    assert marg[0].item() == pytest.approx(lse0 - _lse(2.0, 1.0), rel=1e-6)
    assert marg[0].item() < plain[0].item()
    assert marg[1].item() == pytest.approx(plain[1].item(), rel=1e-6)
    none = torch.zeros_like(target)
    m0, h0 = listwise_terms(s, none, valid, pos_marg=True)
    assert not bool(h0.any()) and torch.all(m0 == 0)

    x = s.clone().requires_grad_(True)
    listwise_terms(x, target, valid, pos_marg=True)[0][0].backward()
    g = x.grad[0]
    assert g[0] < g[2] < 0 and g[1] > 0 and g[3] > 0 and g[4] == 0
    with pytest.raises(ValueError):
        listwise_terms(s, target, valid, pos_sep=True, pos_marg=True)
    with pytest.raises(ValueError):
        tricks_hparams({'pos_sep': True, 'pos_marg': True})


def test_truncated_positives_drop_the_hardest_share_of_the_batch_clicks_out_of_every_denominator():
    from avito_ranker.nn.tricks import drop_share, truncated_positives

    s = torch.tensor([[2.0, 0.5, -3.0, -1.0, 0.0], [0.3, 1.2, -0.4, 4.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]])
    target = torch.tensor([[1, 0, 1, 0, 0], [0, 1, 0, 1, 0], [0, 0, 1, 0, 0]])
    valid = torch.tensor([[True] * 4 + [False], [True] * 4 + [False], [True] * 3 + [False] * 2])
    lse = [_lse(2.0, 0.5, -3.0, -1.0), _lse(0.3, 1.2, -0.4, 4.0), _lse(1.0, 0.0, 0.0)]
    ce = {(0, 0): lse[0] - 2.0, (0, 2): lse[0] + 3.0, (1, 1): lse[1] - 1.2, (1, 3): lse[1] - 4.0, (2, 2): lse[2] - 0.0}
    hardest = sorted(ce, key=ce.get, reverse=True)
    drop, st = truncated_positives(s, target, valid, 0.4)
    assert st['clicks'] == 5 and st['dropped'] == 2
    assert {tuple(i) for i in drop.nonzero().tolist()} == set(hardest[:2])
    assert st['loss_dropped'] == pytest.approx(np.mean([ce[k] for k in hardest[:2]]), rel=1e-5)
    assert st['loss_kept'] == pytest.approx(np.mean([ce[k] for k in hardest[2:]]), rel=1e-5)
    assert not bool(truncated_positives(s, target, valid, 0.0)[0].any())

    tr = tricks_hparams({'drop_rate': 0.4, 'drop_warm': 0.0})
    b = {'target': target, 'valid': valid}
    got = click_loss(s, b, tr, progress=0.5)
    keep = valid & ~drop
    terms, has = listwise_terms(s, target, keep)
    assert got.item() == pytest.approx(terms[has].mean().item(), rel=1e-6)
    assert int(has.sum()) == 3 - sum(1 for f in range(3) if all(k in hardest[:2] for k in ce if k[0] == f))

    tw = tricks_hparams({'drop_rate': 0.2, 'drop_warm': 0.25})
    assert (
        drop_share(tw, 0.0) == 0.0
        and drop_share(tw, 0.125) == pytest.approx(0.1)
        and drop_share(tw, 0.9) == pytest.approx(0.2)
    )
    assert click_loss(s, b, tw, progress=0.0).item() == pytest.approx(listwise_loss(s, target, valid).item(), rel=1e-6)
    stats: dict = {}
    click_loss(s, b, tricks_hparams({'drop_rate': 0.4}), progress=1.0, stats=stats)
    assert stats['dropped'] == 2


def test_ndcg_weight_keeps_the_original_click_count_under_truncation():
    from avito_ranker.nn.tricks import truncated_positives

    s = torch.tensor([[2.0, -3.0, 0.5, 0.0], [1.0, 0.0, 0.2, 0.0]])
    target = torch.tensor([[1, 1, 0, 0], [1, 0, 0, 0]])
    valid = torch.ones(2, 4, dtype=torch.bool)
    tr = tricks_hparams({'drop_rate': 0.34, 'drop_warm': 0.0, 'ndcg_weight': True})
    drop, _ = truncated_positives(s, target, valid, 0.34)
    assert drop[0, 1] and int(drop.sum()) == 1
    terms, has = listwise_terms(s, target, valid & ~drop)
    w = torch.tensor([2 / (1 + 1 / math.log2(3)), 1.0])
    want = (terms * w).sum() / w.sum()
    assert click_loss(s, {'target': target, 'valid': valid}, tr).item() == pytest.approx(want.item(), rel=1e-6)


def test_stage_p_hparams_tags_and_cli(tmp_path):
    from avito_ranker.cli import main

    assert trick_tag(tricks_hparams({'pos_marg': True})) == '_pm'
    assert trick_tag(tricks_hparams({'drop_rate': 0.1})) == '_dr0.1'
    assert trick_tag(tricks_hparams({'drop_rate': 0.1, 'drop_warm': 0.5})) == '_dr0.1w0.5'
    assert not tricks_on(tricks_hparams({'drop_warm': 0.5}))
    for bad in ({'drop_rate': 0.5}, {'drop_rate': -0.1}, {'drop_warm': 1.5}):
        with pytest.raises(ValueError):
            tricks_hparams(bad)
    out, cfg = _cli_setup(tmp_path)
    args = ['--config', str(cfg), 'nn-train', '--label', 'T', '--history', '--epochs', '1', '--pos-mode', 'tower']
    r = CliRunner().invoke(main, args + ['--pos-marg', '--drop-rate', '0.1'])
    assert r.exit_code == 0, r.output
    hp, _ = load_ranker_checkpoint(out / 'T_b_hist_tower_pm_dr0.1_s0.pt')
    assert hp['tricks']['pos_marg'] is True and hp['tricks']['drop_rate'] == 0.1 and hp['tricks']['drop_warm'] == 0.25
    assert 'pos_marg' in r.output and 'drop_rate 0.1' in r.output
    import json

    log = json.loads((out / 'T_b_hist_tower_pm_dr0.1_s0_log.json').read_text())
    drops = [e['drop'] for e in log if isinstance(e, dict) and 'drop' in e]
    assert drops and all(0.0 <= d['share'] < 0.1 for d in drops), 'the truncation counts are logged at the evaluations'
    r = CliRunner().invoke(main, args + ['--ndcg-weight'])
    assert r.exit_code == 0 and (out / 'T_b_hist_tower_nw_s0.pt').exists(), r.output
    assert CliRunner().invoke(main, args + ['--pos-marg', '--pos-sep']).exit_code == 2
    assert CliRunner().invoke(main, args + ['--drop-warm', '0.5']).exit_code == 2
    assert CliRunner().invoke(main, args + ['--drop-rate', '0.6']).exit_code == 2


def test_stage_p_losses_train_with_the_full_recipe_kd_tower_aux_and_ema():
    from avito_ranker.nn.ranker import train_ranker
    from tests.test_distill import _oracle
    from tests.test_nn_ranker import _toy_store

    train, val = _toy_store(160, seed=4), _toy_store(40, seed=5)
    feeds = np.arange(val.n_feeds)
    common = dict(
        d=8,
        hidden=(16,),
        dropout=0.0,
        epochs=2,
        batch_feeds=40,
        lr=3e-3,
        eval_every=2,
        device='cpu',
        seed=0,
        position={'pos_mode': 'tower', 'pos_dropout': 0.3, 'aux_weight': 0.5},
        averaging={'ema_decays': [0.9995], 'final': 'last'},
        distill={'teacher': 'o', 'kd_weight': 0.5, 'kd_target': 'relevance'},
        teacher_logp=_oracle(train),
    )
    for tr in ({'ndcg_weight': True}, {'pos_marg': True}, {'drop_rate': 0.1}):
        _, res = train_ranker(train, val, feeds[:10], {'all': feeds}, [0.0], tricks=tr, **common)
        assert np.isfinite(res['val_scores']).all(), tr
        if 'drop_rate' in tr:
            shares = [e['drop']['share'] for e in res['log'] if 'drop' in e]
            assert shares and shares[0] < shares[-1] <= 0.1 and shares[-1] > 0.08, shares


def test_teacher_focal_weighs_the_feeds_the_teacher_gets_wrong():
    s, target, valid = _batch()
    teacher = torch.log_softmax(torch.tensor([[5.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 5.0]]), -1)
    tr = tricks_hparams({'teacher_focal': 1.0})
    w = feed_weights(s, target, valid, None, tr, 0.0, teacher)
    q = torch.softmax(teacher.masked_fill(~valid, -1e4), -1)
    mass = (q * ((target > 0) & valid).float()).sum(-1)
    assert torch.allclose(w, (1 - mass).clamp(min=0.1)), (w, mass)
    w2 = feed_weights(
        s, target, valid, None, tricks_hparams({'teacher_focal': 2.0, 'teacher_focal_floor': 0.5}), 0.0, teacher
    )
    assert torch.allclose(w2, (1 - mass).clamp(min=0.5) ** 2)
    with pytest.raises(ValueError):
        feed_weights(s, target, valid, None, tr, 0.0, None)
    b = {
        'target': target,
        'valid': valid,
        'feeds': torch.tensor([0, 1]),
        'pos_rel': torch.zeros(2, 5),
        'x': torch.zeros(2, 5, 1),
        'teacher': teacher,
    }
    terms, _ = listwise_terms(s, target, valid)
    got = click_loss(s, b, tr)
    assert got.item() == pytest.approx(((terms * w).sum() / w.sum()).item(), rel=1e-6)
    assert click_loss(s, b, tricks_hparams({})).item() == pytest.approx(
        listwise_loss(s, target, valid).item(), rel=1e-6
    )
    assert (
        trick_tag(tr) == '_tf1'
        and trick_tag(tricks_hparams({'teacher_focal': 2.0, 'teacher_focal_floor': 0.3})) == '_tf2f0.3'
    )
    assert not tricks_on(tricks_hparams({'teacher_focal_floor': 0.3}))
    for bad in (
        {'teacher_focal': -1.0},
        {'teacher_focal': 1.0, 'teacher_focal_floor': 0.0},
        {'teacher_focal_floor': 1.5},
    ):
        with pytest.raises(ValueError):
            tricks_hparams(bad)


def test_teacher_focal_trains_with_the_kd_recipe_and_refuses_without_a_teacher():
    from avito_ranker.nn.ranker import train_ranker
    from tests.test_distill import _oracle
    from tests.test_nn_ranker import _toy_store

    train, val = _toy_store(160, seed=4), _toy_store(40, seed=5)
    feeds = np.arange(val.n_feeds)
    common = dict(
        d=8,
        hidden=(16,),
        dropout=0.0,
        epochs=2,
        batch_feeds=40,
        lr=3e-3,
        eval_every=2,
        device='cpu',
        seed=0,
        position={'pos_mode': 'tower', 'pos_dropout': 0.3, 'aux_weight': 0.5},
        averaging={'ema_decays': [0.9995], 'final': 'last'},
    )
    _, res = train_ranker(
        train,
        val,
        feeds[:10],
        {'all': feeds},
        [0.0],
        tricks={'teacher_focal': 1.0},
        distill={'teacher': 'o', 'kd_weight': 0.5, 'kd_target': 'relevance'},
        teacher_logp=_oracle(train),
        **common,
    )
    assert np.isfinite(res['val_scores']).all()
    _, ref = train_ranker(
        train,
        val,
        feeds[:10],
        {'all': feeds},
        [0.0],
        tricks={},
        distill={'teacher': 'o', 'kd_weight': 0.5, 'kd_target': 'relevance'},
        teacher_logp=_oracle(train),
        **common,
    )
    assert not np.allclose(res['val_scores'], ref['val_scores']), 'the weights must change the training'
    with pytest.raises(ValueError):
        train_ranker(train, val, feeds[:10], {'all': feeds}, [0.0], tricks={'teacher_focal': 1.0}, **common)


def test_teacher_focal_cli_option_tags_the_run(tmp_path):
    from avito_ranker.cli import main

    out, cfg = _cli_setup(tmp_path)
    args = ['--config', str(cfg), 'nn-train', '--label', 'T', '--history', '--epochs', '1', '--pos-mode', 'tower']
    r = CliRunner().invoke(main, args + ['--teacher-focal', '1'])
    assert r.exit_code != 0, 'without a KD teacher the option is refused'
    assert CliRunner().invoke(main, args + ['--teacher-focal-floor', '0']).exit_code != 0
