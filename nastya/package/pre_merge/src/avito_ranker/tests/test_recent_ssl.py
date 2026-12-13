import numpy as np
import pytest
import torch
import torch.nn.functional as F

from avito_ranker.nn import recent_ssl as R
from avito_ranker.nn.histories import HistoryStore
from avito_ranker.nn.ranker import FeedBatcher, HistoryFeedRanker, ranker_from_hparams, train_ranker
from tests.test_nn_ranker import _toy_store


def test_sample_targets_are_novel_recent_and_unique():
    g = torch.Generator().manual_seed(0)
    L = 12
    tok = torch.tensor(
        [
            [-1, -1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            [-1, -1, 1, 2, 3, 4, 5, 6, 7, 8, 3, 3],
            [-1, -1, 1, 2, 3, 4, 5, 6, 7, 8, 11, 11],
            [-1, -1, -1, -1, -1, -1, -1, -1, 1, 2, 3, 4],
        ]
    )
    valid = tok >= 0
    seen_k = set()
    for _ in range(300):
        k, col, ok = R.sample_targets(valid, tok, kmax=4, min_len=8, max_targets=2, gen=g)
        seen_k |= set(k[:3].tolist())
        assert int(k[3]) == 0 and not ok[3].any()
        for r in range(3):
            span = set(range(L - int(k[r]), L))
            kept = set(tok[r, : L - int(k[r])][valid[r, : L - int(k[r])]].tolist())
            ts = [int(tok[r, c]) for c, o in zip(col[r].tolist(), ok[r].tolist()) if o]
            assert all(c in span for c, o in zip(col[r].tolist(), ok[r].tolist()) if o)
            assert not set(ts) & kept and len(ts) == len(set(ts))
            if r == 1:
                assert 3 not in ts
            if r == 2 and 11 in ts:
                assert [c for c, o in zip(col[r].tolist(), ok[r].tolist()) if o and int(tok[r, c]) == 11] == [L - 1]
    assert seen_k == {1, 2, 3, 4}


def test_shift_history_cuts_the_newest_and_right_aligns():
    b = {
        'h_valid': torch.tensor([[False, True, True, True, True]]),
        'h_e': torch.arange(5.0).view(1, 5, 1).expand(1, 5, 2).clone(),
        'h_type': torch.tensor([[0, 1, 2, 3, 4]]),
        'h_source': torch.tensor([[0, 1, 2, 3, 4]]),
        'h_cat': torch.tensor([[0, 1, 2, 3, 4]]),
    }
    out = R.shift_history(b, torch.tensor([2]))
    assert out['h_valid'].tolist() == [[False, False, False, True, True]]
    assert out['h_type'].tolist() == [[0, 0, 0, 1, 2]] and out['h_e'][0, :, 0].tolist() == [0, 0, 0, 1, 2]


def test_pool_draws_same_category_other_rows_no_duplicates():
    g = torch.Generator().manual_seed(1)
    t_e = F.normalize(torch.randn(3, 8), dim=-1)
    p_e = torch.cat([t_e[0:1], F.normalize(torch.randn(30, 8), dim=-1)])
    p_cat = torch.cat([torch.tensor([5]), torch.randint(0, 3, (30,))])
    p_row = torch.cat([torch.tensor([9]), torch.randint(0, 4, (30,))])
    t_cat, t_row = torch.tensor([5, 1, 2]), torch.tensor([0, 1, 2])
    idx, ok = R.sample_from_pool(t_e, t_cat, t_row, p_e, p_cat, p_row, 6, 0.98, g)
    assert not ok[0].any()
    for n in (1, 2):
        chosen = idx[n][ok[n]]
        assert len(set(chosen.tolist())) == len(chosen)
        assert (p_cat[chosen] == t_cat[n]).all() and (p_row[chosen] != t_row[n]).all()
        assert int(ok[n].sum()) == min(6, int(((p_cat == t_cat[n]) & (p_row != t_row[n])).sum()))


def _model(rc, seed=0, L=16):
    torch.manual_seed(seed)
    return HistoryFeedRanker(
        2, d=32, hidden=(32,), dropout=0.0, n_layers=1, n_heads=2, max_hist=L, pos_mode='tower', aux_head=True, rc=rc
    )


def test_head_leaves_init_and_ranking_path_unchanged_and_items_are_isolated():
    plain, head = _model(False), _model(True)
    sp = dict(plain.named_parameters())
    for n, p in head.named_parameters():
        if not n.startswith('rc_head.'):
            assert torch.equal(p, sp[n]), n
    store = _toy_store(12)
    hist = _hist(store, L=16)
    b = FeedBatcher(store, torch.device('cpu'), hist).batch(np.arange(4), pos_fill=0.0)
    plain.eval()
    head.eval()
    assert torch.equal(plain.outputs(b)['score'], head.outputs(b)['score'])
    hb = {c: b[c] for c in ('h_e', 'h_type', 'h_source', 'h_cat', 'h_valid')}
    q_e = F.normalize(torch.randn(4, 6, 128), dim=-1)
    q_cat, q_ok = torch.randint(0, 10, (4, 6)), torch.ones(4, 6, dtype=torch.bool)
    s1 = head.recent_scores(hb, q_e, q_cat, q_ok)
    q2 = q_e.clone()
    q2[:, 3] = F.normalize(torch.randn(4, 128), dim=-1)
    s2 = head.recent_scores(hb, q2, q_cat, q_ok)
    keep = [0, 1, 2, 4, 5]
    assert torch.allclose(s1[:, keep], s2[:, keep], atol=1e-6) and not torch.allclose(s1[:, 3], s2[:, 3])


def _hist(store, L=16, seed=0):
    rng = np.random.default_rng(seed)
    n = store.n_feeds
    tok = rng.integers(0, store.emb.shape[0], (n, L)).astype(np.int32)
    length = rng.integers(12, L + 1, n)
    for i in range(n):
        tok[i, : L - length[i]] = -1
    valid = tok >= 0
    return HistoryStore(
        feed_id=store.feed_id.copy(),
        tok=tok,
        etype=(rng.integers(1, 11, (n, L)) * valid).astype(np.int8),
        source=(rng.integers(0, 20, (n, L)) * valid).astype(np.int8),
        cat=(rng.integers(0, 10, (n, L)) * valid).astype(np.int8),
        length=length.astype(np.int16),
        emb=store.emb,
    )


def _planted_batch(rng, planted, B=64, L=16, n_cat=4, per=60, n_sub=6):
    centre = rng.normal(size=(n_cat, 128))
    sub = rng.normal(size=(n_cat, n_sub, 128))
    item_sub = rng.integers(0, n_sub, (n_cat, per))
    emb = F.normalize(
        torch.tensor(
            0.5 * centre[:, None] + sub[np.arange(n_cat)[:, None], item_sub] + 0.3 * rng.normal(size=(n_cat, per, 128)),
            dtype=torch.float32,
        ),
        dim=-1,
    )
    pref = rng.integers(0, n_sub, (B, n_cat))
    h_tok = np.zeros((B, L), np.int64)
    h_cat = np.zeros((B, L), np.int64)
    for b in range(B):
        for j in range(L):
            c = int(rng.integers(0, n_cat))
            pool = np.flatnonzero(item_sub[c] == pref[b, c]) if planted and rng.random() < 0.9 else np.arange(per)
            h_tok[b, j] = c * per + int(rng.choice(pool))
            h_cat[b, j] = c
    cand_tok = rng.integers(0, n_cat * per, (B, 12))
    flat = emb.view(-1, 128)
    return {
        'h_tok': torch.tensor(h_tok),
        'h_valid': torch.ones(B, L, dtype=torch.bool),
        'h_e': flat[torch.tensor(h_tok)],
        'h_cat': torch.tensor(h_cat),
        'h_type': torch.ones(B, L, dtype=torch.long),
        'h_source': torch.ones(B, L, dtype=torch.long),
        'item_e': flat[torch.tensor(cand_tok)],
        'cat': torch.tensor(cand_tok // per),
        'valid': torch.ones(B, 12, dtype=torch.bool),
    }


def _fit_objective(planted, steps=150):
    torch.manual_seed(0)
    model = _model(True)
    hp = R.rc_hparams({'rc_weight': 1.0, 'rc_min_len': 12, 'rc_frac': 1.0})
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(0)
    rng = np.random.default_rng(0)
    losses = []
    for _ in range(steps):
        loss, n = R.recent_objective(model, _planted_batch(rng, planted), hp, g)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    return float(np.mean(losses[-30:])), float(np.mean(losses[:10]))


def test_planted_preference_is_learned_and_null_is_not():
    end_p, start_p = _fit_objective(True)
    end_n, _ = _fit_objective(False)
    assert start_p > 2.0
    assert end_p < end_n - 0.4 and end_n > 2.2


def test_train_ranker_integration_and_checkpoint_rebuild():
    train, val = _toy_store(96, seed=4), _toy_store(40, seed=5)
    ht, hv = _hist(train, seed=1), _hist(val, seed=2)
    feeds = np.arange(val.n_feeds)
    kw = dict(
        hist_train=ht,
        hist_val=hv,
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
    _, base = train_ranker(train, val, feeds[:10], {'all': feeds}, [0.0], epochs=1, **kw)
    _, zero = train_ranker(train, val, feeds[:10], {'all': feeds}, [0.0], epochs=1, rc={'rc_weight': 0.0}, **kw)
    np.testing.assert_array_equal(base['val_scores'], zero['val_scores'])
    rc = {'rc_weight': 0.5, 'rc_min_len': 12, 'rc_extra_every': 2}
    model, res = train_ranker(train, val, feeds[:10], {'all': feeds}, [0.0], epochs=2, rc=rc, **kw)
    assert any('rc_loss' in r for r in res['log']) and any('rc_val_loss' in r for r in res['log'])
    assert all(np.isfinite(res['val_scores']))
    hp = {
        'n_num': 2,
        'd': 32,
        'dropout': 0.0,
        'layers': 1,
        'heads': 2,
        'history': True,
        'pos_mode': 'tower',
        'aux_head': True,
        'rc': True,
    }
    m2 = ranker_from_hparams(hp, model.state_dict(), max_hist=16)
    assert m2.rc_head is not None
    with pytest.raises(RuntimeError):
        ranker_from_hparams({**hp, 'rc': False}, model.state_dict(), max_hist=16)
    with pytest.raises(ValueError, match='history model'):
        train_ranker(
            train,
            val,
            feeds[:4],
            {'all': feeds},
            [0.0],
            epochs=1,
            rc={'rc_weight': 0.5},
            **{k: v for k, v in kw.items() if k not in ('hist_train', 'hist_val')},
        )
    with pytest.raises(ValueError, match='bad recent'):
        R.rc_hparams({'rc_weight': 1.0, 'rc_min_len': 5})


def test_targets_with_a_content_duplicate_in_the_kept_history_are_dropped():
    rng = np.random.default_rng(3)
    B, L = 8, 16
    e = F.normalize(torch.tensor(rng.normal(size=(B, L, 128)), dtype=torch.float32), dim=-1)
    twin = e.clone()
    twin[:, L - 4 :] = e[:, :4]
    tok = torch.arange(B * L).view(B, L)
    base = {
        'h_tok': tok,
        'h_valid': torch.ones(B, L, dtype=torch.bool),
        'h_cat': torch.zeros(B, L, dtype=torch.long),
        'h_type': torch.ones(B, L, dtype=torch.long),
        'h_source': torch.ones(B, L, dtype=torch.long),
        'item_e': F.normalize(torch.tensor(rng.normal(size=(B, 10, 128)), dtype=torch.float32), dim=-1),
        'cat': torch.zeros(B, 10, dtype=torch.long),
        'valid': torch.ones(B, 10, dtype=torch.bool),
    }
    model = _model(True)
    hp = R.rc_hparams({'rc_weight': 1.0, 'rc_min_len': 12, 'rc_frac': 1.0})
    _, n_twin = R.recent_objective(model, {**base, 'h_e': twin}, hp, torch.Generator().manual_seed(0))
    _, n_fresh = R.recent_objective(model, {**base, 'h_e': e}, hp, torch.Generator().manual_seed(0))
    assert int(n_twin) == 0 and int(n_fresh) > 0


def test_two_phase_schedule_switches_the_objective_off():
    train, val = _toy_store(96, seed=4), _toy_store(40, seed=5)
    ht, hv = _hist(train, seed=1), _hist(val, seed=2)
    feeds = np.arange(val.n_feeds)
    kw = dict(
        hist_train=ht,
        hist_val=hv,
        d=32,
        dropout=0.0,
        batch_feeds=16,
        lr=3e-3,
        eval_every=2,
        device='cpu',
        seed=0,
        n_layers=1,
        n_heads=2,
        position={'pos_mode': 'tower', 'pos_dropout': 0.3, 'aux_weight': 0.5},
        averaging={'ema_decays': [0.99], 'final': 'last'},
    )
    rc = {'rc_weight': 0.5, 'rc_min_len': 12, 'rc_extra_every': 2}
    _, on = train_ranker(train, val, feeds[:10], {'all': feeds}, [0.0], epochs=2, rc=rc, **kw)
    _, two = train_ranker(train, val, feeds[:10], {'all': feeds}, [0.0], epochs=2, rc={**rc, 'rc_off_frac': 0.5}, **kw)
    total = two['log'][-1]['step']
    has = [('rc_loss' in r) for r in two['log']]
    assert any(has) and not has[-1]
    assert all(('rc_loss' in r) for r in on['log'])
    first = next(r for r in two['log'] if r['step'] == 2)
    assert first['loss'] == next(r for r in on['log'] if r['step'] == 2)['loss']
    assert not np.array_equal(on['val_scores'], two['val_scores']) and total == on['log'][-1]['step']
    with pytest.raises(ValueError, match='bad recent'):
        R.rc_hparams({'rc_weight': 1.0, 'rc_off_frac': 1.0})


def _nt_setup():
    train, val, test = _toy_store(96, seed=4), _toy_store(40, seed=5), _toy_store(64, seed=6)
    ht, hv, hx = _hist(train, seed=1), _hist(val, seed=2), _hist(test, seed=3)
    feeds = np.arange(val.n_feeds)
    kw = dict(
        hist_train=ht,
        hist_val=hv,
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
    return train, val, test, hx, feeds, kw


def test_extra_stores_default_is_stage_w_and_other_stores_join_without_labels():
    train, val, test, hx, feeds, kw = _nt_setup()
    rc = {'rc_weight': 0.5, 'rc_min_len': 12, 'rc_extra_every': 2}
    args = (train, val, feeds[:10], {'all': feeds}, [0.0])
    _, w = train_ranker(*args, epochs=2, rc=rc, **kw)
    assert 'rc_extra_batches' not in w
    _, same = train_ranker(
        *args, epochs=2, rc=rc, rc_extra=[{'name': 'val', 'store': val, 'hist': kw['hist_val']}], **kw
    )
    np.testing.assert_array_equal(w['val_scores'], same['val_scores'])
    assert [r['loss'] for r in w['log']] == [r['loss'] for r in same['log']]
    n_extra = same['rc_extra_batches']['val']
    assert n_extra > 0
    both = [{'name': 'val', 'store': val, 'hist': kw['hist_val']}, {'name': 'test', 'store': test, 'hist': hx}]
    _, vt = train_ranker(*args, epochs=2, rc=rc, rc_extra=both, **kw)
    used = vt['rc_extra_batches']
    assert set(used) == {'val', 'test'} and used['val'] + used['test'] == n_extra and used['test'] > 0
    assert all(np.isfinite(vt['val_scores'])) and not np.array_equal(vt['val_scores'], w['val_scores'])
    assert any('rc_val_loss' in r for r in vt['log'])

    test.target[:] = 1 - test.target
    test.pos_rel[:] = test.pos_rel[::-1].copy()
    _, vt2 = train_ranker(*args, epochs=2, rc=rc, rc_extra=both, **kw)
    np.testing.assert_array_equal(vt['val_scores'], vt2['val_scores'])
    assert vt2['rc_extra_batches'] == used


def test_extra_stores_are_validated():
    train, val, test, hx, feeds, kw = _nt_setup()
    args = (train, val, feeds[:4], {'all': feeds}, [0.0])
    spec = [{'name': 'test', 'store': test, 'hist': hx}]
    with pytest.raises(ValueError, match='rc_extra needs'):
        train_ranker(*args, epochs=1, rc_extra=spec, **kw)
    with pytest.raises(ValueError, match='rc_extra needs'):
        train_ranker(*args, epochs=1, rc={'rc_weight': 0.5, 'rc_min_len': 12}, rc_extra=spec, **kw)
    rc = {'rc_weight': 0.5, 'rc_min_len': 12, 'rc_extra_every': 2}
    with pytest.raises(ValueError, match='empty'):
        train_ranker(*args, epochs=1, rc=rc, rc_extra=[], **kw)
    with pytest.raises(ValueError, match='history store'):
        train_ranker(*args, epochs=1, rc=rc, rc_extra=[{'name': 'test', 'store': test, 'hist': None}], **kw)
    test.columns = ['x0', 'other']
    with pytest.raises(ValueError, match='columns differ'):
        train_ranker(*args, epochs=1, rc=rc, rc_extra=spec, **kw)


def test_cli_extra_split_option_tags_and_requires_the_objective():
    import inspect

    from avito_ranker import cli as C

    opt = next(p for p in C.nn_train.params if p.name == 'rc_extra_split')
    assert opt.multiple and list(opt.default) == ['val'] and set(opt.type.choices) == {'val', 'test'}
    assert '--rc-extra-split' in opt.opts
    src = inspect.getsource(C)
    assert '"".join(s[0] for s in rc_splits) if rc_extra_every else ""' in src
    assert 'rc_splits != ["val"] and not (rc_cfg and rc_extra_every)' in src


def test_nn_train_extra_split_end_to_end(tmp_path):
    from click.testing import CliRunner

    from avito_ranker.cli import main
    from avito_ranker.nn.ranker import load_ranker_checkpoint
    from tests.test_numeric import _cli_setup

    out, cfg = _cli_setup(tmp_path)
    run = lambda *a: CliRunner().invoke(main, ['--config', str(cfg), *a])
    B = ['--history', '--epochs', '1', '--pos-mode', 'tower']
    S = [*B, '--rc-weight', '0.5', '--rc-extra-every', '2']
    r = run('nn-train', '--label', 'W', *S)
    assert r.exit_code == 0, r.output
    assert 'recent-objective extra batches' not in r.output
    hp, _ = load_ranker_checkpoint(out / 'W_b_hist_tower_rc0.5v_s0.pt')
    assert hp['rc'] and 'rc_extra_splits' not in hp
    r = run('nn-train', '--label', 'N', *S, '--rc-extra-split', 'val', '--rc-extra-split', 'test')
    assert r.exit_code == 0, r.output
    assert 'recent-objective extra batches: val' in r.output and ', test ' in r.output
    stem = 'N_b_hist_tower_rc0.5vt_s0'
    hp, _ = load_ranker_checkpoint(out / f'{stem}.pt')
    assert hp['rc'] and hp['rc_extra_splits'] == ['val', 'test']
    assert (out / f'{stem}_val.parquet').exists() and (out / f'{stem}_test.parquet').exists()
    r = run('nn-train', '--label', 'T', *S, '--rc-extra-split', 'test')
    assert r.exit_code == 0, r.output
    assert (out / 'T_b_hist_tower_rc0.5t_s0.pt').exists() and (out / 'T_b_hist_tower_rc0.5t_s0_test.parquet').exists()
    for bad in ([*B, '--rc-extra-split', 'test'], [*B, '--rc-weight', '0.5', '--rc-extra-split', 'test']):
        r = run('nn-train', '--label', 'X', *bad)
        assert r.exit_code != 0 and '--rc-extra-split needs' in r.output, r.output
