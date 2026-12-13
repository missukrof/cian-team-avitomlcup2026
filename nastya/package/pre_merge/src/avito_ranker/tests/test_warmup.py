import numpy as np
import polars as pl
import pytest
import torch

from avito_ranker.nn import ranker as RK
from avito_ranker.nn import recent_ssl as R
from avito_ranker.nn.ranker import ranker_from_hparams, train_ranker
from tests.test_nn_ranker import _toy_store
from tests.test_recent_ssl import _hist


def _setup(dropout=0.0):
    train, val, test = _toy_store(96, seed=4), _toy_store(40, seed=5), _toy_store(64, seed=6)
    ht, hv, hx = _hist(train, seed=1), _hist(val, seed=2), _hist(test, seed=3)
    feeds = np.arange(val.n_feeds)
    kw = dict(
        hist_train=ht,
        hist_val=hv,
        d=32,
        dropout=dropout,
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


OBJ = {'rc_weight': 0.0, 'rc_min_len': 12}


def test_off_is_the_plain_run_and_an_empty_phase_changes_nothing():
    train, val, _, _, feeds, kw = _setup(dropout=0.1)
    args = (train, val, feeds[:10], {'all': feeds}, [0.0])
    _, base = train_ranker(*args, epochs=2, **kw)
    _, off = train_ranker(*args, epochs=2, pw={'pw_steps': 0}, **kw)
    np.testing.assert_array_equal(base['val_scores'], off['val_scores'])
    assert 'pw' not in base and 'pw' not in off
    _, empty = train_ranker(*args, epochs=2, pw={'pw_steps': 5}, rc={'rc_weight': 0.0, 'rc_min_len': 40}, **kw)
    assert empty['pw']['steps'] == 5 and empty['pw']['log'][-1]['rc_loss_targets'] == 0
    np.testing.assert_array_equal(base['val_scores'], empty['val_scores'])
    assert [r['loss'] for r in base['log']] == [r['loss'] for r in empty['log']]
    assert base['all'] == empty['all']


def test_phase_trains_the_history_side_only_and_restores_the_random_state(monkeypatch):
    train, val, _, _, feeds, kw = _setup(dropout=0.1)
    args = (train, val, feeds[:10], {'all': feeds}, [0.0])
    seen = []
    real = RK.build_optimizer

    def spy(model, zh, lr, wd):
        seen.append(
            ({k: v.detach().clone() for k, v in model.state_dict().items()}, torch.random.get_rng_state().clone(), lr)
        )
        return real(model, zh, lr, wd)

    monkeypatch.setattr(RK, 'build_optimizer', spy)
    _, base = train_ranker(*args, epochs=2, **kw)
    ((init, rng_base, _),) = seen
    seen.clear()
    model, res = train_ranker(*args, epochs=2, pw={'pw_steps': 8, 'pw_extra_every': 2, 'pw_lr': 1e-2}, rc=OBJ, **kw)
    (w0, rng0, lr0), (w1, rng1, lr1) = seen
    assert lr0 == 1e-2 and lr1 == kw['lr']
    for k in init:
        torch.testing.assert_close(init[k], w0[k], rtol=0, atol=0)
    assert torch.equal(rng_base, rng0) and torch.equal(rng0, rng1)
    moved = {k for k in w0 if not torch.equal(w0[k], w1[k])}
    assert any(k.startswith('rc_head.') for k in moved) and any(k.startswith('encoder.') for k in moved)
    assert all(k.startswith(('rc_head.', 'encoder.', 'cand_type')) for k in moved), sorted(moved)
    frozen = [k for k in w0 if not k.startswith(('rc_head.', 'encoder.', 'cand_type'))]
    assert frozen and all(torch.equal(w0[k], w1[k]) for k in frozen)
    pw = res['pw']
    assert pw['steps'] == 8 and pw['extra_batches'] == {'val': 4}
    assert pw['log'][-1]['step'] == 8 and all('rc_loss' in r and 'rc_extra_loss' in r for r in pw['log'])
    assert [r['step'] for r in res['log']] == [r['step'] for r in base['log']]
    assert all('rc_loss' not in r for r in res['log'])
    assert all(np.isfinite(res['val_scores'])) and not np.array_equal(res['val_scores'], base['val_scores'])
    assert model.rc_head is not None
    hp = {
        'n_num': 2,
        'd': 32,
        'dropout': 0.1,
        'layers': 1,
        'heads': 2,
        'history': True,
        'pos_mode': 'tower',
        'aux_head': True,
        'rc': True,
    }
    assert ranker_from_hparams(hp, model.state_dict(), max_hist=16).rc_head is not None


def test_label_free_stores_allowed_feeds_and_no_label_read(monkeypatch):
    train, val, test, hx, feeds, kw = _setup()
    args = (train, val, feeds[:10], {'all': feeds}, [0.0])
    allowed = np.arange(0, test.n_feeds, 3)
    both = [
        {'name': 'val', 'store': val, 'hist': kw['hist_val'], 'feeds': np.arange(5, 30)},
        {'name': 'test', 'store': test, 'hist': hx, 'feeds': allowed},
    ]
    drawn = {'val': set(), 'test': set()}
    real = RK.FeedBatcher.batch

    def spy(self, f, pos_fill=None, **k):
        if pos_fill == 0.0 and len(f) <= 16:
            name = 'val' if self.s is val else 'test' if self.s is test else None
            if name and spy.on:
                drawn[name] |= set(np.asarray(f).tolist())
        return real(self, f, pos_fill=pos_fill, **k)

    spy.on = True
    monkeypatch.setattr(RK.FeedBatcher, 'batch', spy)
    pw = {'pw_steps': 12, 'pw_extra_every': 1}
    orig = RK.warmup_phase

    def phase(*a, **k):
        spy.on = True
        try:
            return orig(*a, **k)
        finally:
            spy.on = False

    monkeypatch.setattr(RK, 'warmup_phase', phase)
    spy.on = False
    _, a = train_ranker(*args, epochs=1, pw=pw, pw_extra=both, rc=OBJ, **kw)
    used = a['pw']['extra_batches']
    assert set(used) == {'val', 'test'} and used['val'] + used['test'] == 12 and min(used.values()) > 0
    assert (
        drawn['val'] and drawn['val'] <= set(range(5, 30)) and drawn['test'] and drawn['test'] <= set(allowed.tolist())
    )
    test.target[:] = 1 - test.target
    test.pos_rel[:] = test.pos_rel[::-1].copy()
    _, b = train_ranker(*args, epochs=1, pw=pw, pw_extra=both, rc=OBJ, **kw)
    np.testing.assert_array_equal(a['val_scores'], b['val_scores'])
    assert a['pw']['log'] and [r['rc_extra_loss'] for r in a['pw']['log']] == [
        r['rc_extra_loss'] for r in b['pw']['log']
    ]
    _, t_only = train_ranker(*args, epochs=1, pw={'pw_steps': 12, 'pw_extra_every': 0}, rc=OBJ, **kw)
    assert t_only['pw']['extra_batches'] == {} and all('rc_extra_loss' not in r for r in t_only['pw']['log'])


def test_phase_then_co_training_share_the_head():
    """the warm-up followed by the stage-W co-training (rc_weight > 0): both run, both are logged"""
    train, val, _, _, feeds, kw = _setup()
    rc = {'rc_weight': 0.5, 'rc_min_len': 12, 'rc_extra_every': 2}
    _, res = train_ranker(train, val, feeds[:10], {'all': feeds}, [0.0], epochs=1, pw={'pw_steps': 6}, rc=rc, **kw)
    assert res['pw']['steps'] == 6 and any('rc_loss' in r for r in res['log']) and all(np.isfinite(res['val_scores']))
    assert res['pw']['log'][-1]['rc_loss_targets'] > 0


def test_validation():
    train, val, test, hx, feeds, kw = _setup()
    args = (train, val, feeds[:4], {'all': feeds}, [0.0])
    spec = [{'name': 'test', 'store': test, 'hist': hx}]
    with pytest.raises(ValueError, match='history model'):
        train_ranker(
            *args, epochs=1, pw={'pw_steps': 4}, **{k: v for k, v in kw.items() if k not in ('hist_train', 'hist_val')}
        )
    with pytest.raises(ValueError, match='pw_extra needs'):
        train_ranker(*args, epochs=1, pw_extra=spec, **kw)
    with pytest.raises(ValueError, match='pw_extra needs'):
        train_ranker(*args, epochs=1, pw={'pw_steps': 4, 'pw_extra_every': 0}, pw_extra=spec, **kw)
    with pytest.raises(ValueError, match='empty'):
        train_ranker(*args, epochs=1, pw={'pw_steps': 4}, pw_extra=[], **kw)
    with pytest.raises(ValueError, match='history store'):
        train_ranker(
            *args, epochs=1, pw={'pw_steps': 4}, pw_extra=[{'name': 'test', 'store': test, 'hist': None}], **kw
        )
    with pytest.raises(ValueError, match='allowed feeds outside'):
        train_ranker(
            *args, epochs=1, pw={'pw_steps': 4}, pw_extra=[{**spec[0], 'feeds': np.array([0, test.n_feeds])}], **kw
        )
    with pytest.raises(ValueError, match='not combined'):
        train_ranker(*args, epochs=1, pw={'pw_steps': 4}, mhm={'mhm_weight': 0.1, 'mhm_rate': 0.15}, **kw)
    for bad in (
        {'pw_steps': -1},
        {'pw_steps': 4, 'pw_frac': 0.0},
        {'pw_steps': 4, 'pw_lr': -1.0},
        {'pw_steps': 4, 'other': 1},
    ):
        with pytest.raises(ValueError, match='warm-up'):
            R.pw_hparams(bad)
    test.columns = ['x0', 'other']
    with pytest.raises(ValueError, match='columns differ'):
        train_ranker(*args, epochs=1, pw={'pw_steps': 4}, pw_extra=spec, **kw)


def test_nn_train_flags_tags_record_and_named_people_filter(tmp_path):
    from click.testing import CliRunner

    from avito_ranker.cli import main
    from avito_ranker.nn.feeds import FeedStore
    from avito_ranker.nn.ranker import load_ranker_checkpoint
    from tests.test_numeric import _cli_setup

    out, cfg = _cli_setup(tmp_path)
    run = lambda *a: CliRunner().invoke(main, ['--config', str(cfg), *a])
    B = ['--history', '--epochs', '1', '--pos-mode', 'tower']
    r = run('nn-train', '--label', 'P', *B, '--pw-steps', '4')
    assert r.exit_code != 0 and '--pw-anon takes every feed' in r.output, r.output
    r = run('nn-train', '--label', 'P', *B, '--pw-steps', '4', '--pw-anon')
    assert r.exit_code == 0, r.output
    assert (
        'warm-up phase: 4 steps' in r.output
        and 'anonymous feeds included' in r.output
        and 'warm-up step 4/4' in r.output
    )
    stem = 'P_b_hist_tower_pw0.004kva_s0'
    hp, _ = load_ranker_checkpoint(out / f'{stem}.pt')
    assert (
        hp['rc']
        and 'rc_hp' not in hp
        and hp['pw']['pw_steps'] == 4
        and hp['pw_extra_splits'] == ['val']
        and hp['pw_anon']
    )
    assert hp['pw_log']['steps'] == 4 and hp['pw_log']['extra_batches'] == {'val': 2}
    assert (out / f'{stem}_val.parquet').exists() and (out / f'{stem}_test.parquet').exists()
    r2 = run('rescore', '--model', str(out / f'{stem}.pt'), '--split', 'val', '--label', 're')
    assert r2.exit_code == 0, r2.output
    np.testing.assert_allclose(
        pl.read_parquet(out / 're_val.parquet')['score'].to_numpy(),
        pl.read_parquet(out / f'{stem}_val.parquet')['score'].to_numpy(),
        rtol=1e-5,
        atol=1e-6,
    )

    for split in ('val', 'test'):
        fid = FeedStore.load(out / f'feeds_{split}.npz').feed_id
        d = tmp_path / split / 'impressions'
        d.mkdir(parents=True)
        pl.DataFrame(
            {'feed_id': fid, 'user_id': np.where(np.arange(len(fid)) % 3 == 0, 0, 100 + np.arange(len(fid)))}
        ).write_parquet(d / 'p0.parquet')
    r = run('nn-train', '--label', 'Q', *B, '--pw-steps', '4', '--pw-extra-split', 'val', '--pw-extra-split', 'test')
    assert r.exit_code == 0, r.output
    assert 'val 26 of 40 feeds' in r.output and 'test 13 of 20 feeds' in r.output and 'named people only' in r.output
    stem = 'Q_b_hist_tower_pw0.004kvt_s0'
    hp, _ = load_ranker_checkpoint(out / f'{stem}.pt')
    assert (
        hp['pw_extra_splits'] == ['val', 'test']
        and not hp['pw_anon']
        and set(hp['pw_log']['extra_batches']) == {'val', 'test'}
    )
    assert (out / f'{stem}_test.parquet').exists()
    r = run('nn-train', '--label', 'T', *B, '--pw-steps', '4', '--pw-extra-every', '0')
    assert r.exit_code == 0 and 'train batches only' in r.output, r.output
    assert (out / 'T_b_hist_tower_pw0.004k_s0.pt').exists()
    for bad in (
        [*B, '--pw-extra-split', 'test'],
        [*B, '--pw-anon'],
        [*B, '--pw-steps', '4', '--pw-extra-every', '0', '--pw-anon'],
    ):
        r = run('nn-train', '--label', 'X', *bad)
        assert r.exit_code != 0 and 'need --pw-steps > 0 and --pw-extra-every > 0' in r.output, r.output
    r = run('nn-train', '--label', 'X', '--epochs', '1', '--pw-steps', '4')
    assert r.exit_code != 0 and 'needs --history' in r.output


def test_co_training_extra_batches_can_be_limited_to_allowed_feeds(tmp_path):
    from click.testing import CliRunner

    from avito_ranker.cli import main
    from avito_ranker.nn.feeds import FeedStore
    from avito_ranker.nn.ranker import load_ranker_checkpoint
    from tests.test_numeric import _cli_setup

    train, val, test, hx, feeds, kw = _setup()
    rc = {'rc_weight': 0.5, 'rc_min_len': 12, 'rc_extra_every': 1}
    args = (train, val, feeds[:10], {'all': feeds}, [0.0])
    _, w = train_ranker(*args, epochs=1, rc=rc, **kw)
    _, same = train_ranker(
        *args, epochs=1, rc=rc, rc_extra=[{'name': 'val', 'store': val, 'hist': kw['hist_val']}], **kw
    )
    np.testing.assert_array_equal(w['val_scores'], same['val_scores'])
    lim = [{'name': 'val', 'store': val, 'hist': kw['hist_val'], 'feeds': np.arange(3, 20)}]
    drawn = []
    real = RK.FeedBatcher.batch

    def spy(self, f, pos_fill=None, **k):
        if pos_fill == 0.0 and self.s is val:
            drawn.append(set(np.asarray(f).tolist()))
        return real(self, f, pos_fill=pos_fill, **k)

    RK.FeedBatcher.batch = spy
    try:
        _, res = train_ranker(
            *args,
            epochs=1,
            rc=rc,
            rc_extra=lim,
            max_steps=4,
            eval_every=100,
            **{k: v for k, v in kw.items() if k != 'eval_every'},
        )
    finally:
        RK.FeedBatcher.batch = real

    assert res['rc_extra_batches'] == {'val': 4} and not np.array_equal(res['val_scores'], w['val_scores'])
    assert len(drawn) >= 4 and all(b and b <= set(range(3, 20)) for b in drawn[:4])
    with pytest.raises(ValueError, match='allowed feeds empty or outside'):
        train_ranker(*args, epochs=1, rc=rc, rc_extra=[{**lim[0], 'feeds': np.array([40])}], **kw)

    out, cfg = _cli_setup(tmp_path)
    run = lambda *a: CliRunner().invoke(main, ['--config', str(cfg), *a])
    B = ['--history', '--epochs', '1', '--pos-mode', 'tower']
    r = run('nn-train', '--label', 'X', *B, '--rc-no-anon')
    assert r.exit_code != 0 and '--rc-no-anon needs' in r.output
    r = run('nn-train', '--label', 'X', *B, '--rc-weight', '0.5', '--rc-extra-every', '2', '--rc-no-anon')
    assert r.exit_code != 0 and '--rc-anon takes every feed' in r.output
    fid = FeedStore.load(out / 'feeds_val.npz').feed_id
    d = tmp_path / 'val' / 'impressions'
    d.mkdir(parents=True)
    pl.DataFrame({'feed_id': fid, 'user_id': np.where(np.arange(len(fid)) % 4 == 0, 0, 7)}).write_parquet(
        d / 'p0.parquet'
    )
    r = run('nn-train', '--label', 'N', *B, '--rc-weight', '0.5', '--rc-extra-every', '2', '--rc-no-anon')
    assert r.exit_code == 0, r.output
    assert 'val 40 feeds (30 of named people)' in r.output
    hp, _ = load_ranker_checkpoint(out / 'N_b_hist_tower_rc0.5vn_s0.pt')
    assert hp['rc'] and hp['rc_anon'] is False
    r = run(
        'nn-train',
        '--label',
        'PN',
        *B,
        '--rc-weight',
        '0.5',
        '--rc-extra-every',
        '2',
        '--rc-no-anon',
        '--pw-steps',
        '4',
    )
    assert r.exit_code == 0, r.output
    assert (out / 'PN_b_hist_tower_rc0.5vn_pw0.004kv_s0.pt').exists() and 'val 30 of 40 feeds' in r.output
