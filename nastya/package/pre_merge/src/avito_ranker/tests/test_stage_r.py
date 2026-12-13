import numpy as np
import polars as pl
import pytest
from click.testing import CliRunner

from avito_ranker.nn import ranker as ranker_mod
from avito_ranker.nn.ranker import load_ranker_checkpoint, train_ranker
from tests.test_distill import _oracle
from tests.test_nn_ranker import _toy_store
from tests.test_numeric import _cli_setup


RECIPE = dict(
    d=8,
    hidden=(16,),
    dropout=0.0,
    batch_feeds=8,
    lr=3e-3,
    eval_every=3,
    device='cpu',
    seed=0,
    position={'pos_mode': 'tower', 'pos_dropout': 0.3, 'aux_weight': 0.5},
    averaging={'ema_decays': [0.9995], 'final': 'last'},
)


def _spy(monkeypatch):
    """Record the feed indices of every training batch and the last_day the click loss gets."""
    seen = {'batches': [], 'last_day': set()}
    real = ranker_mod.click_loss

    def spy(logits, b, tr, feed_day=None, last_day=0.0, *args, **kwargs):
        seen['batches'].append(b['feeds'].cpu().numpy().copy())
        seen['last_day'].add(float(last_day))
        return real(logits, b, tr, feed_day, last_day, *args, **kwargs)

    monkeypatch.setattr(ranker_mod, 'click_loss', spy)
    return seen


def test_train_feeds_are_the_only_feeds_seen_once_per_epoch_and_recency_counts_from_their_last_day(monkeypatch):
    train, val = _toy_store(80, seed=4), _toy_store(40, seed=5)
    keep = np.flatnonzero(train.day <= 20718)
    feeds = np.arange(val.n_feeds)
    seen = _spy(monkeypatch)
    _, res = train_ranker(
        train,
        val,
        feeds[:10],
        {'all': feeds},
        [0.0],
        epochs=2,
        tricks={'recency_tau': 7.0},
        train_feeds=keep,
        distill={'teacher': 'o', 'kd_weight': 0.5, 'kd_target': 'relevance'},
        teacher_logp=_oracle(train),
        **RECIPE,
    )
    per_epoch = -(-len(keep) // RECIPE['batch_feeds'])
    assert len(seen['batches']) == 2 * per_epoch and res['log'][-1]['step'] == 2 * per_epoch
    for e in range(2):
        got = np.sort(np.concatenate(seen['batches'][e * per_epoch : (e + 1) * per_epoch]))
        assert np.array_equal(got, keep)
    assert seen['last_day'] == {20718.0}
    assert np.isfinite(res['val_scores']).all() and len(res['val_scores']) == len(val.target)
    assert set(res['variants']) >= {'ema0.9995', 'best'}


def test_all_feeds_as_train_feeds_reproduce_the_default_run(monkeypatch):
    train, val = _toy_store(64, seed=6), _toy_store(24, seed=7)
    feeds = np.arange(val.n_feeds)
    kw = dict(epochs=2, tricks={'recency_tau': 7.0}, **RECIPE)
    seen = _spy(monkeypatch)
    _, a = train_ranker(train, val, feeds[:8], {'all': feeds}, [0.0], **kw)
    n_default = len(seen['batches'])
    _, b = train_ranker(train, val, feeds[:8], {'all': feeds}, [0.0], train_feeds=np.arange(train.n_feeds), **kw)
    assert np.array_equal(a['val_scores'], b['val_scores'])
    assert seen['last_day'] == {20720.0} and len(seen['batches']) == 2 * n_default


def test_train_feeds_validation():
    train, val = _toy_store(20, seed=8), _toy_store(10, seed=9)
    feeds = np.arange(val.n_feeds)
    for bad in (np.array([], np.int64), np.array([3, 1]), np.array([0, 20]), np.array([-1, 2]), np.array([2, 2])):
        with pytest.raises(ValueError, match='train_feeds'):
            train_ranker(train, val, feeds[:4], {'all': feeds}, [0.0], epochs=1, train_feeds=bad, **RECIPE)


def test_nn_train_cut_day_tags_records_and_refuses_a_cut_that_cuts_nothing(tmp_path):
    from avito_ranker.cli import main

    out, cfg = _cli_setup(tmp_path)
    args = ['--config', str(cfg), 'nn-train', '--label', 'T', '--history', '--epochs', '1', '--pos-mode', 'tower']
    r = CliRunner().invoke(main, args + ['--recency-tau', '7', '--train-cut-day', '20718', '--skip-test'])
    assert r.exit_code == 0, r.output
    stem = 'T_b_hist_tower_rec7_cut20718_s0'
    hp, _ = load_ranker_checkpoint(out / f'{stem}.pt')
    assert hp['train_cut_day'] == 20718 and hp['train_feeds_used'] == 40 and hp['tricks']['recency_tau'] == 7.0
    assert 'train cut at day 20718: 40 of 80 feeds (last day 20718; dropped days [20720])' in r.output
    assert '(used: 40 feeds of days <= 20718)' in r.output
    assert (out / f'{stem}_val.parquet').exists() and not (out / f'{stem}_test.parquet').exists()
    assert pl.read_parquet(out / f'{stem}_val.parquet').height == len(np.load(out / 'feeds_val.npz')['target'])
    row = pl.read_csv(tmp_path / 'art' / 'experiments.csv').tail(1)
    assert row['variant'][0] == 'b_hist_tower_rec7_cut20718_s0' and row['train_feeds'][0] == 40
    assert 'train days <= 20718' in row['notes'][0]
    r = CliRunner().invoke(main, args)
    assert r.exit_code == 0, r.output
    hp0, _ = load_ranker_checkpoint(out / 'T_b_hist_tower_s0.pt')
    assert 'train_cut_day' not in hp0
    for day in ('20720', '20000'):
        r = CliRunner().invoke(main, args + ['--train-cut-day', day])
        assert r.exit_code == 2 and 'must keep some feeds and drop some' in r.output, r.output
