import numpy as np
import polars as pl
import pytest
import torch
from click.testing import CliRunner

from avito_ranker.nn.numeric import FeatureTokens, feature_groups, numeric_input
from avito_ranker.nn.ranker import (
    FeedBatcher,
    FeedRanker,
    HistoryFeedRanker,
    load_ranker_checkpoint,
    ndcg_of,
    ranker_from_hparams,
    save_ranker,
    score_store,
    train_ranker,
)
from tests.test_nn_ranker import _toy_store
from tests.test_nn_stage_b import _toy_hist
from tests.test_numeric import _cli_setup


COLUMNS = [
    'f1',
    'f2',
    'f3',
    'f4',
    'f5',
    'M',
    'emb_missing',
    'item_norm',
    'dot_ui',
    'cos_ui',
    'cos_feed_centroid',
    'feed_cat_cnt',
    'feed_cat_share',
    'hist_len',
    'hist_cat_cnt',
    'hist_cat_frac',
    'hist_cat_w',
    'hist_cat_w_last5',
    'hist_cat_last1',
    'emb_hist_max',
    'emb_hist_mean',
    'emb_hist_top3',
    'emb_hist_centroid_w',
    'emb_hist_last5',
    'emb_hist_last1',
    'emb_hist_max_w',
    *[f'hist_cat_et{i}' for i in range(11)],
    'emb_hist_et1_max',
    'emb_hist_et1_max_w',
    'emb_hist_et1_last5',
    'emb_hist_et1_top3',
    'hist_cat_et1_w',
    'hist_cat_et1_last5',
    'emb_hist_et234_max_w',
    'hist_cat_et234_w',
    'hist_et1_cnt',
    'sess0_len',
    'sess_cnt',
    'emb_sess0_max',
    'emb_sess0_mean',
    'cat_recency',
    'cat_longest_run',
    'sim_recency',
    'cos_ui_pct',
    'cos_ui_z',
    'cos_ui_gap',
    'dot_ui_pct',
    'dot_ui_z',
    'f1_pct',
    'f1_z',
    'f3_pct',
    'f3_z',
    'emb_hist_max_pct',
    'emb_hist_max_z',
    'emb_hist_max_w_pct',
    'emb_hist_max_w_z',
    'emb_hist_max_w_gap',
    'emb_hist_last5_pct',
    'emb_hist_last5_z',
    'emb_hist_et1_max_w_pct',
    'emb_hist_et1_max_w_z',
    'emb_hist_et1_max_w_gap',
]


def test_real_feature_names_fall_into_meaningful_groups_exactly_once():
    names = COLUMNS + ['pos_rel']
    assert len(COLUMNS) == 72
    groups = feature_groups(names)
    flat = sorted(i for _, idx in groups for i in idx)
    assert flat == list(range(len(names)))
    where = {names[i]: g for g, idx in groups for i in idx}
    expect = {
        'pos_rel': 'position',
        'f3_z': 'item',
        'emb_missing': 'item',
        'cos_ui_gap': 'user_item',
        'M': 'feed',
        'hist_cat_et7': 'hist_event_types',
        'hist_et1_cnt': 'hist_event_types',
        'hist_cat_et1_w': 'hist_category',
        'cat_recency': 'hist_category',
        'emb_hist_max_w_gap': 'hist_similarity_norm',
        'emb_hist_et1_max': 'hist_similarity',
        'sim_recency': 'hist_similarity',
        'emb_sess0_mean': 'session',
    }
    assert {n: where[n] for n in expect} == expect
    assert [g for g, _ in groups] == [
        'position',
        'item',
        'user_item',
        'feed',
        'hist_event_types',
        'hist_category',
        'hist_similarity_norm',
        'hist_similarity',
        'session',
    ]
    assert 'other' not in where.values()
    odd = feature_groups(['x0', 'f2', 'zzz'])
    assert odd == [('item', [1]), ('other', [0, 2])]


def test_token_module_shapes_gradients_and_validation():
    torch.manual_seed(0)
    tok = FeatureTokens(COLUMNS, d=32, num_bins=8, num_dim=4, tok_dim=16, tok_layers=2, tok_heads=4, dropout=0.0).eval()
    assert tok.group_names[0] == 'item' and len(tok.proj) == 8
    x = torch.rand(3, 5, 72)
    y = tok(x)
    assert y.shape == (3, 5, 32) and torch.isfinite(y).all()
    perm = torch.randperm(5)
    assert torch.allclose(tok(x[:, perm]), y[:, perm], atol=1e-6)
    tok.train()
    tok(x).sum().backward()
    assert (
        all(p.weight.grad is not None and p.weight.grad.abs().sum() > 0 for p in tok.proj)
        and tok.type_emb.grad is not None
    )
    assert not any(k.startswith('idx_') for k in tok.state_dict())
    with pytest.raises(ValueError, match='divisible'):
        FeatureTokens(COLUMNS, d=32, tok_dim=30, tok_heads=4)
    with pytest.raises(ValueError, match='feature names'):
        numeric_input(73, 32, 'tokens')
    with pytest.raises(ValueError, match='feature names'):
        numeric_input(73, 32, 'tokens', names=COLUMNS)
    with pytest.raises(ValueError, match='expected 72'):
        tok(torch.rand(2, 71))


def test_other_numeric_inputs_unchanged_and_tokens_need_columns():
    for mode in ('linear', 'ple'):
        torch.manual_seed(0)
        a = FeedRanker(2, d=8, hidden=(16,), num_emb=mode).state_dict()
        torch.manual_seed(0)
        b = FeedRanker(2, d=8, hidden=(16,), num_emb=mode, columns=['x0', 'x1']).state_dict()
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    with pytest.raises(ValueError, match='feature names'):
        FeedRanker(2, num_emb='tokens')
    with pytest.raises(ValueError, match='column names'):
        FeedRanker(2, num_emb='tokens', columns=['x0'])
    m = HistoryFeedRanker(
        2,
        d=16,
        dropout=0.0,
        n_layers=1,
        n_heads=2,
        max_hist=6,
        num_emb='tokens',
        columns=['f1', 'cos_ui'],
        pos_mode='tower',
        aux_head=True,
        tok_dim=8,
        tok_heads=2,
    )
    assert m.num.group_names == ['item', 'user_item']


def test_checkpoint_rebuilds_from_recorded_columns(tmp_path):
    store = _toy_store(12, seed=2)
    hist = _toy_hist(store, L=6)
    store.columns = ['f1', 'cos_ui']
    torch.manual_seed(0)
    model = HistoryFeedRanker(
        2,
        d=16,
        dropout=0.0,
        n_layers=1,
        n_heads=2,
        max_hist=6,
        num_emb='tokens',
        num_bins=8,
        num_dim=4,
        tok_dim=8,
        tok_heads=2,
        columns=store.columns,
    ).eval()
    hp = {
        'n_num': 2,
        'd': 16,
        'dropout': 0.0,
        'layers': 1,
        'heads': 2,
        'history': True,
        'columns': store.columns,
        'num_emb': 'tokens',
        'num_bins': 8,
        'num_dim': 4,
        'tok_dim': 8,
        'tok_layers': 1,
        'tok_heads': 2,
    }
    save_ranker(model, tmp_path / 'm.pt', hp)
    rebuilt = ranker_from_hparams(*load_ranker_checkpoint(tmp_path / 'm.pt'), max_hist=6).eval()
    assert rebuilt.num.group_names == ['position', 'item', 'user_item']
    np.testing.assert_array_equal(
        score_store(model, FeedBatcher(store, torch.device('cpu'), hist), None, [0.0, 0.5]),
        score_store(rebuilt, FeedBatcher(store, torch.device('cpu'), hist), None, [0.0, 0.5]),
    )


def test_token_model_learns_on_a_toy():
    train, val = _toy_store(160, seed=4), _toy_store(60, seed=5)
    train.columns = val.columns = ['f1', 'cos_ui']
    feeds = np.arange(val.n_feeds)
    model, res = train_ranker(
        train,
        val,
        feeds[:20],
        {'all': feeds},
        [0.0],
        d=16,
        hidden=(32,),
        dropout=0.0,
        epochs=3,
        batch_feeds=8,
        lr=3e-3,
        eval_every=20,
        device='cpu',
        seed=0,
        num_emb={'num_emb': 'tokens', 'num_bins': 8, 'num_dim': 4, 'tok_dim': 8, 'tok_heads': 2},
    )
    assert model.num.group_names == ['position', 'item', 'user_item']
    rnd = ndcg_of(val, feeds, np.random.default_rng(0).random(len(val.target)))[0]
    assert res['all'] > rnd + 0.03, (res['all'], rnd)


def test_cli_tokens_mode(tmp_path):
    from avito_ranker.cli import main

    out, cfg = _cli_setup(tmp_path)
    r = CliRunner().invoke(
        main,
        [
            '--config',
            str(cfg),
            'nn-train',
            '--label',
            'K',
            '--history',
            '--epochs',
            '1',
            '--num-emb',
            'tokens',
            '--tok-dim',
            '8',
            '--tok-heads',
            '2',
            '--pos-mode',
            'tower',
            '--pos-dropout',
            '0.3',
            '--aux-weight',
            '0.5',
        ],
    )
    assert r.exit_code == 0, r.output
    assert 'numeric tokens dim 8 layers 1 heads 2' in r.output
    stem = 'K_b_hist_tokensd8h2_tower_pd0.3_aux0.5_s0'
    hp, _ = load_ranker_checkpoint(out / f'{stem}.pt')
    assert (hp['num_emb'], hp['tok_dim'], hp['tok_layers'], hp['tok_heads']) == ('tokens', 8, 1, 2)
    log = pl.read_csv(tmp_path / 'art' / 'experiments.csv')
    assert log['variant'][-1] == 'b_hist_tokensd8h2_tower_pd0.3_aux0.5_s0'
    r2 = CliRunner().invoke(
        main, ['--config', str(cfg), 'rescore', '--model', str(out / f'{stem}.pt'), '--split', 'val', '--label', 're']
    )
    assert r2.exit_code == 0, r2.output
    np.testing.assert_allclose(
        pl.read_parquet(out / 're_val.parquet')['score'].to_numpy(),
        pl.read_parquet(out / f'{stem}_val.parquet')['score'].to_numpy(),
        rtol=1e-5,
        atol=1e-6,
    )
    bad = CliRunner().invoke(
        main,
        [
            '--config',
            str(cfg),
            'nn-train',
            '--epochs',
            '1',
            '--num-emb',
            'tokens',
            '--tok-dim',
            '10',
            '--tok-heads',
            '4',
        ],
    )
    assert bad.exit_code != 0 and 'divisible' in bad.output


def test_token_mixer_chunking_changes_nothing(monkeypatch):
    """Large batches go through the token mixer in chunks (CUDA launch limits, ); the result is the same."""
    import avito_ranker.nn.numeric as numeric

    torch.manual_seed(0)
    tok = FeatureTokens(COLUMNS, d=16, num_bins=8, num_dim=4, tok_dim=8, tok_heads=2, dropout=0.0).eval()
    x = torch.rand(4, 7, 72)
    with torch.no_grad():
        whole = tok(x)
        monkeypatch.setattr(numeric, 'TOKEN_CHUNK', 5)
        chunked = tok(x)
    assert torch.allclose(whole, chunked, atol=1e-6)


def test_nn_train_weight_decay_flag(tmp_path):
    from avito_ranker.cli import _wd_tag, main

    assert _wd_tag(0.01) == '' and _wd_tag(0.05) == '_wd0.05'
    out, cfg = _cli_setup(tmp_path)
    r = CliRunner().invoke(
        main,
        [
            '--config',
            str(cfg),
            'nn-train',
            '--label',
            'R',
            '--history',
            '--epochs',
            '1',
            '--weight-decay',
            '0.05',
            '--dropout',
            '0.2',
        ],
    )
    assert r.exit_code == 0, r.output
    assert 'dropout 0.2 wd 0.05' in r.output
    hp, _ = load_ranker_checkpoint(out / 'R_b_hist_wd0.05_s0.pt')
    assert (hp['weight_decay'], hp['dropout']) == (0.05, 0.2)
    log = pl.read_csv(tmp_path / 'art' / 'experiments.csv')
    assert log['variant'][-1] == 'b_hist_wd0.05_s0' and ' wd 0.05' in log['notes'][-1]
    bad = CliRunner().invoke(
        main, ['--config', str(cfg), 'nn-train', '--history', '--epochs', '1', '--weight-decay', '-1']
    )
    assert bad.exit_code != 0 and 'weight-decay' in bad.output
