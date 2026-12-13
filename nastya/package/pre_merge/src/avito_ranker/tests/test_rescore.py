import json
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from avito_ranker.config import load_config
from avito_ranker.positions import LEGACY_REL_FILLS, UNIFORM_REL_FILLS, fill_positions

REPO = Path(__file__).resolve().parents[1]


def _toy_features(n_feeds: int, seed: int, with_pos: bool) -> pl.DataFrame:
    """Feature table with a latent relevance in `a`, an exposure effect of the position and two val days."""
    rng = np.random.default_rng(seed)
    m = rng.integers(5, 15, n_feeds)
    feed = np.repeat(np.arange(n_feeds), m)
    n = len(feed)
    pos = np.concatenate([rng.permutation(k) for k in m]).astype(np.int16)
    a, b = rng.normal(size=n), rng.normal(size=n)
    logit = 1.5 * a - 0.15 * pos + rng.normal(scale=0.5, size=n)
    target = np.zeros(n, np.int8)
    starts = np.r_[0, np.cumsum(m)[:-1]]
    for g, s in enumerate(starts):
        target[s + int(np.argmax(logit[s : s + m[g]]))] = 1
    frame = pl.DataFrame(
        {
            'feed_id': (feed + 1000 * seed).astype(np.int32),
            'item_id': np.arange(n, dtype=np.int32),
            'target': target,
            'day': np.where(feed % 2 == 0, 20718, 20720).astype(np.int32),
            'M': np.repeat(m, m).astype(np.float32),
            'a': a.astype(np.float32),
            'b': b.astype(np.float32),
        }
    )
    return frame.with_columns(pl.Series('pos', pos)) if with_pos else frame


def _config(tmp_path: Path, nn_out: Path | None = None) -> Path:
    cfg = tmp_path / 'configs' / 'c.yaml'
    cfg.parent.mkdir(exist_ok=True)
    nn = f'nn:\n  out_dir: {nn_out}\n  device: cpu\n' if nn_out else ''
    cfg.write_text(
        f'paths:\n  data_root: {tmp_path}\n  artifacts: {tmp_path / "art"}\n  template: {tmp_path / "t.parquet"}\n'
        f'validation:\n  val_b_from_day: 20720\n  es_fraction: 0.2\n  seed: 7\nlgbm: {{}}\n{nn}'
    )
    return cfg


def test_config_default_and_shipped_configs_use_the_legacy_grid(tmp_path):

    assert (
        UNIFORM_REL_FILLS[0] == LEGACY_REL_FILLS[0] == 0.0
        and UNIFORM_REL_FILLS[-1] == 1.0
        and len(UNIFORM_REL_FILLS) == 12
    )
    assert load_config(_config(tmp_path)).pos_rel_fill_values == LEGACY_REL_FILLS
    for path in sorted((REPO / 'configs').glob('*.yaml')):
        assert load_config(path).pos_rel_fill_values == LEGACY_REL_FILLS, path.name


def test_lightgbm_rescore_cli_equals_direct_marginal_prediction(tmp_path):

    art = tmp_path / 'art'
    art.mkdir()
    _toy_features(300, 1, with_pos=True).write_parquet(tmp_path / 'train.parquet')
    _toy_features(200, 2, with_pos=False).write_parquet(art / 'features_val.parquet')
    cfg = _config(tmp_path)
    fills = [0.0, 0.3, 0.9]
    script = textwrap.dedent(f"""
        import numpy as np, polars as pl, lightgbm as lgb
        from avito_ranker.positions import add_pos_rel, fill_positions
        from avito_ranker.experiments import split_val
        from avito_ranker.config import load_config
        tr = add_pos_rel(pl.read_parquet(r"{tmp_path / 'train.parquet'}"))
        feats = ["a", "b", "M", "pos", "pos_rel"]
        g = np.diff(np.r_[0, np.flatnonzero(np.diff(tr["feed_id"].to_numpy())) + 1, tr.height])
        bst = lgb.train({{"objective": "lambdarank", "verbose": -1, "num_leaves": 7, "min_data_in_leaf": 5, "num_threads": 1}},
                        lgb.Dataset(tr.select(feats).to_numpy().astype(np.float32), tr["target"].to_numpy(), group=g,
                                    feature_name=feats), 30)
        bst.save_model(r"{tmp_path / 'm.txt'}")
        ft, es, vb = split_val(pl.read_parquet(r"{art / 'features_val.parquet'}"), load_config(r"{cfg}").validation)
        val = pl.concat([ft, es, vb])
        exp = np.mean([bst.predict(fill_positions(val, feats, v).select(feats).to_numpy().astype(np.float32)) for v in {fills}], 0)
        val.select("feed_id", "item_id").with_columns(pl.Series("score", exp)).write_parquet(r"{tmp_path / 'expected.parquet'}")
    """)
    run = lambda args: subprocess.run(args, cwd=REPO, capture_output=True, text=True)
    r = run([sys.executable, '-c', script])
    assert r.returncode == 0, r.stderr
    r = run(
        [
            sys.executable,
            '-c',
            'from avito_ranker.cli import main; main()',
            '--config',
            str(cfg),
            'rescore',
            '--model',
            str(tmp_path / 'm.txt'),
            '--fills',
            ','.join(map(str, fills)),
            '--split',
            'val',
            '--label',
            'toy',
        ]
    )
    assert r.returncode == 0, r.stderr
    assert 'val-B' in r.stdout and '3 fills' in r.stdout
    got = pl.read_parquet(art / 'scores' / 'toy_val.parquet')
    exp = pl.read_parquet(tmp_path / 'expected.parquet')
    assert got['feed_id'].to_list() == exp['feed_id'].to_list() and got['item_id'].to_list() == exp['item_id'].to_list()
    np.testing.assert_allclose(got['score'].to_numpy(), exp['score'].to_numpy(), rtol=1e-5, atol=1e-6)
    log = pl.read_csv(art / 'experiments.csv')
    assert log['exp'].to_list() == ['toy'] and log['variant'][0] == 'rescore' and 0 < log['val_b'][0] <= 1
    assert not (art / 'scores' / 'toy_test.parquet').exists()


def test_catboost_rescore_uses_model_features_and_default_grid(tmp_path):
    pytest.importorskip('catboost')
    from catboost import CatBoostRanker, Pool

    from avito_ranker.positions import add_pos_rel
    from avito_ranker.rescore import rescore_gbdt

    art = tmp_path / 'art'
    art.mkdir()
    tr = add_pos_rel(_toy_features(300, 1, with_pos=True))
    feats = ['a', 'b', 'M', 'pos', 'pos_rel']
    model = CatBoostRanker(iterations=40, depth=3, verbose=0, thread_count=2, random_seed=0)
    model.fit(
        Pool(
            tr.select(feats).to_numpy(), tr['target'].to_numpy(), group_id=tr['feed_id'].to_numpy(), feature_names=feats
        )
    )
    model.save_model(str(tmp_path / 'cb.cbm'))
    val = _toy_features(200, 2, with_pos=False)
    val.write_parquet(art / 'features_val.parquet')
    val.write_parquet(art / 'features_test.parquet')
    cfg = load_config(_config(tmp_path))
    res = rescore_gbdt(cfg, tmp_path / 'cb.cbm', None, ('val', 'test'))
    assert res.kind == 'catboost' and res.fills == LEGACY_REL_FILLS and res.label == 'cb_r5'
    test = pl.read_parquet(res.files['test'])
    exp = np.mean([model.predict(fill_positions(val, feats, v).select(feats).to_numpy()) for v in LEGACY_REL_FILLS], 0)
    np.testing.assert_allclose(test['score'].to_numpy(), exp, rtol=1e-5, atol=1e-6)
    assert 0 < res.val_b <= 1 and 0 < res.val_a_ft <= 1


def _nn_setup(tmp_path, stem: str, hp_extra: dict):
    from avito_ranker.nn.ranker import HistoryFeedRanker, save_ranker
    from tests.test_nn_ranker import _toy_store
    from tests.test_nn_stage_b import _toy_hist

    out = tmp_path / 'nn'
    out.mkdir()
    store = _toy_store(40, seed=5)
    store.save(out / 'feeds_val.npz')
    _toy_hist(store, L=6).save(out / 'hist_val.npz')
    torch.manual_seed(0)
    model = HistoryFeedRanker(2, d=16, dropout=0.0, n_layers=1, n_heads=2, max_hist=6)
    hp = {
        'n_num': 2,
        'd': 16,
        'dropout': 0.0,
        'layers': 1,
        'heads': 2,
        'columns': store.columns,
        'history': True,
        **hp_extra,
    }
    save_ranker(model, out / f'{stem}.pt', hp)
    return out, model


def test_nn_rescore_equals_direct_scoring_with_the_recorded_mask(tmp_path):
    from avito_ranker.cli import _nn_cfg
    from avito_ranker.nn.feeds import FeedStore
    from avito_ranker.nn.histories import HistoryStore
    from avito_ranker.nn.ranker import FeedBatcher, score_store
    from avito_ranker.rescore import rescore_nn

    out, model = _nn_setup(tmp_path, 'NN_b_hist_masked_s0', {'masked': ['x0'], 'hist_suffix': ''})
    cfg = load_config(_config(tmp_path, nn_out=out))
    fills = [0.0, 0.5, 1.0]
    res = rescore_nn(cfg, out / 'NN_b_hist_masked_s0.pt', fills, ('val', 'test'), None, _nn_cfg(cfg))
    assert res.label == 'NN_b_hist_masked_s0_r3' and set(res.files) == {'val'}
    got = pl.read_parquet(res.files['val'])
    store, hist = FeedStore.load(out / 'feeds_val.npz'), HistoryStore.load(out / 'hist_val.npz')
    model.eval()
    exp = score_store(model, FeedBatcher(store, torch.device('cpu'), hist, ['x0']), None, fills)
    np.testing.assert_allclose(got['score'].to_numpy(), exp, rtol=1e-5, atol=1e-6)
    unmasked = score_store(
        model, FeedBatcher(FeedStore.load(out / 'feeds_val.npz'), torch.device('cpu'), hist), None, fills
    )
    assert not np.allclose(unmasked, exp)
    assert 0 < res.val_b <= 1
    with pytest.raises(ValueError, match='trained with'):
        rescore_nn(cfg, out / 'NN_b_hist_masked_s0.pt', fills, ('val',), 'x', _nn_cfg(cfg), mask_regex='^x1$')


def test_nn_rescore_refuses_old_masked_checkpoint_without_the_regex(tmp_path):
    from avito_ranker.cli import _nn_cfg
    from avito_ranker.rescore import rescore_nn

    out, _ = _nn_setup(tmp_path, 'NN_b_hist_masked_s0', {})
    cfg = load_config(_config(tmp_path, nn_out=out))
    with pytest.raises(ValueError, match='pass the same --mask-features'):
        rescore_nn(cfg, out / 'NN_b_hist_masked_s0.pt', [0.0], ('val',), None, _nn_cfg(cfg))
    res = rescore_nn(cfg, out / 'NN_b_hist_masked_s0.pt', [0.0], ('val',), None, _nn_cfg(cfg), mask_regex='^x0$')
    assert res.files['val'].exists()
    plain, _ = _nn_setup(tmp_path / 'p', 'NN_b_hist_s0', {}) if (tmp_path / 'p').mkdir() is None else (None, None)
    cfg2 = load_config(_config(tmp_path / 'p', nn_out=plain))
    with pytest.raises(ValueError, match='was not trained with a mask'):
        rescore_nn(cfg2, plain / 'NN_b_hist_s0.pt', [0.0], ('val',), None, _nn_cfg(cfg2), mask_regex='^x0$')
