import numpy as np
import polars as pl
import pytest
import torch
from click.testing import CliRunner

from avito_ranker.nn.encoding import QuantileEncoder
from avito_ranker.nn.numeric import (
    EmbeddedNumeric,
    PeriodicEmbedding,
    PiecewiseLinearEmbedding,
    num_emb_hparams,
    numeric_input,
)
from avito_ranker.nn.ranker import (
    FeedBatcher,
    FeedRanker,
    HistoryFeedRanker,
    ranker_from_hparams,
    save_ranker,
    load_ranker_checkpoint,
    score_store,
    train_ranker,
)
from tests.test_nn_ranker import _toy_store
from tests.test_nn_stage_b import _toy_hist


def test_linear_input_keeps_the_first_checkpoints_keys_and_scores(tmp_path):
    torch.manual_seed(0)
    model = HistoryFeedRanker(2, d=16, dropout=0.0, n_layers=1, n_heads=2, max_hist=6).eval()
    assert isinstance(model.num, torch.nn.Sequential) and {'num.0.weight', 'num.0.bias'} <= set(model.state_dict())
    hp = {'n_num': 2, 'd': 16, 'dropout': 0.0, 'layers': 1, 'heads': 2, 'history': True}
    save_ranker(model, tmp_path / 'old.pt', hp)
    hp2, state = load_ranker_checkpoint(tmp_path / 'old.pt')
    assert num_emb_hparams(hp2)['num_emb'] == 'linear'
    rebuilt = ranker_from_hparams(hp2, state, max_hist=6).eval()
    store = _toy_store(20, seed=3)
    hist = _toy_hist(store, L=6)
    a = score_store(model, FeedBatcher(store, torch.device('cpu'), hist), None, [0.0, 0.5])
    b = score_store(rebuilt, FeedBatcher(store, torch.device('cpu'), hist), None, [0.0, 0.5])
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('mode', ['ple', 'plr'])
def test_embedded_checkpoint_rebuilds_from_its_hparams(tmp_path, mode):
    torch.manual_seed(0)
    ne = {'num_emb': mode, 'num_bins': 8, 'num_dim': 4, 'num_sigma': 0.5}
    model = HistoryFeedRanker(2, d=16, dropout=0.0, n_layers=1, n_heads=2, max_hist=6, **ne).eval()
    assert isinstance(model.num, EmbeddedNumeric)
    save_ranker(
        model, tmp_path / 'm.pt', {'n_num': 2, 'd': 16, 'dropout': 0.0, 'layers': 1, 'heads': 2, 'history': True, **ne}
    )
    hp, state = load_ranker_checkpoint(tmp_path / 'm.pt')
    rebuilt = ranker_from_hparams(hp, state, max_hist=6).eval()
    store = _toy_store(15, seed=4)
    hist = _toy_hist(store, L=6)
    np.testing.assert_array_equal(
        score_store(model, FeedBatcher(store, torch.device('cpu'), hist), None, [0.25]),
        score_store(rebuilt, FeedBatcher(store, torch.device('cpu'), hist), None, [0.25]),
    )
    with pytest.raises(RuntimeError):
        ranker_from_hparams({**hp, 'num_emb': 'linear'}, state, max_hist=6)


def _codes(rng, shape, n_bins):
    x = rng.random(shape).astype(np.float32)
    flat = x.reshape(-1)
    special = np.r_[0.0, 1.0, np.arange(1, n_bins) / n_bins, -0.2, 1.3]
    flat[: len(special)] = special
    return torch.from_numpy(x)


def test_ple_gather_equals_the_explicit_encoding_times_weights():
    torch.manual_seed(1)
    emb = PiecewiseLinearEmbedding(5, n_bins=8, emb_dim=3)
    x = _codes(np.random.default_rng(0), (4, 7, 5), 8)
    enc = emb.encode(x)
    assert enc.min() >= 0 and enc.max() <= 1
    k, w = emb.bins(x)
    assert torch.all(enc.sum(-1) == k.float() + w)
    ref = torch.einsum('blft,fte->blfe', enc, emb.weight) + emb.bias
    torch.testing.assert_close(emb(x), ref, rtol=1e-5, atol=1e-6)


def test_ple_is_continuous_at_knots_and_linear_inside_a_bin():
    torch.manual_seed(2)
    T = 8
    emb = PiecewiseLinearEmbedding(1, n_bins=T, emb_dim=4)
    eps = 1e-5
    knots = torch.arange(1, T) / T
    left, right = emb((knots - eps)[:, None]), emb((knots + eps)[:, None])
    torch.testing.assert_close(left, right, atol=1e-3, rtol=0)
    a, b = torch.tensor([[0.25]]), torch.tensor([[0.375]])
    torch.testing.assert_close(emb((a + b) / 2), (emb(a) + emb(b)) / 2, atol=1e-6, rtol=0)
    torch.testing.assert_close(emb(torch.tensor([[1.7]])), emb(torch.tensor([[1.0]])))


def test_codes_do_not_change_when_the_raw_feature_is_normalized_upstream():
    rng = np.random.default_rng(5)
    raw = np.where(rng.random(20_000) < 0.15, 0.0, rng.exponential(size=20_000))
    variants = {
        'raw': raw,
        'standardized': (raw - raw.mean()) / raw.std(),
        'minmax': (raw - raw.min()) / np.ptp(raw),
        'log1p': np.log1p(raw),
        'ecdf': np.searchsorted(np.sort(raw), raw, side='right') / len(raw),
    }
    codes = {}
    for name, v in variants.items():
        enc = QuantileEncoder(64).fit(pl.DataFrame({'f': v}), ['f'])
        codes[name] = enc.transform_column(v, 'f')
    for name in ('standardized', 'minmax'):
        np.testing.assert_allclose(codes[name], codes['raw'], atol=1e-6)
    torch.manual_seed(0)
    emb = PiecewiseLinearEmbedding(1, n_bins=64, emb_dim=4)
    base_bin = emb.bins(torch.from_numpy(codes['raw'])[:, None])[0]
    for name in ('log1p', 'ecdf'):
        same_bin = emb.bins(torch.from_numpy(codes[name])[:, None])[0] == base_bin
        assert same_bin.float().mean() > 0.995, name
        assert np.abs(codes[name] - codes['raw']).max() <= 1 / 64 + 1e-6, name
    zero_code = codes['raw'][raw == 0.0]
    assert np.all(zero_code == zero_code[0])


def _bumpy_store(n_feeds: int, seed: int):
    s = _toy_store(n_feeds, seed=seed)
    g = np.cos(6 * np.pi * s.x[:, 0].astype(np.float32))
    t = np.zeros_like(s.target)
    for i in range(s.n_feeds):
        a, b = s.offsets[i], s.offsets[i + 1]
        t[a + int(np.argmax(g[a:b]))] = 1
    s.target = t
    return s


def test_per_feature_embeddings_learn_a_non_monotone_relation_the_linear_input_misses():
    train, val = _bumpy_store(400, 10), _bumpy_store(200, 50)
    got = {}
    for mode in ('linear', 'ple', 'plr'):
        torch.manual_seed(0)
        _, res = train_ranker(
            train,
            val,
            np.arange(50),
            {'all': np.arange(200)},
            [0.0],
            d=16,
            hidden=(32,),
            dropout=0.0,
            epochs=6,
            batch_feeds=16,
            lr=3e-3,
            eval_every=50,
            device='cpu',
            seed=0,
            num_emb={'num_emb': mode, 'num_bins': 16, 'num_dim': 8},
        )
        got[mode] = res['all']
    assert got['ple'] > got['linear'] + 0.15 and got['plr'] > got['linear'] + 0.15, got


@pytest.mark.parametrize('mode', ['ple', 'plr'])
def test_bf16_autocast_tracks_fp32(mode):
    torch.manual_seed(3)
    m = numeric_input(6, 16, mode, num_bins=16, num_dim=8)
    x = torch.rand(8, 11, 6)
    with torch.no_grad():
        ref = m(x)
        with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
            low = m(x).float()
    assert torch.isfinite(low).all()
    assert np.corrcoef(ref.flatten().numpy(), low.flatten().numpy())[0, 1] > 0.99


def test_numeric_input_validation():
    with pytest.raises(ValueError, match='num_emb must be one of'):
        numeric_input(3, 8, 'bins')
    with pytest.raises(ValueError, match='n_bins'):
        PiecewiseLinearEmbedding(3, n_bins=1)
    with pytest.raises(ValueError, match='sigma'):
        PeriodicEmbedding(3, sigma=0.0)
    with pytest.raises(ValueError, match='expected 3 features'):
        PiecewiseLinearEmbedding(3)(torch.rand(2, 4))
    store = _toy_store(20)
    with pytest.raises(ValueError, match='unknown num_emb keys'):
        train_ranker(
            store,
            store,
            np.arange(4),
            {},
            [0.0],
            d=8,
            hidden=(8,),
            epochs=1,
            device='cpu',
            num_emb={'num_embed': 'ple'},
        )


def test_param_count_stays_small():
    lin, ple = FeedRanker(72, d=128), FeedRanker(72, d=128, num_emb='ple', num_bins=32, num_dim=16)
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert 0 < n(ple) - n(lin) < 200_000


def _cli_setup(tmp_path):
    out = tmp_path / 'nn'
    out.mkdir()
    for name, n, seed in (('train', 80, 1), ('val', 40, 2), ('test', 20, 3)):
        s = _toy_store(n, seed=seed)
        s.save(out / f'feeds_{name}.npz')
        _toy_hist(s, L=6).save(out / f'hist_{name}.npz')
    cfg = tmp_path / 'configs' / 'c.yaml'
    cfg.parent.mkdir()
    cfg.write_text(
        f'paths:\n  data_root: {tmp_path}\n  artifacts: {tmp_path / "art"}\n  template: {tmp_path / "t.parquet"}\n'
        f'validation:\n  val_b_from_day: 20720\n  es_fraction: 0.2\n  seed: 7\nlgbm: {{}}\n'
        f'nn:\n  out_dir: {out}\n  device: cpu\n  train:\n    d: 16\n    layers: 1\n    heads: 2\n    batch_feeds: 16\n'
        f'    eval_every: 3\n    prefetch: 0\n    num_bins: 8\n    num_dim: 4\n'
    )
    return out, cfg


def test_nn_train_with_ple_writes_a_self_describing_checkpoint_that_rescore_reproduces(tmp_path):
    from avito_ranker.cli import main

    out, cfg = _cli_setup(tmp_path)
    r = CliRunner().invoke(
        main, ['--config', str(cfg), 'nn-train', '--label', 'T', '--history', '--epochs', '1', '--num-emb', 'ple']
    )
    assert r.exit_code == 0, r.output
    assert 'numeric ple bins 8 dim 4' in r.output
    stem = 'T_b_hist_ple_s0'
    hp, _ = load_ranker_checkpoint(out / f'{stem}.pt')
    assert (hp['num_emb'], hp['num_bins'], hp['num_dim']) == ('ple', 8, 4)
    assert (out / f'{stem}_val.parquet').exists() and (out / f'{stem}_test.parquet').exists()
    log = pl.read_csv(tmp_path / 'art' / 'experiments.csv')
    assert log['variant'][0] == 'b_hist_ple_s0' and 'numeric ple' in log['notes'][0]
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


def test_nn_train_default_stays_linear_and_config_can_switch():
    from avito_ranker.cli import _nn_train_cfg

    assert _nn_train_cfg({})['num_emb'] == 'linear'
    assert _nn_train_cfg({'train': {'num_emb': 'plr', 'num_sigma': 0.3}})['num_sigma'] == 0.3
