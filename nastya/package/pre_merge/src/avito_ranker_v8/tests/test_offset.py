import numpy as np
import polars as pl
import pytest
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v2.teacher import feed_log_softmax
from avito_ranker_v8 import train
from avito_ranker_v8.crosspop import build as build_crosspop, half
from avito_ranker_v8.e4 import E4, E4Store
from avito_ranker_v8.offset import build, fold_of_rows


def _scores(split, rng, out):
    with np.load(C.STORE / split / 'feeds.npz') as f, np.load(C.STORE / split / 'cand.npz') as c:
        fid = np.repeat(f['feed_id'].astype(np.int64), np.diff(f['c_off']))
        item = c['item'].astype(np.int64)
    for h in ('h0', 'h1'):
        pl.DataFrame(
            {'feed_id': fid, 'item_id': item, 'score': rng.normal(size=len(item)).astype(np.float32)}
        ).write_parquet(out / f'{h}_{split}.parquet')


def test_offset_files_follow_the_training_fold_mapping(env, tmp_path):
    rng = np.random.default_rng(3)
    for path in sorted(p for p in C.STORE.glob('train_*') if (p / 'cand.npz').exists()):
        with np.load(path / 'feeds.npz') as f:
            lp = feed_log_softmax(rng.normal(size=int(f['c_off'][-1])).astype(np.float32), f['c_off']).astype(
                np.float16
            )
        np.save(path / 'teacher_toy.npy', lp)
    for split in ('val', 'test'):
        _scores(split, rng, tmp_path)
    build('toy', 'toy', str(tmp_path / 'h0'), str(tmp_path / 'h1'))
    train0 = sorted(p for p in C.STORE.glob('train_*') if (p / 'cand.npz').exists())[0]
    assert (train0 / 'offset_toy.npy').is_symlink()
    np.testing.assert_array_equal(np.load(train0 / 'offset_toy.npy'), np.load(train0 / 'teacher_toy.npy'))
    path = C.STORE / 'val'
    fid, fold, c_off = fold_of_rows(path)
    with np.load(path / 'feeds.npz') as f:
        users = f['user_id'].astype(np.int64)
        np.testing.assert_array_equal(
            np.repeat(np.where(users == 0, half(f['feed_id'].astype(np.int64)), half(users)), np.diff(c_off)), fold
        )
    s0 = pl.read_parquet(tmp_path / 'h0_val.parquet')['score'].to_numpy()
    s1 = pl.read_parquet(tmp_path / 'h1_val.parquet')['score'].to_numpy()
    want = feed_log_softmax(np.where(fold == 0, s1, s0).astype(np.float32), c_off)
    got = np.load(path / 'offset_toy.npy').astype(np.float32)
    np.testing.assert_allclose(got, want, atol=2e-2)
    sums = np.add.reduceat(np.exp(got), c_off[:-1])
    np.testing.assert_allclose(sums, 1.0, atol=2e-2)


def test_model_adds_offset_to_click_score_only(env):
    st = E4Store(C.STORE / 'val', 32, offset='toy')
    plain = E4Store(C.STORE / 'val', 32)
    idx = np.arange(4)
    b, p = st.batch(idx, 'cpu'), plain.batch(idx, 'cpu')
    torch.manual_seed(0)
    with_off = E4(n_x=5, d=24, heads=4, layers=1, decoder_layers=1, lmax=32, dropout=0, aux=True, offset='toy').eval()
    without = E4(n_x=5, d=24, heads=4, layers=1, decoder_layers=1, lmax=32, dropout=0, aux=True).eval()
    without.load_state_dict(with_off.state_dict())
    with torch.no_grad():
        s1, o1 = with_off(b, return_aux=True)
        s0, o0 = without(p, return_aux=True)
    valid = b['c_valid']
    torch.testing.assert_close(s1[valid], s0[valid] + b['offset'][valid])
    torch.testing.assert_close(o1, o0)
    with pytest.raises(ValueError):
        with_off(p)


def test_offset_flag_trains_and_exports(env):
    build_crosspop(chunk=1)
    common = [
        '--train',
        'train_0_1',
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
        '--metric_dim',
        '8',
        '--crosspop',
        '--offset',
        'toy',
        '--calibrated',
        '--click_form',
        'vs_negatives',
        '--aux',
        '1',
        '--budget',
        '500',
        '--score_budget',
        '500',
        '--cycles',
        '1',
        '--max_steps',
        '6',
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
    done = train.main(['--arch', 'e4', '--tag', 'eres'] + common + ['--score_test'])
    assert not done['skipped_updates']
    _, cfg = train.load_model('eres', 'cpu')
    assert cfg['offset'] == 'toy'
    first = pl.read_parquet(C.art('e4_eres_val.parquet'))
    assert first['score'].is_finite().all()
    train.main(['--predict_e4', 'eres', '--device', 'cpu', '--workers', '1', '--score_budget', '500'])
    assert pl.read_parquet(C.art('e4_eres_val.parquet')).equals(first)
