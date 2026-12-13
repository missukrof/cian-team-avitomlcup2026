import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

from avito_ranker import future_model as FM
from tests.test_future_hist import synth_feeds

ROOT = Path(__file__).resolve().parents[1]


def write_split(d: Path, split: str, feeds: pl.DataFrame, with_target=True):
    (d / split / 'impressions').mkdir(parents=True)
    cols = FM.RAW_COLS + ['user_id'] + (['target'] if with_target else [])
    feeds.select(cols).write_parquet(d / split / 'impressions' / 'part-0.parquet')


def fake_store(st: Path, feeds: pl.DataFrame):
    st.mkdir(parents=True)
    m = feeds['item_id'].list.len().to_numpy()
    np.savez(
        st / 'feeds.npz',
        feed_id=feeds['feed_id'].to_numpy().astype(np.int64),
        c_off=np.r_[0, np.cumsum(m)].astype(np.int64),
    )
    np.savez(st / 'cand.npz', item=np.concatenate(feeds['item_id'].to_list()).astype(np.int64))
    (st / 'emb_split.txt').write_text('train')


def fold_models(md: Path):
    code = (
        "import sys, numpy as np, lightgbm as lgb; from pathlib import Path; md = Path(sys.argv[1]); P = sys.argv[2].split(','); A = sys.argv[3].split(',')\n"
        'rng = np.random.default_rng(0)\n'
        'for k in range(3):\n'
        "    (md / f'f{k}').mkdir(parents=True)\n"
        "    for name, cols in (('fm_B.txt', P), ('fm_A.txt', A)):\n"
        '        X = rng.normal(size=(600, len(cols))); y = (X[:, 0] + rng.normal(size=600) > 0).astype(float)\n'
        "        lgb.train({'objective': 'binary', 'verbose': -1, 'num_leaves': 4, 'seed': k}, lgb.Dataset(X, y, feature_name=list(cols)), 5).save_model(str(md / f'f{k}' / name))\n"
    )
    subprocess.run([sys.executable, '-c', code, str(md), ','.join(FM.PRESENT), ','.join(FM.FEATURES_V1)], check=True)


def test_uf_inputs_end_to_end(tmp_path):
    day = 86400
    tr1, tr2 = synth_feeds(11, n=70, start=1_789_000_000), synth_feeds(12, n=70, start=1_789_000_000 + 3 * day)

    tr1 = tr1.with_columns(pl.Series('feed_id', 75 * np.arange(tr1.height) + 25, dtype=pl.Int32))
    tr2 = tr2.with_columns(pl.Series('feed_id', 75 * np.arange(tr2.height) + 26 + 75 * 1000, dtype=pl.Int32))
    va = synth_feeds(13, n=40, start=1_789_000_000 + 9 * day).with_columns((pl.col('feed_id') + 2000).cast(pl.Int32))
    te = synth_feeds(14, n=40, start=1_789_000_000 + 12 * day).with_columns((pl.col('feed_id') + 3000).cast(pl.Int32))
    data, store, out, md = tmp_path / 'data', tmp_path / 'store', tmp_path / 'store_fm', tmp_path / 'models'
    write_split(data, 'train', pl.concat([tr1, tr2]))
    write_split(data, 'val', va)
    write_split(data, 'test', te, with_target=False)
    for name, f in (('train_a', tr1), ('train_b', tr2), ('val', va), ('test', te)):
        fake_store(store / name, f)
    (store / 'syn_train_a').mkdir()
    (store / 'syn_train_a' / 'syn.npz').write_bytes(b'x')
    (store / 'item_stats').mkdir()
    fold_models(md)
    r = subprocess.run(
        [
            sys.executable,
            '-u',
            str(ROOT / 'scripts/uf_inputs.py'),
            '--data',
            str(data),
            '--stores',
            str(store),
            '--out',
            str(out),
            '--models',
            str(md),
            '--workers',
            '1',
            '--skip-sanity',
        ],
        capture_output=True,
        text=True,
        env={'PYTHONPATH': str(ROOT), 'PATH': '/usr/bin:/bin'},
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert (out / '.uf_done').exists()
    for name, f in (('train_a', tr1), ('train_b', tr2), ('val', va), ('test', te)):
        xs = np.load(out / name / 'xs.npy')
        assert xs.shape == (int(f['item_id'].list.len().sum()), 3) and np.isfinite(xs.astype(np.float32)).all()
        assert (out / name / 'feeds.npz').is_symlink() and not (store / name / 'xs.npy').exists()
    assert (out / 'syn_train_a').is_symlink() and (out / 'item_stats').is_symlink()

    ws = sorted(set(int(x) % FM.RATE for x in tr1['feed_id'].to_list()))[:4]
    code = """
import sys, numpy as np, polars as pl
from pathlib import Path
from avito_ranker import future_model as FM
data, md, out, ws = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), [int(x) for x in sys.argv[4].split(',')]
tst = FM.read_split_rows([data / 'test' / 'impressions' / 'part-0.parquet'])
hz = FM.test_horizons(tst.select('feed_id', 'timestamp').unique()['timestamp'].to_numpy(), int(tst['timestamp'].max()))['test']
rows_all = FM.read_split_rows([data / 'train' / 'impressions' / 'part-0.parquet'])
data_end = int(rows_all['timestamp'].max())
parts = []
for w in ws:
    rows = rows_all.filter(pl.col('feed_id') % FM.RATE == w)
    src = FM.make_source(rows)
    rng = np.random.default_rng([0, w, 991])
    fd = rows.select('feed_id', 'timestamp').unique().sort('feed_id')
    ft = fd['timestamp'].to_numpy().astype(np.int64)
    h = rng.choice(np.asarray(hz, np.int64), fd.height, replace=True)
    pp = rng.uniform(FM.FX_PAST[0], FM.FX_PAST[1], fd.height).astype(np.int64)
    e = pl.DataFrame({'feed_id': fd['feed_id'], 'fut_end': np.minimum(ft + h, data_end), 'past_start': ft - pp})
    r2 = rows.join(e, on='feed_id', how='left')
    _, A = FM.load_models(md / f'f{w % 3}')
    parts.append(FM.fx_unique_keys(FM.fx_input_frame(r2, src, r2['fut_end'].to_numpy(), r2['past_start'].to_numpy(), A)))
pl.concat(parts).write_parquet(out)
"""
    subprocess.run(
        [sys.executable, '-c', code, str(data), str(md), str(tmp_path / 'want.parquet'), ','.join(map(str, ws))],
        check=True,
        env={'PYTHONPATH': str(ROOT), 'PATH': '/usr/bin:/bin'},
    )
    want = pl.read_parquet(tmp_path / 'want.parquet')
    xs_a = np.load(out / 'train_a' / 'xs.npy').astype(np.float32)
    keys_a = pl.DataFrame(
        {
            'feed_id': np.repeat(tr1['feed_id'].to_numpy().astype(np.int64), tr1['item_id'].list.len().to_numpy()),
            'item_id': np.concatenate(tr1['item_id'].to_list()).astype(np.int64),
        }
    ).with_row_index('row')
    j = keys_a.join(want, on=['feed_id', 'item_id'], how='inner')
    got = xs_a[j['row'].to_numpy()]
    np.testing.assert_allclose(got[:, 0], j['adj'].to_numpy(), atol=2e-3, rtol=2e-3)
    np.testing.assert_allclose(got[:, 1], j['cov'].to_numpy(), atol=1e-6)
    np.testing.assert_allclose(got[:, 2], j['obs'].to_numpy() / 24.0, atol=2e-2, rtol=2e-3)
    assert j.height > 20 and np.abs(j['adj'].to_numpy()).max() > 0
