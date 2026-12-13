"""Build per-feed z-scored test/val component parquets for F7e, V2, and F7V2S601.

Usage:
    python build_f7v2s601_test.py \
        --runs-root /path/to/avito_cup_gemini \
        --keys-parquet /path/to/keys_cup3_test_dataorder.parquet \
        --out-dir /path/to/stack_out
"""

import argparse
import os
import numpy as np
import polars as pl


F7E_RUNS = [
    'gemini_v6cf_cb2_s201',
    'gemini_v6cf_priv_s202',
    'gemini_v6cf_cb2_s203',
    'gemini_v6cf_priv_d320_s213',
    'gemini_v6cf_priv_s214',
    'gemini_v6cf_priv_d320_s215',
    'gemini_v6cf_priv_d320_e3_s216',
]

V2_RUNS = [
    'gemini_v6cf_v2_s214_d1113',
    'gemini_v6cf_v2_s213_d320_d1113',
    'gemini_v6cf_v2_s215_d320_d1113',
]

S601_RUN = 'gemini_v2_d256_pop14_cf24_s601'


def zfeed(fids: np.ndarray, arr: np.ndarray) -> np.ndarray:
    df = pl.DataFrame({'f': fids, 's': arr.astype(np.float64)})
    return df.select(
        ((pl.col('s') - pl.col('s').mean().over('f')) / (pl.col('s').std(ddof=0).over('f') + 1e-12))
        .fill_nan(0.0)
        .alias('z')
    )['z'].to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs-root', required=True, help='Root containing runs/, runs_v2/, runs_v2_full/')
    ap.add_argument('--keys-parquet', required=True, help='Parquet with feed_id, item_id in cup3 row order')
    ap.add_argument('--split', default='test', choices=['val', 'test'])
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    keys = pl.read_parquet(args.keys_parquet, columns=['feed_id', 'item_id']).with_columns(
        pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64)
    )
    fids = keys['feed_id'].to_numpy()
    npy_name = f'{args.split}_zs.npy'

    def load_z(path: str) -> np.ndarray:
        a = np.load(path).astype(np.float64).ravel()
        assert len(a) == keys.height and np.isfinite(a).all(), (path, len(a), keys.height)
        return zfeed(fids, a)

    f7e = zfeed(fids, sum(load_z(f'{args.runs_root}/runs/{nm}/{npy_name}') for nm in F7E_RUNS) / len(F7E_RUNS))
    v2 = zfeed(fids, sum(load_z(f'{args.runs_root}/runs_v2/{nm}/{npy_name}') for nm in V2_RUNS) / len(V2_RUNS))
    s601 = load_z(f'{args.runs_root}/runs_v2_full/{S601_RUN}/{npy_name}')

    f7v2s601 = zfeed(fids, 12.0 * f7e + 3.0 * v2 + 1.0 * s601)
    assert np.isfinite(f7v2s601).all()

    for name, arr in [
        (f'y_GEMINI_F7E_{args.split}.parquet', f7e),
        (f'y_GEMINI_V2_{args.split}.parquet', v2),
        (f'y_GEMINI_F7V2S601_{args.split}.parquet', f7v2s601),
    ]:
        out_path = os.path.join(args.out_dir, name)
        keys.with_columns(pl.Series('score', arr)).write_parquet(out_path)
        print(f'WROTE {out_path} rows={len(arr)} std={float(arr.std()):.6f}')


if __name__ == '__main__':
    main()
