"""Применить правило rule_future_feed (116 лент test с известным будущим) к любому сабмиту.

Зачем нужно:
  В 116 лентах test (13 081 строка) у того же пользователя есть более поздняя лента в test.
  В c51a/c51b (без fut116) эти 116 лент были ошибочно обнулены (0.0);
  в c51b_fut116 (0.4042396924 LB, +0.433e-4 к c51b на Public LB и ещё 2-6 лент на Private)
  в этих 116 лентах возвращаются скоры правила c36/c46a:
      rule_c36_future_override = 0.3 * z(a6_new4d) + 0.7 * z(st)
  (где st = z(lgb_leak) + 0.1 * z(mine)).

  ВАЖНО: если вы используете совместный стек с Сашиным post-leak (leak_sub + leak_link_sub),
  проверьте пересечение 116 лент с вашими leak_sub-лентами, чтобы не перезаписать более сильное
  правило, или применяйте rule_c36_future_override там, где нет вашего собственного future-override.

Запуск:
  python apply_rule_future_feed.py \
      --in-parquet /path/to/raw_test.parquet \
      --out-parquet /path/to/out_fut116.parquet \
      --parts-dir $SHARED/kirill/avito_latest_1206/parts

Проверка на c51b_test.parquet:
  python apply_rule_future_feed.py \
      --in-parquet $SHARED/kirill/avito_latest_1206/c51b_test.parquet \
      --out-parquet work/tmp/check_c51b_fut116.parquet \
      --reference $SHARED/kirill/avito_latest_1206/c51b_fut116_test.parquet
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd


EXPECTED_ROWS = 2_904_806
EXPECTED_FUT_FEEDS = 116
EXPECTED_FUT_ROWS = 13_081


def apply_rule_future_feed(
    base_df: pd.DataFrame,
    mask_df: pd.DataFrame,
    override_df: pd.DataFrame,
) -> pd.DataFrame:
    """Replace scores in the 116 future-feed test feeds with override_df scores."""
    if len(base_df) != EXPECTED_ROWS:
        raise ValueError(f'Expected {EXPECTED_ROWS} rows, got {len(base_df)}')
    for name, other in (('rule_future_feed_test', mask_df), ('rule_c36_future_override_test', override_df)):
        if not (
            (base_df['feed_id'].to_numpy() == other['feed_id'].to_numpy()).all()
            and (base_df['item_id'].to_numpy() == other['item_id'].to_numpy()).all()
        ):
            raise ValueError(f'Key order mismatch vs {name}')

    fut_mask = mask_df['score'].to_numpy() > 0.5
    n_rows = int(fut_mask.sum())
    n_feeds = int(base_df.loc[fut_mask, 'feed_id'].nunique())
    if n_rows != EXPECTED_FUT_ROWS or n_feeds != EXPECTED_FUT_FEEDS:
        raise ValueError(f'Unexpected future mask: {n_feeds} feeds, {n_rows} rows')

    scores = np.where(
        fut_mask,
        override_df['score'].to_numpy(dtype=np.float32),
        base_df['score'].to_numpy(dtype=np.float32),
    ).astype(np.float32)

    out = pd.DataFrame(
        {
            'feed_id': base_df['feed_id'].to_numpy(dtype=np.int32),
            'item_id': base_df['item_id'].to_numpy(dtype=np.int32),
            'score': scores,
        }
    )
    if out['score'].isna().any() or not np.isfinite(out['score'].to_numpy()).all():
        raise ValueError('NaN/Inf in output scores')
    const_feeds = int((out.groupby('feed_id')['score'].std() == 0.0).sum())
    if const_feeds != 0:
        raise ValueError(f'Found {const_feeds} constant-score feeds')
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--in-parquet', type=Path, required=True)
    parser.add_argument('--out-parquet', type=Path, required=True)
    parser.add_argument('--parts-dir', type=Path, default=Path(__file__).resolve().parent / 'parts')
    parser.add_argument('--reference', type=Path, default=None)
    args = parser.parse_args()

    base_df = pd.read_parquet(args.in_parquet)
    mask_df = pd.read_parquet(args.parts_dir / 'rule_future_feed_test.parquet')
    override_df = pd.read_parquet(args.parts_dir / 'rule_c36_future_override_test.parquet')

    out = apply_rule_future_feed(base_df, mask_df, override_df)
    args.out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out_parquet, index=False, compression='zstd')
    md5 = hashlib.md5(args.out_parquet.read_bytes()).hexdigest()
    print(f'Wrote {args.out_parquet} ({len(out)} rows, md5={md5})')

    if args.reference is not None:
        ref = pd.read_parquet(args.reference)
        fut_mask = mask_df['score'].to_numpy() > 0.5
        diff = np.abs(out['score'].to_numpy() - ref['score'].to_numpy())
        print(
            f'vs reference: max_diff={float(diff.max()):.2e}, '
            f'fut116_max_diff={float(diff[fut_mask].max()):.2e}, '
            f'nonfut_max_diff={float(diff[~fut_mask].max()):.2e}'
        )


if __name__ == '__main__':
    main()
