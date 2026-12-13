import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import break_ties_fp32, verify_submission_frame


def export(template, predictions, output):
    keys = ['feed_id', 'item_id']
    sample = pl.read_parquet(template, columns=keys)
    source = pl.read_parquet(predictions, columns=keys + ['score']).cast(dict(sample.schema))
    if source.height != sample.height:
        raise ValueError('Wrong number of scores')
    aligned = sample.with_row_index('_row').join(source, on=keys, how='left', validate='1:1').sort('_row')
    scores = aligned['score']
    if scores.null_count() or not scores.is_finite().all():
        raise ValueError('Missing or invalid scores')
    s = break_ties_fp32(sample['feed_id'].to_numpy(), sample['item_id'].to_numpy(), scores.to_numpy())
    tmp = output.with_suffix('.tmp')
    sample.with_columns(pl.Series('score', s)).write_parquet(tmp)
    report = verify_submission_frame(pl.read_parquet(tmp), sample)
    tmp.replace(output)
    print(output, report)


if __name__ == '__main__':
    export(*map(Path, sys.argv[1:]))
