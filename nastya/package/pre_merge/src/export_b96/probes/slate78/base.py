from pathlib import Path
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'files/competition'
KEY = ['feed_id', 'item_id']
PUB_END = 1790497920
GATE = 0.0015


def scores(path, col, alias):
    return pl.read_parquet(ROOT / path, columns=KEY + [col]).select(
        pl.col(KEY).cast(pl.Int64), pl.col(col).cast(pl.Float64).alias(alias)
    )


def base(split, all_val=False, full_test=False):
    val = split == 'val'
    col = 's60' if val else 'score'

    def key(num, folder):
        name = f'val_K{num}' if val else f'test_K{num}_raw'
        return scores(f'tmp/i{folder}/{name}.parquet', col, f'k{num}')

    files = str(DATA / split / 'impressions/*.parquet')
    meta = pl.read_parquet(
        files,
        columns=['feed_id', 'timestamp', 'user_id', 'item_id', 'category_id'] + (['target'] if val else []),
    )
    last = meta.filter(pl.col('user_id') != 0).sort('timestamp', 'feed_id').group_by('user_id').last()['feed_id']
    meta = meta.with_columns(
        ((pl.col('user_id') == 0) | pl.col('feed_id').is_in(last)).alias('eval'),
        pl.col('item_id').list.len().alias('m'),
    )
    if not val and not full_test:
        meta = meta.filter(pl.col('timestamp') <= PUB_END)
    if val:
        meta = meta.with_columns((((pl.col('timestamp').cast(pl.Int64) + 10800) // 86400) >= 20720).alias('b'))
    d = meta.explode(['item_id', 'category_id'] + (['target'] if val else [])).with_columns(pl.col(KEY).cast(pl.Int64))
    for frame in [
        key(6, 421),
        key(7, 423),
        scores(f'a100_2026-11-16/lf_keys_final/stack_K6_{split}.parquet', 'a', 'lf'),
    ]:
        d = d.join(frame, on=KEY, how='left', validate='1:1')
    if d['k6'].null_count() or d['k7'].null_count():
        raise ValueError('missing raw key rows')
    d = d.with_columns(pl.when(pl.col('m') <= 40).then(pl.col('k7')).otherwise(pl.col('k6')).alias('raw'))
    d = d.with_columns(
        pl.when(pl.col('lf').is_not_null()).then(1e6 + pl.col('lf')).otherwise(pl.col('raw')).alias('final')
    )
    count = d.group_by('feed_id').agg(pl.col('lf').count().alias('n'), pl.col('m').first())
    if count.filter(pl.col('n') != pl.when(pl.col('m') > 40).then(pl.min_horizontal('m', 64)).otherwise(0)).height:
        raise ValueError('incomplete LF control')
    if not val:
        ref = scores('submissions/cand_probe_sfr3short_77long.parquet', 'score', 'ref')
        d = d.join(ref, on=KEY, how='left', validate='1:1')

        def order(col):
            return d.sort(['feed_id', col, 'item_id'], descending=[False, True, False])['item_id']

        if d['ref'].null_count() or not order('ref').equals(order('final')):
            raise ValueError('control does not reproduce submission 78')
    return (d if (val and all_val) or full_test else d.filter(pl.col('eval'))).sort(KEY)


def summary(v, p, col, strata, new_input=True):
    if 'eval' in v.columns:
        primary = summary(v.filter(pl.col('eval')).drop('eval'), p, col, strata, new_input)
        check = summary(v.drop('eval'), p, col, strata, new_input)
        primary['all_val'] = {k: check[k] for k in ('A', 'B', 'mean', 'passes_val')}
        primary['eligible'] = bool(primary.get('eligible') and check['passes_val'])
        return primary
    days = [v.filter(pl.col('b') == b) for b in (False, True)]
    delta = [float(q[col].mean()) for q in days]
    mean = float(np.mean(delta))
    result = dict(A=delta[0], B=delta[1], mean=mean, passes_val=min(delta) > 0 and mean >= GATE)
    means, variances = [], []
    for day in days:
        mu = var = 0.0
        for value, grp in p.group_by(strata):
            cell = day.filter(pl.col(strata) == value[0])[col].to_numpy()
            if len(cell) < 2:
                return {
                    **result,
                    'forecast': None,
                    'eligible': False,
                    'reason': 'insufficient val coverage in a Public stratum',
                }
            weight = grp.height / p.height
            mu += weight * cell.mean()
            var += weight * cell.var(ddof=1)
        means.append(mu)
        variances.append(var)
    pred = float((0.95 if new_input else 1.0) * np.mean(means))
    se = float(np.sqrt(np.mean(variances) / p.height))
    return {
        **result,
        'forecast': pred,
        'transfer_range': sorted([0.6 * pred, 1.2 * pred]) if new_input else None,
        'paired_public_se': se,
        'eligible': bool(result['passes_val'] and pred > 0 and pred >= 2 * se),
    }
