from audit_final8 import (
    Split,
    ROOT,
    SUB_DIR,
    R6,
    REGIMES,
    np,
    pl,
    torch,
    json,
    ndcg_pessimistic_per_feed,
    _load_col,
    _load_split,
    _reproduce_real_final6,
    zfeed,
    reorder,
    moscow_day,
    verify_submission_frame,
)


def ease(data, split):
    return sum(
        _load_col(R6 / f'run_{n}/out/{n}_delta_{split}.parquet', data.keys, n + '_delta')
        for n in ('ease_v2', 'sc_ease')
    )


def score(v, a, b, delta):
    base = np.where(v.seg[v.code] == 1, b, a)
    return reorder(v, 1.5 * zfeed(v.code, base) + delta)


def main():
    torch.set_num_threads(4)
    v = Split('val')
    delta = ease(v, 'val')
    names = {'fresh': 'val', **REGIMES}
    m, h, seg = v.m[v.code], v.h[v.code], v.seg[v.code]
    views = {r: _load_split(v.keys, v.code, m, seg, s) for r, s in names.items()}
    y = v.y.numpy()
    f6 = _reproduce_real_final6(
        views, v.fid, v.uid, v.ts, v.off, v.m, v.h, v.code, m, h, (v.uid[v.code] == 0).astype('float32'), v.seg, seg, y
    )
    f8 = np.load(ROOT / 'submissions/final8_bag_coh_skm_val.npz')
    for k in ('feed_id', 'item_id'):
        np.testing.assert_array_equal(f8[k], v.keys[k].to_numpy())
    ref = np.load(SUB_DIR / 'final68_metrics.npz')
    np.testing.assert_array_equal(ref['feed_id'], v.fid)
    late = moscow_day(v.ts) >= min(moscow_day(v.ts)) + 2
    report = {}
    for r in names:
        metric = lambda s: ndcg_pessimistic_per_feed(v.code, y, s)
        a = metric(score(v, f6[r], f8[r], delta))
        d = a - metric(f6[r])
        ten = metric(1.5 * zfeed(v.code, f6[r]) + delta)
        report[r] = dict(
            ndcg=a[v.keep].mean(),
            delta=d[v.keep].mean(),
            se=d[v.keep].std(ddof=1) / np.sqrt(v.keep.sum()),
            early=d[v.keep & ~late].mean(),
            late=d[v.keep & late].mean(),
            vs10=(a - ten)[v.keep].mean(),
            vs68=(a - ref['mid_' + r])[v.keep].mean(),
        )
    if all(min(report[r][k] for k in ['early', 'late', 'vs10', 'vs68']) > 0 for r in ['pub_k4', 'priv_k7']):
        t = Split('test')
        s = score(
            t,
            _load_col(SUB_DIR / 'final6_v2_record_verified.parquet', t.keys),
            _load_col(ROOT / 'submissions/final8_bag_coh_skm.parquet', t.keys),
            ease(t, 'test'),
        )
        template = pl.read_parquet(R6 / 'sample_submission.parquet').select('feed_id', 'item_id')
        frame = t.keys.drop('_r').with_columns(pl.Series('score', s))
        sub = (
            template.with_row_index('_i')
            .join(frame, on=template.columns, how='left', validate='1:1')
            .sort('_i')
            .drop('_i')
        )
        tmp = SUB_DIR / 'dec6_mid_ease_sp.tmp'
        sub.write_parquet(tmp)
        report['verify'] = verify_submission_frame(pl.read_parquet(tmp), template)
        tmp.replace(tmp.with_suffix('.parquet'))
    (SUB_DIR / 'dec6_combination.json').write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == '__main__':
    main()
