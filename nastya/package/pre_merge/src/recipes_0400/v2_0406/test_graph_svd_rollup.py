import numpy as np
import polars as pl

from recipes_0400.v2_0406.module_d_graph_svd import _events_frame, _partial_from_events, rollup_partials


def _eager(frames: list[pl.DataFrame], max_day: int | None) -> pl.DataFrame:
    hist = pl.concat(frames)
    sub = hist if max_day is None else hist.filter(pl.col('day') < max_day)
    if sub.height == 0:
        return rollup_partials([], max_day)
    return (
        sub.group_by('item_id')
        .agg(
            [
                pl.len().alias('h_u_tot'),
                (pl.col('et') == 1).sum().alias('h_et1'),
                (pl.col('et') == 2).sum().alias('h_et2'),
                (pl.col('et') >= 3).sum().alias('h_et3p'),
                pl.col('u0').mean().alias('au0'),
                pl.col('u1').mean().alias('au1'),
                pl.col('u2').mean().alias('au2'),
                pl.col('u3').mean().alias('au3'),
            ]
        )
        .sort('item_id')
    )


def main() -> None:
    rng = np.random.default_rng(0)
    frames = []
    for n_feed, hist_len in ((4, 6), (3, 5)):
        uid = np.array([0, 1, 1, 2][:n_feed], np.int64)
        day = rng.integers(1, 8, size=n_feed).astype(np.int32)
        uemb = rng.normal(size=(n_feed, 4)).astype(np.float32)
        uemb_n = uemb / np.maximum(np.linalg.norm(uemb, axis=1, keepdims=True), 1e-8)
        hitem = rng.integers(1, 12, size=n_feed * hist_len).astype(np.int64)
        het = rng.integers(1, 5, size=n_feed * hist_len).astype(np.int8)
        f_idx = np.repeat(np.arange(n_feed, dtype=np.int32), hist_len)
        frames.append(_events_frame(hitem, uid, day, het, uemb_n, f_idx))
    parts = [_partial_from_events(df) for df in frames]
    for max_day in (None, 5, 1):
        got = rollup_partials(parts, max_day).sort('item_id')
        exp = _eager(frames, max_day)
        assert got['item_id'].to_list() == exp['item_id'].to_list(), (max_day, got, exp)
        for col in ('h_u_tot', 'h_et1', 'h_et2', 'h_et3p', 'au0', 'au1', 'au2', 'au3'):
            np.testing.assert_allclose(
                got[col].to_numpy().astype(np.float64),
                exp[col].to_numpy().astype(np.float64),
                rtol=1e-6,
                atol=1e-6,
            )
    assert rollup_partials([], None).height == 0
    print('rollup matches eager')


if __name__ == '__main__':
    main()
