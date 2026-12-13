from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from ln import data as LN_D
from recipes_0400.common.constants import CUT_DAYS, moscow_day

N_GRAPH_FEATURES = 8


def _events_frame(hitem, uid, day, het, uemb_n, f_idx) -> pl.DataFrame:
    """One shard, same rows the eager path used to keep: anonymous users dropped, unique (item, user, type)."""
    return (
        pl.DataFrame(
            {
                'item_id': hitem,
                'uid': uid[f_idx],
                'day': day[f_idx],
                'et': het,
                'u0': uemb_n[f_idx, 0],
                'u1': uemb_n[f_idx, 1],
                'u2': uemb_n[f_idx, 2],
                'u3': uemb_n[f_idx, 3],
            }
        )
        .filter(pl.col('uid') != 0)
        .unique(subset=['item_id', 'uid', 'et'], keep='last')
    )


def _partial_from_events(df: pl.DataFrame) -> pl.DataFrame:
    """Per (item, day) sums. Summing these across shards matches a concat-then-groupby."""
    schema = {
        'item_id': pl.Int64,
        'day': pl.Int32,
        'n': pl.UInt32,
        'e1': pl.UInt32,
        'e2': pl.UInt32,
        'e3': pl.UInt32,
        'su0': pl.Float64,
        'su1': pl.Float64,
        'su2': pl.Float64,
        'su3': pl.Float64,
    }
    if df.height == 0:
        return pl.DataFrame(schema=schema)
    return df.group_by(['item_id', 'day']).agg(
        [
            pl.len().alias('n'),
            (pl.col('et') == 1).sum().alias('e1'),
            (pl.col('et') == 2).sum().alias('e2'),
            (pl.col('et') >= 3).sum().alias('e3'),
            pl.col('u0').sum().alias('su0'),
            pl.col('u1').sum().alias('su1'),
            pl.col('u2').sum().alias('su2'),
            pl.col('u3').sum().alias('su3'),
        ]
    )


def rollup_partials(parts: list[pl.DataFrame], max_day: int | None) -> pl.DataFrame:
    """Item-level counts and audience means. max_day is an exclusive cutoff, same as the old filter."""
    empty = pl.DataFrame(
        schema={
            'item_id': pl.Int64,
            'h_u_tot': pl.UInt32,
            'h_et1': pl.UInt32,
            'h_et2': pl.UInt32,
            'h_et3p': pl.UInt32,
            'au0': pl.Float64,
            'au1': pl.Float64,
            'au2': pl.Float64,
            'au3': pl.Float64,
        }
    )
    kept = [p for p in parts if p.height]
    if not kept:
        return empty
    partial = pl.concat(kept)
    if max_day is not None:
        partial = partial.filter(pl.col('day') < max_day)
    if partial.height == 0:
        return empty
    return partial.group_by('item_id').agg(
        [
            pl.col('n').sum().alias('h_u_tot'),
            pl.col('e1').sum().alias('h_et1'),
            pl.col('e2').sum().alias('h_et2'),
            pl.col('e3').sum().alias('h_et3p'),
            (pl.col('su0').sum() / pl.col('n').sum()).alias('au0'),
            (pl.col('su1').sum() / pl.col('n').sum()).alias('au1'),
            (pl.col('su2').sum() / pl.col('n').sum()).alias('au2'),
            (pl.col('su3').sum() / pl.col('n').sum()).alias('au3'),
        ]
    )


def build_graph_features_for_store(store: Path, train_tags: list[str] | None = None) -> None:
    meta_p = store / 'graph_svd_meta.json'
    if meta_p.exists():
        print(f'[graph_svd] meta exists, skip ({meta_p})', flush=True)
        return
    t0 = time.time()
    if train_tags is None:
        train_tags = LN_D.train_tags()

    all_tags = list(train_tags) + ['val', 'test']
    parts: list[pl.DataFrame] = []
    cand_parts: list[np.ndarray] = []
    print(f'[graph_svd] start, {len(all_tags)} shards', flush=True)
    for tg in all_tags:
        st = store / tg
        if not (st / 'hitem.npy').exists():
            print(f'[graph_svd] {tg}: no hitem, skip', flush=True)
            continue
        with np.load(st / 'feeds.npz') as f:
            uid = f['user_id'].astype(np.int64)
            ts = f['ts'].astype(np.int64)
            hoff = f['h_off'].astype(np.int64)
            uemb = f['uemb'].astype(np.float32)
            uemb_n = uemb / np.maximum(np.linalg.norm(uemb, axis=1, keepdims=True), 1e-8)
        with np.load(st / 'hist.npz') as h:
            het = h['typ'].astype(np.int8)
        hitem = np.asarray(np.load(st / 'hitem.npy'), dtype=np.int64)
        if tg.startswith('train_'):
            with np.load(st / 'cand.npz') as c:
                cand_parts.append(np.unique(c['item'].astype(np.int64)))
        day = moscow_day(ts).astype(np.int32)
        hlens = np.diff(hoff)
        f_idx = np.repeat(np.arange(len(uid), dtype=np.int32), hlens)
        ev = _events_frame(hitem, uid, day, het, uemb_n, f_idx)
        parts.append(_partial_from_events(ev))
        print(f'[graph_svd] {tg}: events={len(hitem)} kept={ev.height}', flush=True)
        del hitem, ev, uid, uemb, uemb_n, het, f_idx

    cold_train_arr = np.unique(np.concatenate(cand_parts)) if cand_parts else np.zeros(0, np.int64)
    agg_fresh = rollup_partials(parts, None)
    agg_k4 = rollup_partials(parts, CUT_DAYS['k4'])
    agg_k7 = rollup_partials(parts, CUT_DAYS['k7'])
    print(f'[graph_svd] rollup items fresh={agg_fresh.height} k4={agg_k4.height} k7={agg_k7.height}', flush=True)

    def _compute_split(tag: str, agg_df: pl.DataFrame, out_name: str) -> None:
        st = store / tag
        with np.load(st / 'feeds.npz') as f:
            coff = f['c_off'].astype(np.int64)
            uemb = f['uemb'].astype(np.float32)
            uemb_n = uemb / np.maximum(np.linalg.norm(uemb, axis=1, keepdims=True), 1e-8)
        with np.load(st / 'cand.npz') as c:
            item = c['item'].astype(np.int64)
        M = np.diff(coff)
        code = np.repeat(np.arange(len(M), dtype=np.int64), M)
        j = pl.DataFrame({'item_id': item}).join(agg_df, on='item_id', how='left').fill_null(0.0)
        tot = j['h_u_tot'].to_numpy().astype(np.float32)
        e1 = j['h_et1'].to_numpy().astype(np.float32)
        e2 = j['h_et2'].to_numpy().astype(np.float32)
        e3 = j['h_et3p'].to_numpy().astype(np.float32)
        au = np.column_stack(
            [j['au0'].to_numpy(), j['au1'].to_numpy(), j['au2'].to_numpy(), j['au3'].to_numpy()]
        ).astype(np.float32)
        au_n = au / np.maximum(np.linalg.norm(au, axis=1, keepdims=True), 1e-8)
        aud_cos = (au_n * uemb_n[code, :4]).sum(axis=1)
        is_cold = (~np.isin(item, cold_train_arr)).astype(np.float32)
        in_hist_cold = is_cold * (tot > 0).astype(np.float32)

        out = np.zeros((len(item), N_GRAPH_FEATURES), dtype=np.float16)
        out[:, 0] = np.log1p(tot).astype(np.float16)
        out[:, 1] = np.log1p(e1).astype(np.float16)
        out[:, 2] = np.log1p(e2).astype(np.float16)
        out[:, 3] = np.log1p(e3).astype(np.float16)
        out[:, 4] = ((e2 + e3) / np.maximum(tot, 1.0)).astype(np.float16)
        out[:, 5] = aud_cos.astype(np.float16)
        out[:, 6] = np.tanh(tot / 10.0).astype(np.float16)
        out[:, 7] = in_hist_cold.astype(np.float16)
        np.save(st / out_name, out)

    for tg in train_tags:
        _compute_split(tg, agg_k7, 'graph_svd8.npy')
    _compute_split('val', agg_fresh, 'graph_svd8.npy')
    _compute_split('val', agg_k4, 'graph_svd8_k4.npy')
    _compute_split('val', agg_k7, 'graph_svd8_k7.npy')
    _compute_split('test', agg_fresh, 'graph_svd8.npy')

    meta_p.write_text(json.dumps({'n_features': N_GRAPH_FEATURES, 'elapsed_sec': round(time.time() - t0, 1)}, indent=2))
    print(f'[graph_svd] Built causal 8D history-graph features in {time.time() - t0:.1f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--store', required=True)
    args = ap.parse_args()
    build_graph_features_for_store(Path(args.store))


if __name__ == '__main__':
    main()
