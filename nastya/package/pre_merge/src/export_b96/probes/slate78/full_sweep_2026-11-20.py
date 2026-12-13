from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, __file__.rsplit('/', 1)[0])
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from submission_sweep import CONTROL, Recipe, Region, get_rows, join_required_scores
from base import ROOT, scores
from priv_judge import weights as comp_weights

G = 'a100_goal_2026-11-19'
MEMBERS = {
    's18': f'{G}/artifacts/e4_stats_calibrated_s18',
    'long6': f'{G}/long6/e4_stats_calibrated_long6_s21',
    'ba': f'{G}/l4/e4_stats_calibrated_ba_s22',
    'kdf_l6': f'{G}/kdf/e4_stats_calibrated_kdf_l6_s31',
    'kdf_s18': f'{G}/kdf/e4_stats_calibrated_kdf_s18_s32',
    'jx': f'{G}/artifacts/jx_joint_free_s17',
}
FAMILIES = {
    'f1': ['e4'],
    'f2': ['e4', 's18'],
    'f3': ['e4', 's18', 'long6'],
    'f4': ['e4', 's18', 'long6', 'kdf_l6'],
    'f6': ['e4', 's18', 'long6', 'ba', 'kdf_l6', 'kdf_s18'],
    'fb': ['long6', 'kdf_l6'],
}
JXW = (0.0, 0.3, 0.5)
W = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.55, 0.70)
LEADER = {
    'medium': Recipe('control', 'e4', 'z', 'head', 0.40, 1),
    'long': Recipe('control', 'e4', 'rrf10', 'head', 0.55, 1),
}


def zc(c):
    return (pl.col(c) - pl.col(c).mean().over('feed_id')) / pl.col(c).std(ddof=0).over('feed_id').clip(lower_bound=1e-9)


def load(split):
    d = get_rows(split)
    for name, stem in MEMBERS.items():
        d = join_required_scores(d, scores(f'{stem}_{split}.parquet', 'score', name), name)
    exprs = []
    for fam, members in FAMILIES.items():
        famz = sum(zc(m) for m in members) / len(members)
        for w in JXW:
            exprs.append((((1 - w) * famz + w * zc('jx')) if w else famz).alias(f'{fam}_jx{w}'))
    sfr = [c for c in ('sfr_nearest', 'sfr_plain', 'sfr_random') if c in d.columns]
    d = d.with_columns(exprs)
    if sfr:
        d = d.with_columns(
            pl.when(pl.col('m') <= 40).then(sum(zc(c) for c in sfr) / len(sfr)).otherwise(0.0).alias('sfr')
        )
        d = d.with_columns((0.5 * zc('sfr') + 0.5 * zc('jx')).alias('sfr_jx'))
    return d.sort(['feed_id', 'item_id'])


def experts(region):
    base = [f'{f}_jx{w}' for f in FAMILIES for w in JXW]
    return base + (['jx', 'sfr', 'sfr_jx'] if region == 'short' else [])


def freeze_top(r, value, anchor_value):
    rank = r.ranks(anchor_value)
    top = max(3e6, float(np.max(value)) + 2.0)
    return np.where(rank < 1, top - rank, value)


def ndcg(r, value):
    order = r.order(value)
    dcg = np.add.reduceat(r.y[order] * r.discount, r.start)
    return np.where(r.idcg > 0, dcg / np.maximum(r.idcg, 1e-9), 1.0)


def variants(r, name):
    """{(expert, method, form, w): per-feed ndcg}"""
    out = {}
    if name == 'short':
        k7 = r.rows['k7'].to_numpy()
        for ex, method in itertools.product(experts('short'), ('z', 'rrf10')):
            e = r.rows[ex].to_numpy()
            for w in W:
                mix = (1 - w) * r.norm(k7, method, None, ('k7', method)) + w * r.norm(e, method, None, (ex, method))
                out[(ex, method, 'keep1', w)] = ndcg(r, freeze_top(r, mix, k7))
                out[(ex, method, 'free', w)] = ndcg(r, mix)
    else:
        for ex, method in itertools.product(experts(name), ('z', 'rrf10')):
            for w in W:
                out[(ex, method, 'head_keep1', w)] = r.metric(Recipe('control', ex, method, 'head', w, 1))
    return out


def main():
    val = load('val')
    cw = comp_weights().select('feed_id', 'w_pub')
    regions = {n: Region(val, n) for n in ('short', 'medium', 'long')}
    tot_n = sum(r.keep.sum() for r in regions.values())
    na = sum((r.keep & ~r.late).sum() for r in regions.values())
    nb = tot_n - na
    leader_total = np.concatenate(
        [(r.metric(LEADER[n]) if n in LEADER else r.metric(CONTROL))[r.keep] for n, r in regions.items()]
    )
    print(f'#82 form on val: {leader_total.mean():.6f} over {tot_n} scored feeds')
    report, picks = {}, {}
    FW = {
        n: pl.DataFrame({'feed_id': r.id[r.start]})
        .join(cw, on='feed_id', how='left')['w_pub']
        .fill_null(1.0)
        .to_numpy()
        for n, r in regions.items()
    }
    WA = sum((FW[n] * (r.keep & ~r.late)).sum() for n, r in regions.items())
    WB = sum((FW[n] * (r.keep & r.late)).sum() for n, r in regions.items())
    for name, r in regions.items():
        base = r.metric(LEADER[name]) if name in LEADER else r.metric(CONTROL)
        fw = FW[name]
        da, db = r.keep & ~r.late, r.keep & r.late
        V = variants(r, name)
        gains = {k: v - base for k, v in V.items()}

        ka = max(gains, key=lambda k: gains[k][da].sum())
        kb = max(gains, key=lambda k: gains[k][db].sum())
        read_b, read_a = gains[ka][db].sum() / nb, gains[kb][da].sum() / na

        wa, wb = fw * da, fw * db
        kwa = max(gains, key=lambda k: (gains[k] * wa).sum())
        kwb = max(gains, key=lambda k: (gains[k] * wb).sum())
        wread_b = (gains[kwa] * wb).sum() / WB
        wread_a = (gains[kwb] * wa).sum() / WA
        best_in = max(gains, key=lambda k: gains[k][r.keep].sum())
        report[name] = dict(
            read_a=read_a,
            read_b=read_b,
            wread_a=wread_a,
            wread_b=wread_b,
            ka=ka,
            kb=kb,
            kwa=kwa,
            kwb=kwb,
            best_in=best_in,
            best_in_gain=gains[best_in][r.keep].sum() / tot_n,
            n_var=len(gains),
        )
        picks[name] = gains
        print(
            f'\n[{name}] {len(gains)} variants; nested honest {(read_a + read_b) / 2:+.5f} (pick A {ka} -> B {read_b:+.5f}; '
            f'pick B {kb} -> A {read_a:+.5f})'
        )
        print(
            f'   Public-composition nested {(wread_a + wread_b) / 2:+.5f} (pick A {kwa} -> B {wread_b:+.5f}; pick B {kwb} -> A {wread_a:+.5f})'
        )
        print(f'   in-sample best {best_in} {report[name]["best_in_gain"]:+.5f}')
        top = sorted(gains, key=lambda k: -(min(gains[k][da].sum() / na, gains[k][db].sum() / nb)))[:8]
        for k in top:
            g = gains[k]
            se = g[r.keep].std(ddof=1) * np.sqrt(r.keep.sum()) / tot_n
            wpub = (g * fw)[r.keep].sum() / (WA + WB)
            print(
                f'   {str(k):46s} all {g[r.keep].sum() / tot_n:+.5f} ± {se:.5f}  A {g[da].sum() / na:+.5f}  B {g[db].sum() / nb:+.5f}'
                f'  pubw {wpub:+.5f}'
            )
    hon = sum((v['read_a'] + v['read_b']) / 2 for v in report.values())
    ra = sum(v['read_a'] for v in report.values())
    rb = sum(v['read_b'] for v in report.values())
    whon = sum((v['wread_a'] + v['wread_b']) / 2 for v in report.values())
    print(
        f'\nWHOLE PROCEDURE nested honest {hon:+.5f} (reads A {ra:+.5f} / B {rb:+.5f}); Public-composition {whon:+.5f}'
    )
    ok = hon >= 6e-4 and ra > 0 and rb > 0 and whon > 0
    print('SW-0:', 'BUILD' if ok else 'NO FILE (record the best as an add-on candidate)')


if __name__ == '__main__':
    main()
