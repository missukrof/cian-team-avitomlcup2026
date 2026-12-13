from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, __file__.rsplit('/', 1)[0])
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from base import DATA, KEY, ROOT, scores
from submission_sweep import Region, join_required_scores
from priv_judge import weights as comp_weights

spec = importlib.util.spec_from_file_location('sw83', Path(__file__).with_name('sweep83_2026-11-20.py'))
sw83 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sw83)
fs = sw83.fs

FILE84 = ROOT / 'submissions/cand_83_c_short_2026_11_20.parquet'
FILE83 = sw83.FILE83
C1 = ('f3_jx0.3', 'rrf10', 0.4)
EXTRA = {'x8': 'l4_results_2026-11-13/v7-x8/artifacts/v7_x8m_soup2', 'u5': 'tmp/v5_uni_run2/v2_u5_s7'}
W = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.55)
METHODS = ('rrf10', 'rrf20', 'z')
MIN = 5e-5


def load(split):
    d = fs.load(split)
    for name, stem in EXTRA.items():
        d = join_required_scores(d, scores(f'{stem}_{split}.parquet', 'score', name), name)
    return d.sort(KEY)


def experts(name, place):
    fam = [f'{f}_jx{w}' for f in fs.FAMILIES for w in fs.JXW] + ['jx', 'x8', 'u5']
    if name == 'short':
        return fam + ['sfr']
    return fam + (['k3_lf', 'k5_lf', 'k9_lf11'] if place == 'pool' else [])


def places(name):
    return ['feed'] if name == 'short' else ['pool', 'tail']


def base_rank(r, name, split):
    """#84 ranks: val from the recipes (short anchor K7), test from the #84 file"""
    if split == 'test':
        return r.ranks(r.rows['f84'].to_numpy())
    if name == 'short':
        k7 = r.ranks(r.rows['k7'].to_numpy())
        return r.ranks(sw83.value(r, 'short', C1, k7))
    return r.ranks(r.score(sw83.REC83[name]))


def layer(r, rank, ex, method, w, place):
    br = -rank.astype(float)
    if place == 'feed':
        mix = (1 - w) * r.norm(br, 'rrf10', None, None) + w * r.norm(
            r.rows[ex].to_numpy(), method, None, (ex, method, 'feed')
        )
        value = mix
    else:
        pool = np.isfinite(r.rows['lf'].to_numpy())
        inc = pool if place == 'pool' else ~pool
        mix = (1 - w) * r.norm(br, 'rrf10', inc, None) + w * r.norm(
            np.nan_to_num(r.rows[ex].to_numpy(), nan=0.0), method, inc, (ex, method, place)
        )
        value = np.where(pool, 1e6 + mix, br) if place == 'pool' else np.where(pool, 1e6 + br, mix)
    return fs.freeze_top(r, value, br)


def judge():
    val = load('val')
    cw = comp_weights().select('feed_id', 'w_pub')
    regions = {n: Region(val, n) for n in ('short', 'medium', 'long')}
    n_all = sum(r.keep.sum() for r in regions.values())
    na = sum((r.keep & ~r.late).sum() for r in regions.values())
    nb = n_all - na
    FW = {
        n: pl.DataFrame({'feed_id': r.id[r.start]})
        .join(cw, on='feed_id', how='left')['w_pub']
        .fill_null(1.0)
        .to_numpy()
        for n, r in regions.items()
    }
    WT = sum((FW[n] * r.keep).sum() for n, r in regions.items())
    chosen = {}
    for name, r in regions.items():
        rank = base_rank(r, name, 'val')
        base = fs.ndcg(r, -rank.astype(float))
        da, db = r.keep & ~r.late, r.keep & r.late
        for place in places(name):
            stats = {}
            for ex, m, w in itertools.product(experts(name, place), METHODS, W):
                g = fs.ndcg(r, layer(r, rank, ex, m, w, place)) - base
                stats[(ex, m, w)] = (g[da].sum() / na, g[db].sum() / nb, (g * FW[name])[r.keep].sum() / WT)

            def neighbours_ok(k):
                ex, m, w = k
                i = W.index(w)
                return all(
                    stats[(ex, m, W[j])][0] > 0 and stats[(ex, m, W[j])][1] > 0
                    for j in (i - 1, i + 1)
                    if 0 <= j < len(W)
                )

            ok = [k for k, (a, b, p) in stats.items() if min(a, b) >= MIN and p >= MIN and neighbours_ok(k)]
            ka = max(stats, key=lambda k: stats[k][0])
            kb = max(stats, key=lambda k: stats[k][1])
            print(
                f'\n[{name} / {place}] {len(stats)} variants vs #84; stable {len(ok)}; nested argmax {(stats[ka][1] + stats[kb][0]) / 2:+.5f}'
            )
            for k in sorted(stats, key=lambda k: -min(stats[k][0], stats[k][1]))[:4]:
                a, b, p = stats[k]
                print(f'   top-min {str(k):30s} A {a:+.5f} B {b:+.5f} pubw {p:+.5f} neighbours_ok {neighbours_ok(k)}')
            for k in sorted(ok, key=lambda k: -min(stats[k][0], stats[k][1]))[:6]:
                a, b, p = stats[k]
                print(f'   {str(k):34s} A {a:+.5f} B {b:+.5f} pubw {p:+.5f}')
            if ok:
                best = max(ok, key=lambda k: min(stats[k][0], stats[k][1]))
                chosen[(name, place)] = best
                print(f'   CHOSEN {best}')
    return chosen


def build(chosen):
    d = load('test')
    d = join_required_scores(d, scores(FILE84.resolve(), 'score', 'f84'), 'f84')
    d = join_required_scores(d, scores(FILE83.resolve(), 'score', 'f83'), 'f83').sort(KEY)
    target = pl.read_parquet(DATA / 'sample_submission.parquet').select(KEY).with_columns(pl.col(KEY).cast(pl.Int64))
    regions = {n: Region(d, n) for n in ('short', 'medium', 'long')}
    r = regions['short']
    if not np.array_equal(
        r.ranks(sw83.value(r, 'short', C1, r.ranks(r.rows['f83'].to_numpy()))), r.ranks(r.rows['f84'].to_numpy())
    ):
        raise SystemExit('self-check failed: C1 on #83 does not give the #84 short feeds')
    for n in ('medium', 'long'):
        q = regions[n]
        if not np.array_equal(q.ranks(q.score(sw83.REC83[n])), q.ranks(q.rows['f84'].to_numpy())):
            raise SystemExit(f'self-check failed in {n}')
    print('self-check: recipes reproduce #84 in every region')
    groups = {f'D_{n}_{p}': {(n, p)} for (n, p) in chosen}
    if len(chosen) > 1:
        groups['D_all'] = set(chosen)
    for label, use in groups.items():
        out = ROOT / f'submissions/cand_84_{label.lower()}_2026_11_20.parquet'
        if out.exists():
            raise FileExistsError(out)
        parts, top1 = [], 0
        for n, q in regions.items():
            rank = q.ranks(q.rows['f84'].to_numpy())
            for rn, p in sorted(use):
                if rn == n:
                    rank = q.ranks(layer(q, rank, *chosen[(rn, p)], p))
            top1 += int((q.order(-rank.astype(float))[q.start] != q.order(q.rows['f84'].to_numpy())[q.start]).sum())
            parts.append(q.rows.select(KEY).with_columns(pl.Series('score', -rank.astype(np.float32))))
        if top1:
            raise SystemExit(f'{label}: first place changed in {top1} feeds')
        sub = target.join(pl.concat(parts), on=KEY, how='left', validate='1:1')
        assert sub['score'].null_count() == 0
        changed = (
            sub.join(scores(FILE84.resolve(), 'score', 'o'), on=KEY)
            .with_columns(
                pl.col('score').rank('ordinal', descending=True).over('feed_id').alias('a'),
                pl.col('o').rank('ordinal', descending=True).over('feed_id').alias('b'),
            )
            .group_by('feed_id')
            .agg((pl.col('a') != pl.col('b')).any().alias('x'))['x']
            .sum()
        )
        tmp = out.with_suffix('.tmp')
        sub.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), 'score').write_parquet(tmp)
        tmp.rename(out)
        print(
            f'{label} {sorted(use)}: feeds changed vs #84 {changed}; first place changed 0 -> {out.name} '
            f'sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}'
        )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', action='store_true')
    chosen = judge()
    if ap.parse_args().build and chosen:
        build(chosen)
