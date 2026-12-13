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
from base import DATA, KEY, PUB_END, ROOT, scores
from submission_sweep import Recipe, Region, join_required_scores
from priv_judge import weights as comp_weights

spec = importlib.util.spec_from_file_location('fs', Path(__file__).with_name('full_sweep_2026-11-20.py'))
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)
fs.JXW = (0.0, 0.15, 0.3)

FILE83 = ROOT / 'submissions/cand_probe_family_pool_2026_11_20.parquet'
REC83 = {
    'medium': Recipe('control', 'f6_jx0.0', 'rrf10', 'head', 0.55, 1),
    'long': Recipe('control', 'f3_jx0.0', 'rrf10', 'head', 0.70, 1),
}
WML = (0.40, 0.55, 0.70, 0.85, 1.0)
WS = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.55)
METHODS_ML = ('z', 'rrf10', 'rrf20', 'rrf40')
METHODS_S = ('rrf10', 'rrf20', 'rrf40')
MIN = 5e-5


def experts(region):
    base = [f'{f}_jx{w}' for f in fs.FAMILIES for w in fs.JXW]
    return base + (['jx', 'sfr', 'sfr_jx'] if region == 'short' else [])


def short_value(r, anchor_rank, ex, method, w):
    a = r.norm(-anchor_rank.astype(float), method, None, ('anchor', method))
    e = r.norm(r.rows[ex].to_numpy(), method, None, (ex, method))
    return fs.freeze_top(r, (1 - w) * a + w * e, -anchor_rank.astype(float))


def grid(name):
    if name == 'short':
        return [(ex, m, w) for ex, m in itertools.product(experts('short'), METHODS_S) for w in WS]
    return [(ex, m, w) for ex, m in itertools.product(experts(name), METHODS_ML) for w in WML]


def value(r, name, key, anchor_rank=None):
    ex, m, w = key
    if name == 'short':
        return short_value(r, anchor_rank, ex, m, w)
    return r.score(Recipe('control', ex, m, 'head', w, 1))


def judge():
    val = fs.load('val')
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
    chosen, nested = {}, 0.0
    for name, r in regions.items():
        anchor = r.ranks(r.rows['k7'].to_numpy()) if name == 'short' else None
        base = fs.ndcg(r, -anchor.astype(float)) if name == 'short' else r.metric(REC83[name])
        da, db = r.keep & ~r.late, r.keep & r.late
        stats = {}
        for key in grid(name):
            g = fs.ndcg(r, value(r, name, key, anchor)) - base
            stats[key] = (g[da].sum() / na, g[db].sum() / nb, (g * FW[name])[r.keep].sum() / WT, g)

        def neighbours_ok(key):
            ex, m, w = key
            ws = WS if name == 'short' else WML
            i = ws.index(w)
            return all(
                stats[(ex, m, ws[j])][0] > 0 and stats[(ex, m, ws[j])][1] > 0
                for j in (i - 1, i + 1)
                if 0 <= j < len(ws)
            )

        ok = [k for k, (a, b, p, _) in stats.items() if min(a, b) >= MIN and p >= MIN and neighbours_ok(k)]
        ka = max(stats, key=lambda k: stats[k][0])
        kb = max(stats, key=lambda k: stats[k][1])
        nested += (stats[ka][1] + stats[kb][0]) / 2
        print(
            f'\n[{name}] {len(stats)} variants vs #83; stable {len(ok)}; nested (plain argmax) {(stats[ka][1] + stats[kb][0]) / 2:+.5f}'
        )
        for k in sorted(ok, key=lambda k: -min(stats[k][0], stats[k][1]))[:8]:
            a, b, p, g = stats[k]
            print(f'   {str(k):34s} A {a:+.5f} B {b:+.5f} pubw {p:+.5f}  all {(a * na + b * nb) / n_all:+.5f}')
        if ok:
            best = max(ok, key=lambda k: min(stats[k][0], stats[k][1]))
            chosen[name] = best
            a, b, p, _ = stats[best]
            print(f'   CHOSEN {best}: A {a:+.5f} B {b:+.5f} pubw {p:+.5f}')
        else:
            print('   nothing stable')
    print(f'\nnested (plain argmax, all regions) {nested:+.5f}')
    return chosen


def build(chosen):
    d = fs.load('test')
    d = join_required_scores(d, scores(FILE83.resolve(), 'score', 'f83'), 'f83').sort(KEY)
    meta = pl.concat(
        [
            pl.read_parquet(f, columns=['feed_id', 'timestamp'])
            for f in sorted((DATA / 'test' / 'impressions').glob('*.parquet'))
        ]
    ).select(pl.col('feed_id').cast(pl.Int64), 'timestamp')
    target = pl.read_parquet(DATA / 'sample_submission.parquet').select(KEY).with_columns(pl.col(KEY).cast(pl.Int64))
    regions = {n: Region(d, n) for n in ('short', 'medium', 'long')}

    for name, r in regions.items():
        r83 = r.ranks(r.rows['f83'].to_numpy())
        if name != 'short' and not np.array_equal(r.ranks(r.score(REC83[name])), r83):
            raise SystemExit(f'self-check failed in {name}')
    print('self-check: #83 recipes reproduce the #83 file in medium and long feeds')
    files = {f'C_{n}': {n} for n in chosen}
    if len(chosen) > 1:
        files['C_all'] = set(chosen)
    for label, use in files.items():
        out = ROOT / f'submissions/cand_83_{label.lower()}_2026_11_20.parquet'
        if out.exists():
            raise FileExistsError(out)
        parts = []
        for name, r in regions.items():
            r83 = r.ranks(r.rows['f83'].to_numpy())
            rank = r.ranks(value(r, name, chosen[name], r83)) if name in use else r83
            parts.append(r.rows.select(KEY).with_columns(pl.Series('score', -rank.astype(np.float32))))
        sub = target.join(pl.concat(parts), on=KEY, how='left', validate='1:1')
        assert sub['score'].null_count() == 0
        c = (
            sub.join(scores(FILE83.resolve(), 'score', 'old'), on=KEY)
            .with_columns(
                pl.col('score').rank('ordinal', descending=True).over('feed_id').alias('a'),
                pl.col('old').rank('ordinal', descending=True).over('feed_id').alias('b'),
            )
            .join(meta, on='feed_id')
        )
        t1 = c.filter(pl.col('a') == 1).join(
            c.filter(pl.col('b') == 1).select('feed_id', pl.col('item_id').alias('o')), on='feed_id'
        )
        changed = c.group_by('feed_id').agg((pl.col('a') != pl.col('b')).any().alias('x'))['x'].sum()
        top1 = int((t1['item_id'] != t1['o']).sum())
        if top1:
            raise SystemExit(f'{label}: first place changed in {top1} feeds - not allowed by ST4-0')
        tmp = out.with_suffix('.tmp')
        sub.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), 'score').write_parquet(tmp)
        tmp.rename(out)
        print(
            f'{label} {sorted(use)}: feeds changed vs #83 {changed}; first place changed 0 -> {out.name} '
            f'sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}'
        )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', action='store_true')
    chosen = judge()
    if ap.parse_args().build and chosen:
        build(chosen)
