from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, __file__.rsplit('/', 1)[0])
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from base import DATA, KEY, ROOT, scores
from submission_sweep import Region, join_required_scores
from priv_judge import weights as comp_weights

spec = importlib.util.spec_from_file_location('cm', Path(__file__).with_name('combo84_2026-11-20.py'))
cm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cm)
s84, fs = cm.s84, cm.fs
NAMES = cm.NAMES
FILE86 = ROOT / 'submissions/cand_84_combo_k3_2026_11_20.parquet'
SHA86 = '4b5f3961666ad705e3ee9c8cd3eda47736f0595c86e7c53634e3593a445112a9'
P5 = 'l4_s397_2026-11-20/e4_stats_calibrated_p5_s40'
K3 = {
    ('long', 'pool'): ('k9_lf11', 'rrf20', 0.2),
    ('long', 'tail'): ('fb_jx0.3', 'z', 0.15),
    ('medium', 'pool'): ('f3_jx0.0', 'rrf20', 0.4),
    ('medium', 'tail'): ('fb_jx0.0', 'rrf20', 0.55),
    ('short', 'feed'): ('f6_jx0.3', 'rrf20', 0.3),
}
BASE_FAM = copy.deepcopy(fs.FAMILIES)
VARIANTS = {
    'base': BASE_FAM,
    'V1': {**BASE_FAM, 'f3': BASE_FAM['f3'] + ['p5'], 'f6': BASE_FAM['f6'] + ['p5'], 'fb': BASE_FAM['fb'] + ['p5']},
    'V2': {**BASE_FAM, 'f3': BASE_FAM['f3'] + ['p5']},
}
assert all(w in s84.W for *_, w in K3.values()), 'K3 weights must be on the layer grid'


def add_cols(d):
    """combo84.add_cols with the family size taken from the family (the original divides f3 by a literal 3)"""
    f3 = fs.FAMILIES['f3']
    ex = [(0.5 * (sum(fs.zc(m) for m in f3) / len(f3)) + 0.5 * fs.zc('jx')).alias('f3_jx0.5')]
    for fam in ('f3', 'f6'):
        fz = sum(fs.zc(m) for m in fs.FAMILIES[fam]) / len(fs.FAMILIES[fam])
        ex.append((0.85 * fz + 0.15 * fs.zc('jx')).alias(f'{fam}_jx0.15'))
    return d.with_columns(ex)


def load(split, variant):
    fs.MEMBERS['p5'] = P5
    fs.FAMILIES.clear()
    fs.FAMILIES.update(VARIANTS[variant])
    try:
        d = add_cols(s84.load(split))
    finally:
        fs.FAMILIES.clear()
        fs.FAMILIES.update(BASE_FAM)
    if split == 'test':
        d = join_required_scores(d, scores(s84.FILE84.resolve(), 'score', 'f84'), 'f84')
        d = join_required_scores(d, scores(s84.FILE83.resolve(), 'score', 'f83'), 'f83')
    return d.sort(KEY)


def form86(r, n, split, r84):
    rank = cm.base_ranks(r, n, 'B1', split)
    rank = r.ranks(fs.freeze_top(r, -rank.astype(float), -r84.astype(float)))
    for (nn, p), k in sorted(K3.items()):
        if nn == n:
            rank = r.ranks(s84.layer(r, rank, *k, p))
    return rank


def judge():
    W = comp_weights().select('feed_id', 'w_pub', 'w_priv')
    per = {}
    r84 = {}
    for v in VARIANTS:
        d = load('val', v)
        regions = {n: Region(d, n) for n in NAMES}
        if v == 'base':
            r84 = {n: s84.base_rank(r, n, 'val') for n, r in regions.items()}
            ids0 = {n: r.id.copy() for n, r in regions.items()}
        else:
            assert all(np.array_equal(ids0[n], regions[n].id) for n in NAMES), 'row order differs between variants'
        per[v] = {n: fs.ndcg(r, -form86(r, n, 'val', r84[n]).astype(float)) for n, r in regions.items()}
        if v == 'base':
            keep = {n: r.keep for n, r in regions.items()}
            late = {n: r.late for n, r in regions.items()}
            fid = {n: r.id[r.start] for n, r in regions.items()}
            wv = {n: pl.DataFrame({'feed_id': fid[n]}).join(W, on='feed_id', how='left').fill_null(1.0) for n in NAMES}
        del d, regions
    ntot = sum(keep[n].sum() for n in NAMES)
    base_all = sum((per['base'][n] * keep[n]).sum() for n in NAMES) / ntot
    print(f'#86 form on val (recomputed): {base_all:.6f} over {ntot} scored feeds')
    out = {}
    for v in ('V1', 'V2'):
        g = {n: per[v][n] - per['base'][n] for n in NAMES}
        allv = np.concatenate([g[n][keep[n]] for n in NAMES])
        a = sum((g[n] * (keep[n] & ~late[n])).sum() for n in NAMES) / sum((keep[n] & ~late[n]).sum() for n in NAMES)
        b = sum((g[n] * (keep[n] & late[n])).sum() for n in NAMES) / sum((keep[n] & late[n]).sum() for n in NAMES)
        pw = {
            c: sum((g[n] * wv[n][c].to_numpy() * keep[n]).sum() for n in NAMES)
            / sum((wv[n][c].to_numpy() * keep[n]).sum() for n in NAMES)
            for c in ('w_pub', 'w_priv')
        }
        reg = '; '.join(f'{n} {(g[n] * keep[n]).sum() / ntot:+.6f}' for n in NAMES)
        print(
            f'{v} - #86: all {allv.mean():+.6f} ± {allv.std(ddof=1) / np.sqrt(len(allv)):.6f}  A {a:+.6f}  B {b:+.6f}  '
            f'pubw {pw["w_pub"]:+.6f}  privw {pw["w_priv"]:+.6f} | by region (share of total): {reg}'
        )
        out[v] = (allv.mean(), a, b, pw['w_pub'])
    m, a, b, p = out['V1']
    ok = m >= 2e-4 and min(a, b) >= 1e-4 and p >= 1e-4
    print('P5F-0:', 'BUILD' if ok else 'NO FILE')
    return ok


def build():
    sha = hashlib.sha256(FILE86.read_bytes()).hexdigest()
    if sha != SHA86:
        raise SystemExit(f'#86 file sha mismatch {sha}')
    target = pl.read_parquet(DATA / 'sample_submission.parquet').select(KEY).with_columns(pl.col(KEY).cast(pl.Int64))
    ranks = {}
    for v in ('base', 'V1'):
        d = join_required_scores(load('test', v), scores(FILE86.resolve(), 'score', 'f86'), 'f86')
        regions = {n: Region(d, n) for n in NAMES}
        ranks[v] = {}
        for n, r in regions.items():
            r84 = r.ranks(r.rows['f84'].to_numpy())
            ranks[v][n] = (form86(r, n, 'test', r84), r84, r.ranks(r.rows['f86'].to_numpy()), r)
        if v == 'base':
            for n, (rk, _, r86, _) in ranks[v].items():
                if not np.array_equal(rk, r86):
                    raise SystemExit(f'self-check failed in {n}: the frozen recipe does not reproduce #86')
            print('self-check: the frozen #86 recipe reproduces the #86 file in every region')
    out = ROOT / 'submissions/cand_86_p5fam_2026_11_21.parquet'
    if out.exists():
        raise FileExistsError(out)
    parts, top1, changed = [], 0, 0
    for n, (rank, r84, r86, r) in ranks['V1'].items():
        top1 += int((r.order(-rank.astype(float))[r.start] != r.order(-r84.astype(float))[r.start]).sum())
        changed += int((np.add.reduceat((rank != r86).astype(int), r.start) > 0).sum())
        parts.append(r.rows.select(KEY).with_columns(pl.Series('score', -rank.astype(np.float32))))
    if top1:
        raise SystemExit(f'first place of #84 changed in {top1} feeds')
    sub = target.join(pl.concat(parts), on=KEY, how='left', validate='1:1')
    assert sub['score'].null_count() == 0 and sub.height == target.height
    tmp = out.with_suffix('.tmp')
    sub.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), 'score').write_parquet(tmp)
    tmp.rename(out)
    nfeeds = sub['feed_id'].n_unique()
    print(
        f'V1: feeds changed vs #86 {changed} of {nfeeds}; first place changed 0 -> {out.name} sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}'
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', action='store_true')
    ok = judge()
    if ap.parse_args().build and ok:
        build()
