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
from submission_sweep import Recipe, Region, join_required_scores
from priv_judge import weights as comp_weights

spec = importlib.util.spec_from_file_location('s84', Path(__file__).with_name('sweep84_2026-11-20.py'))
s84 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s84)
fs, sw83 = s84.fs, s84.sw83
NAMES = ('short', 'medium', 'long')
B1 = {
    'short': ('f3_jx0.5', 'rrf10', 0.4),
    'medium': Recipe('control', 'f6_jx0.15', 'rrf10', 'head', 0.55, 1),
    'long': Recipe('control', 'f3_jx0.15', 'rrf10', 'head', 0.70, 1),
}


def add_cols(d):
    famz = sum(fs.zc(m) for m in fs.FAMILIES['f3']) / 3
    ex = [(0.5 * famz + 0.5 * fs.zc('jx')).alias('f3_jx0.5')]
    for fam in ('f3', 'f6'):
        if f'{fam}_jx0.15' not in d.columns:
            fz = sum(fs.zc(m) for m in fs.FAMILIES[fam]) / len(fs.FAMILIES[fam])
            ex.append((0.85 * fz + 0.15 * fs.zc('jx')).alias(f'{fam}_jx0.15'))
    return d.with_columns(ex)


def base_ranks(r, name, base, split):
    if base == 'B0':
        return s84.base_rank(r, name, split)
    if name == 'short':
        anchor = r.ranks(r.rows['k7' if split == 'val' else 'f83'].to_numpy())
        return r.ranks(sw83.value(r, 'short', B1['short'], anchor))
    return r.ranks(r.score(B1[name]))


def salt_half(ids, salt):
    u = ids.astype(np.uint64) ^ np.uint64(salt * 0x9E3779B9)
    return ((u * np.uint64(2654435761)) >> np.uint64(17)) & np.uint64(1) == 0


def procedure(G, sel):
    nA = sum(sel[n][0].sum() for n in NAMES)
    nB = sum(sel[n][1].sum() for n in NAMES)
    WP = sum((sel[n][2] * (sel[n][0] | sel[n][1])).sum() for n in NAMES)
    chosen = {}
    for (n, p), cand in G.items():
        A, Bm, wp = sel[n]
        st = {k: ((g * A).sum() / nA, (g * Bm).sum() / nB, (g * wp * (A | Bm)).sum() / WP) for k, g in cand.items()}

        def nb_ok(k):
            ex, m, w = k
            i = s84.W.index(w)
            return all(min(st[(ex, m, s84.W[j])][:2]) > 0 for j in (i - 1, i + 1) if 0 <= j < len(s84.W))

        ok = [k for k, (a, b, p_) in st.items() if a > 0 and b > 0 and p_ > 0 and nb_ok(k)]
        if ok:
            chosen[(n, p)] = max(ok, key=lambda k: min(st[k][:2]))
    return chosen


def read(G, chosen, mask, keep):
    tot = sum((keep[n] & mask[n]).sum() for n in NAMES)
    return sum((G[(n, p)][k] * (keep[n] & mask[n])).sum() for (n, p), k in chosen.items()) / tot


def judge():
    d = add_cols(s84.load('val'))
    W = comp_weights().select('feed_id', 'w_pub', 'w_priv')
    regions = {n: Region(d, n) for n in NAMES}
    keep = {n: r.keep for n, r in regions.items()}
    late = {n: r.late for n, r in regions.items()}
    ids = {n: r.id[r.start] for n, r in regions.items()}
    wv = {n: pl.DataFrame({'feed_id': ids[n]}).join(W, on='feed_id', how='left').fill_null(1.0) for n in NAMES}
    ntot = sum(keep[n].sum() for n in NAMES)
    res, chosen_full = {}, {}

    nd = {
        n: (
            fs.ndcg(regions[n], -base_ranks(regions[n], n, 'B1', 'val').astype(float))
            - fs.ndcg(regions[n], -base_ranks(regions[n], n, 'B0', 'val').astype(float))
        )
        for n in NAMES
    }

    def summ(g):
        a = sum((g[n] * (keep[n] & ~late[n])).sum() for n in NAMES) / sum((keep[n] & ~late[n]).sum() for n in NAMES)
        b = sum((g[n] * (keep[n] & late[n])).sum() for n in NAMES) / sum((keep[n] & late[n]).sum() for n in NAMES)
        out = [sum((g[n] * keep[n]).sum() for n in NAMES) / ntot, a, b]
        for col in ('w_pub', 'w_priv'):
            out.append(
                sum((g[n] * wv[n][col].to_numpy() * keep[n]).sum() for n in NAMES)
                / sum((wv[n][col].to_numpy() * keep[n]).sum() for n in NAMES)
            )
        return out

    s = summ(nd)
    print(f'(1) B1 - B0 (JX shares): all {s[0]:+.5f} A {s[1]:+.5f} B {s[2]:+.5f} pubw {s[3]:+.5f} privw {s[4]:+.5f}')
    for base in ('B0', 'B1'):
        G = {}
        for n, r in regions.items():
            rank = base_ranks(r, n, base, 'val')
            b0 = fs.ndcg(r, -rank.astype(float))
            for p in s84.places(n):
                G[(n, p)] = {
                    (ex, m, w): (fs.ndcg(r, s84.layer(r, rank, ex, m, w, p)) - b0).astype(np.float32)
                    for ex, m, w in itertools.product(s84.experts(n, p), s84.METHODS, s84.W)
                }
        full = {n: (keep[n] & ~late[n], keep[n] & late[n], wv[n]['w_pub'].to_numpy()) for n in NAMES}
        ch = procedure(G, full)
        gl = {n: sum((G[(n, p)][k] for (nn, p), k in ch.items() if nn == n), np.zeros(len(ids[n]))) for n in NAMES}
        s = summ(gl)
        print(
            f'\n[{base}] layers chosen on full val: {len(ch)} places; in-sample all {s[0]:+.5f} A {s[1]:+.5f} B {s[2]:+.5f} pubw {s[3]:+.5f} privw {s[4]:+.5f}'
        )
        for (n, p), k in sorted(ch.items()):
            print(f'   {n}/{p}: {k}')
        reads = []
        for salt in (1, 2, 3):
            h = {n: salt_half(ids[n], salt) for n in NAMES}
            for side in (True, False):
                pick = {
                    n: (
                        keep[n] & ~late[n] & (h[n] == side),
                        keep[n] & late[n] & (h[n] == side),
                        wv[n]['w_pub'].to_numpy(),
                    )
                    for n in NAMES
                }
                c = procedure(G, pick)
                reads.append(read(G, c, {n: h[n] != side for n in NAMES}, keep))
        reads = np.array(reads)
        print(
            f'   honest split-half reads {np.round(reads, 6).tolist()} -> mean {reads.mean():+.6f} ± {reads.std(ddof=1) / np.sqrt(6):.6f}, positive {(reads > 0).sum()}/6'
        )
        res[base] = (s, reads)
        chosen_full[base] = ch
    return chosen_full


def build(chosen):
    d = add_cols(s84.load('test'))
    d = join_required_scores(d, scores(s84.FILE84.resolve(), 'score', 'f84'), 'f84')
    d = join_required_scores(d, scores(s84.FILE83.resolve(), 'score', 'f83'), 'f83').sort(KEY)
    target = pl.read_parquet(DATA / 'sample_submission.parquet').select(KEY).with_columns(pl.col(KEY).cast(pl.Int64))
    regions = {n: Region(d, n) for n in NAMES}
    for n, r in regions.items():
        r84 = r.ranks(r.rows['f84'].to_numpy())
        rec = (
            r.ranks(sw83.value(r, 'short', s84.C1, r.ranks(r.rows['f83'].to_numpy())))
            if n == 'short'
            else r.ranks(r.score(sw83.REC83[n]))
        )
        if not np.array_equal(rec, r84):
            raise SystemExit(f'self-check failed in {n}')
    print('self-check: recipes reproduce #84 in every region')
    files = {'k1': ('B1', False), 'k2': ('B0', True), 'k3': ('B1', True)}
    for label, (base, layers) in files.items():
        out = ROOT / f'submissions/cand_84_combo_{label}_2026_11_20.parquet'
        if out.exists():
            raise FileExistsError(out)
        parts, top1, changed = [], 0, 0
        for n, r in regions.items():
            r84 = r.ranks(r.rows['f84'].to_numpy())
            rank = r84 if base == 'B0' else base_ranks(r, n, 'B1', 'test')
            rank = r.ranks(fs.freeze_top(r, -rank.astype(float), -r84.astype(float)))
            if layers:
                for (nn, p), k in sorted(chosen[base].items()):
                    if nn == n:
                        rank = r.ranks(s84.layer(r, rank, *k, p))
            top1 += int((r.order(-rank.astype(float))[r.start] != r.order(-r84.astype(float))[r.start]).sum())
            changed += int((np.add.reduceat((rank != r84).astype(int), r.start) > 0).sum())
            parts.append(r.rows.select(KEY).with_columns(pl.Series('score', -rank.astype(np.float32))))
        if top1:
            raise SystemExit(f'{label}: first place changed in {top1} feeds')
        sub = target.join(pl.concat(parts), on=KEY, how='left', validate='1:1')
        assert sub['score'].null_count() == 0
        tmp = out.with_suffix('.tmp')
        sub.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), 'score').write_parquet(tmp)
        tmp.rename(out)
        print(
            f'{label}: base {base}, layers {layers}: feeds changed vs #84 {changed}; first place changed 0 -> {out.name} '
            f'sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}'
        )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', action='store_true')
    ch = judge()
    if ap.parse_args().build:
        build(ch)
