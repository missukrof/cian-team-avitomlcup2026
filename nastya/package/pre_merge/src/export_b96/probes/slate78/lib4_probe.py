from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, __file__.rsplit('/', 1)[0])
spec = importlib.util.spec_from_file_location('lib3', Path(__file__).with_name('lib3_probe.py'))
l3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(l3)
from base import DATA, KEY, ROOT, scores
from submission_sweep import Region, join_required_scores

bal, fs, pf, cm, s84 = l3.bal, l3.fs, l3.pf, l3.cm, l3.bal.s84
NAMES, REGIMES = l3.NAMES, l3.REGIMES
S0, T0_ = l3.V0
FILE88 = ROOT / 'submissions/cand_lib3_v0_2026_11_21.parquet'
SHA88 = '6792c2baf07b6195f6c8bf16f7698b97fa63bfe10526709344d70d07a50d1ba6'
ALL_E4, ALL_JX = tuple(sorted(l3.E4)), tuple(sorted(l3.JX))

V = {
    'base86': ((), (), None, None),
    'base88': (S0, T0_, None, None),
    'W1': (S0, T0_ + ('e5j_fixed',), None, None),
    'W2': (S0 + ('e5_fixed',), T0_, None, None),
    'W3': (ALL_E4, ALL_JX, None, None),
    'W4': (S0 + ('g1c',), T0_, None, None),
    'D1': (S0, T0_, {'medium': 0.70, 'long': 0.85}, None),
    'T0': ((), (), None, 'f3_jx0.15'),
    'T1': (S0, T0_, None, 'f3_jx0.15'),
    'J1': (S0, T0_ + ('e5j_gate',), None, None),
    'P1': (S0 + S0, T0_, None, None),
    'P1J1': (S0 + S0, T0_ + ('e5j_gate',), None, None),
}
REF = {k: ('base86' if k == 'T0' else 'base88') for k in V}
OUT_JSON = Path(__file__).with_name(f'lib4_probe_{date.today()}.json')
ONLY: set = set()


def rank_of(d, split, dose, top):
    saved = dict(cm.B1)
    if dose:
        for n, w in dose.items():
            cm.B1[n] = dataclasses.replace(cm.B1[n], weight=w)
    try:
        out = {}
        for n in NAMES:
            r = Region(d, n)
            r84 = s84.base_rank(r, n, split) if split == 'val' else r.ranks(r.rows['f84'].to_numpy())
            rank = pf.form86(r, n, split, r84)
            if top and n != 'short':
                v = -rank.astype(float)
                v[r.order(r.rows[top].to_numpy())[r.start]] = 1.0
                rank = r.ranks(v)
            out[n] = (rank, r)
        return out
    finally:
        cm.B1.clear()
        cm.B1.update(saved)


class Judge(l3.Judge):
    def per_feed(self, rg, S, T, dose=None, top=None):
        key = (rg, tuple(sorted(S)), tuple(sorted(T)), json.dumps(dose, sort_keys=True), top)
        if key not in self.cache:
            ro = rank_of(l3.apply(self.frames[rg], key[1], key[2]), 'val', dose, top)
            meta = {n: (r.id[r.start], r.keep, r.late) for n, (_, r) in ro.items()}
            if not hasattr(self, 'meta0'):
                self.meta0 = meta
            assert all(np.array_equal(self.meta0[n][0], meta[n][0]) for n in NAMES), 'feed order differs'
            self.cache[key] = np.concatenate([fs.ndcg(r, -rk.astype(float)) for rk, r in ro.values()])
            return self.cache[key], meta
        return self.cache[key], None

    def g(self, rg, name):
        return self.per_feed(rg, *V[name])[0] - self.per_feed(rg, *V[REF[name]])[0]

    def read(self, rg, name, mask):
        m = self.keep & mask
        return bal.wmean(self.g(rg, name)[m], self.w[rg][m])


def judge():
    J = Judge()
    ones = np.ones_like(J.keep)
    out = {'variants': {}}
    for name in V:
        if ONLY and name not in ONLY and not name.startswith('base'):
            continue
        if name.startswith('base'):
            b = {rg: bal.wmean(J.per_feed(rg, *V[name])[0][J.keep], J.w[rg][J.keep])[0] for rg in REGIMES}
            out[name] = b
            print(f'{name} form on val: ' + ' | '.join(f'{rg} {b[rg]:.6f}' for rg in REGIMES), flush=True)
            continue
        row = {}
        for rg in REGIMES:
            mu, se = J.read(rg, name, ones)
            row[rg] = {
                'mean': mu,
                'se': se,
                'A': J.read(rg, name, ~J.late)[0],
                'B': J.read(rg, name, J.late)[0],
                'halves': [J.read(rg, name, h == side)[0] for h, side in J.halves],
            }
            row[rg]['pos'] = int(sum(x > 0 for x in row[rg]['halves']))
        R = {
            'R1': row['pub']['mean'] > 0 and row['pub']['pos'] >= 5,
            'R2': row['priv']['mean'] > 0 and row['priv']['pos'] >= 5,
            'R3': row['fresh']['mean'] >= -0.0003,
            'R4': all(row[rg][d] > 0 for rg in ('pub', 'priv') for d in ('A', 'B')),
        }
        row.update(rules=R, passed=all(R.values()), min_pub_priv=min(row['pub']['mean'], row['priv']['mean']))
        out['variants'][name] = row
        print(
            f'{name} - {REF[name]}: '
            + ' | '.join(
                f'{rg} {row[rg]["mean"]:+.6f} ± {row[rg]["se"]:.6f} (A {row[rg]["A"]:+.6f} / B {row[rg]["B"]:+.6f}; {row[rg]["pos"]}/6)'
                for rg in REGIMES
            )
            + f' -> {"PASS" if row["passed"] else "fail " + str([k for k, v in R.items() if not v])}',
            flush=True,
        )

    fam = [n for n in ('W1', 'W2', 'W3', 'W4', 'D1') if n in out['variants']] or [
        n for n in out['variants'] if n not in ('T0', 'T1')
    ]
    hon = []
    for h, side in J.halves:
        sel = lambda n, m: min(J.read('pub', n, m)[0], J.read('priv', n, m)[0])
        pick = max(fam, key=lambda n: sel(n, h == side))
        hon.append((pick, J.read('pub', pick, h != side)[0], J.read('priv', pick, h != side)[0]))
    out['honest_best_of'] = hon
    print(
        'honest best-of W/D (pick on half, read other): '
        + '; '.join(f'{p} pub {a:+.6f} priv {b:+.6f}' for p, a, b in hon)
        + f' -> mean pub {np.mean([a for _, a, _ in hon]):+.6f} priv {np.mean([b for _, _, b in hon]):+.6f}'
    )
    if 'T0' not in out['variants']:
        OUT_JSON.write_text(json.dumps(out, indent=1))
        print(f'-> {OUT_JSON.name}')
        return
    t0 = out['variants']['T0']['pub']['mean']
    out['Q'] = {'T0_pub': t0, 'judge_explains_top1_failures': t0 < 0}
    print(
        f'Q: T0 pub-like {t0:+.6f} -> judge explains past first-place failures: {t0 < 0}; '
        f'T1 {"judged by R1-R4" if t0 < 0 else "NOT recommended whatever its numbers"}'
    )
    OUT_JSON.write_text(json.dumps(out, indent=1))
    print(f'-> {OUT_JSON.name}')


def test_frame():
    d = bal.load_variant('test', l3.BASE_FAM, l3.R_ALL).with_columns(pl.col('jx').alias('jx0'))
    return join_required_scores(d, scores(FILE88.resolve(), 'score', 'f88'), 'f88')


def selfcheck():
    if hashlib.sha256(FILE88.read_bytes()).hexdigest() != SHA88:
        raise SystemExit('#88 file sha mismatch')
    d = test_frame()
    for name, ref in (('base86', 'f86'), ('base88', 'f88')):
        S, T, dose, top = V[name]
        for rk, r in rank_of(l3.apply(d, S, T), 'test', dose, top).values():
            assert np.array_equal(rk, r.ranks(r.rows[ref].to_numpy())), (name, r.region)
    print('self-check OK: base86 / base88 recipes reproduce the #86 / #88 files on test rank for rank')


def build(names):
    res = json.loads(OUT_JSON.read_text())
    d = test_frame()
    target = pl.read_parquet(DATA / 'sample_submission.parquet').select(KEY).with_columns(pl.col(KEY).cast(pl.Int64))
    tag = date.today().isoformat().replace('-', '_')
    for name in names:
        row = res['variants'][name]
        S, T, dose, top = V[name]
        parts, top1, changed = [], 0, 0
        for rk, r in rank_of(l3.apply(d, S, T), 'test', dose, top).values():
            r84 = r.ranks(r.rows['f84'].to_numpy())
            r88 = r.ranks(r.rows['f88'].to_numpy())
            top1 += int((r.order(-rk.astype(float))[r.start] != r.order(-r84.astype(float))[r.start]).sum())
            changed += int((np.add.reduceat((rk != r88).astype(int), r.start) > 0).sum())
            parts.append(r.rows.select(KEY).with_columns(pl.Series('score', -rk.astype(np.float32))))
        if top1 and not top:
            raise SystemExit(f'{name}: first place of #84 changed in {top1} feeds')
        out = ROOT / f'submissions/cand_lib4_{name.lower()}_{tag}.parquet'
        if out.exists():
            raise FileExistsError(out)
        sub = target.join(pl.concat(parts), on=KEY, how='left', validate='1:1')
        assert sub['score'].null_count() == 0 and sub.height == target.height
        assert sub.group_by('feed_id').agg((pl.col('score').n_unique() == pl.len()).alias('u'))['u'].all(), 'ties'
        tmp = out.with_suffix('.tmp')
        sub.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), 'score').write_parquet(tmp)
        tmp.rename(out)
        print(
            f'{name} ({"PASS" if row["passed"] else "NOT recommended"}): feeds changed vs #88 {changed}; first place vs #84 changed '
            f'in {top1} feeds -> {out.name} sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}',
            flush=True,
        )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--selfcheck', action='store_true')
    ap.add_argument('--judge', action='store_true')
    ap.add_argument('--build', default='')
    ap.add_argument(
        '--only', default='', help='judge only these variants (comma list); JSON goes to lib4_probe_<date>_<only>.json'
    )
    a = ap.parse_args()
    if a.only:
        ONLY.update(x.strip() for x in a.only.split(','))
        OUT_JSON = OUT_JSON.with_name(OUT_JSON.stem + '_' + '_'.join(sorted(ONLY)) + '.json')
    if a.selfcheck:
        selfcheck()
    if a.judge:
        t = time.time()
        judge()
        print(f'judge done in {time.time() - t:.0f}s')
    if a.build:
        build([x.strip() for x in a.build.split(',') if x.strip()])
