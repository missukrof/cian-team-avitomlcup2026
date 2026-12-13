from __future__ import annotations

import argparse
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
spec = importlib.util.spec_from_file_location('bal', Path(__file__).with_name('bal_probe.py'))
bal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bal)
from base import DATA, KEY, ROOT
from submission_sweep import Region

fs, pf, cm = bal.fs, bal.pf, bal.cm
NAMES, BASE_FAM = bal.NAMES, bal.BASE_FAM
E4 = {
    'g1': 'h100_2026-11-21/g1/e4_stats_calibrated_g1p5_s50',
    'g1c': 'h100_2026-11-21/g1/e4_stats_calibrated_g1p5c_s50',
    'mw': 'a100_day_2026-11-21/mw/e4_stats_calibrated_mw_s33',
    'ageb': 'a100_day_2026-11-21/age/e4_stats_calibrated_age_b_s25',
    'age': 'a100_day_2026-11-21/age/e4_stats_calibrated_age_s24',
    'e5_gate': 'a100_e5_2026-11-21/x/e5_e5_gate_s26',
    'e5_fixed': 'a100_e5_2026-11-21/x/e5_e5_fixed_s26',
    'e5c_gate': 'a100_e5_2026-11-21/x/e5c_e5_gate_s26',
    'e5c_fixed': 'a100_e5_2026-11-21/x/e5c_e5_fixed_s26',
}
JX = {'e5j_gate': 'a100_e5_2026-11-21/x/e5j_e5_gate_s26', 'e5j_fixed': 'a100_e5_2026-11-21/x/e5j_e5_fixed_s26'}
R_ALL = {**E4, **JX}
V0 = (('ageb', 'e5_gate', 'g1', 'mw'), ('e5j_gate',))
OUT_JSON = Path(__file__).with_name(f'lib3_probe_{date.today()}.json')
REGIMES = ('fresh', 'pub', 'priv')


def fam_for(S):
    return {**BASE_FAM, **{f: BASE_FAM[f] + list(S) for f in ('f3', 'f6', 'fb')}}


def apply(d, S, T):
    """the frame of variant (S, T): JX slot rebuilt from jx0 (+ T), family columns re-derived"""
    jx = (sum([fs.zc('jx0')] + [fs.zc(t) for t in T]) / (1 + len(T))) if T else pl.col('jx0')
    return bal.derive(d.with_columns(jx.alias('jx')), fam_for(S))


class Judge:
    def __init__(self):
        t = time.time()
        F = bal.load_variant('val', BASE_FAM, R_ALL)
        F = F.with_columns(pl.col('jx').alias('jx0'))
        self.frames = {
            'fresh': F,
            'pub': bal.age(F, 'pub', R_ALL, BASE_FAM),
            'priv': bal.age(F, 'priv', R_ALL, BASE_FAM),
        }
        self.cache = {}
        g, meta = self.per_feed('fresh', (), ())
        self.fid = np.concatenate([meta[n][0] for n in NAMES])
        self.keep = np.concatenate([meta[n][1] for n in NAMES])
        self.late = np.concatenate([meta[n][2] for n in NAMES])
        W = bal.comp_weights().select('feed_id', 'w_pub', 'w_priv')
        wv = pl.DataFrame({'feed_id': self.fid}).join(W, on='feed_id', how='left').fill_null(1.0)
        self.w = {'fresh': np.ones(len(self.fid)), 'pub': wv['w_pub'].to_numpy(), 'priv': wv['w_priv'].to_numpy()}
        self.halves = [(cm.salt_half(self.fid, s), side) for s in (1, 2, 3) for side in (True, False)]
        print(f'judge ready in {time.time() - t:.0f}s; scored feeds {int(self.keep.sum())}', flush=True)

    def per_feed(self, rg, S, T):
        key = (rg, tuple(sorted(S)), tuple(sorted(T)))
        if key not in self.cache:
            out, meta = bal.per_feed(apply(self.frames[rg], key[1], key[2]))
            if not hasattr(self, 'meta0'):
                self.meta0 = meta
            assert all(np.array_equal(self.meta0[n][0], meta[n][0]) for n in NAMES), 'feed order differs'
            self.cache[key] = np.concatenate([out[n] for n in NAMES])
            return self.cache[key], meta
        return self.cache[key], None

    def gain(self, rg, S, T):
        return self.per_feed(rg, S, T)[0] - self.per_feed(rg, (), ())[0]

    def mean(self, rg, S, T, mask):
        m = self.keep & mask
        return bal.wmean(self.gain(rg, S, T)[m], self.w[rg][m])[0]

    def objective(self, S, T, mask):
        return min(self.mean('pub', S, T, mask), self.mean('priv', S, T, mask))

    def greedy(self, mask, tag):
        S, T, cur = [], [], 0.0
        while True:
            moves = [(S + [m], T) for m in E4 if m not in S] + [(S, T + [j]) for j in JX if j not in T]
            if not moves:
                break
            scored = [(self.objective(s, t, mask), s, t) for s, t in moves]
            best = max(scored, key=lambda x: x[0])
            if best[0] - cur <= 0:
                break
            cur, S, T = best
            print(f'  [{tag}] + -> E4 {sorted(S)} JX {sorted(T)}: min(pub, priv) {cur:+.6f}', flush=True)
        return tuple(sorted(S)), tuple(sorted(T))

    def report(self, S, T, mask=None):
        mask = np.ones_like(self.keep) if mask is None else mask
        row = {}
        for rg in REGIMES:
            m = self.keep & mask
            g = self.gain(rg, S, T)
            mu, se = bal.wmean(g[m], self.w[rg][m])
            row[rg] = {
                'mean': mu,
                'se': se,
                'A': bal.wmean(g[m & ~self.late], self.w[rg][m & ~self.late])[0],
                'B': bal.wmean(g[m & self.late], self.w[rg][m & self.late])[0],
            }
        return row


def fmt(row):
    return ' | '.join(
        f'{rg} {row[rg]["mean"]:+.6f} ± {row[rg]["se"]:.6f} (A {row[rg]["A"]:+.6f} / B {row[rg]["B"]:+.6f})'
        for rg in REGIMES
    )


def judge():
    J = Judge()
    base = {rg: bal.wmean(J.per_feed(rg, (), ())[0][J.keep], J.w[rg][J.keep])[0] for rg in REGIMES}
    print(
        f'#86 form on val: fresh {base["fresh"]:.6f} | pub-like {base["pub"]:.6f} | priv-like {base["priv"]:.6f}',
        flush=True,
    )
    print('single moves on full val (information):')
    for m in E4:
        print(f'  +{m:9s} E4: {fmt(J.report((m,), ()))}', flush=True)
    for j in JX:
        print(f'  +{j:9s} JX: {fmt(J.report((), (j,)))}', flush=True)
    out = {'base': base, 'variants': {}}
    for name in ('V0', 'VG'):
        honest = {rg: [] for rg in REGIMES}
        picks = []
        for h, side in J.halves:
            sel, rd = (h == side), (h != side)
            S, T = V0 if name == 'V0' else J.greedy(sel, f'{name} half')
            picks.append([list(S), list(T)])
            for rg in REGIMES:
                honest[rg].append(J.mean(rg, S, T, rd))
        S, T = V0 if name == 'V0' else J.greedy(np.ones_like(J.keep), f'{name} full')
        full = J.report(S, T)
        hon = {
            rg: {'mean': float(np.mean(v)), 'pos': int(sum(x > 0 for x in v)), 'halves': v} for rg, v in honest.items()
        }
        out['variants'][name] = {
            'S': list(S),
            'T': list(T),
            'full': full,
            'honest': hon,
            'half_picks': picks,
            'honest_min': min(hon['pub']['mean'], hon['priv']['mean']),
        }
        print(f'\n{name}: E4 + {list(S)}, JX + {list(T)}\n  full val: {fmt(full)}')
        print(
            '  honest (6 halves): '
            + ' | '.join(f'{rg} {hon[rg]["mean"]:+.6f} ({hon[rg]["pos"]}/6 > 0)' for rg in REGIMES)
        )
        if name == 'VG':
            print(f'  half picks: {picks}')
    best = max(out['variants'], key=lambda v: out['variants'][v]['honest_min'])
    v = out['variants'][best]
    L = {
        'L1': v['honest']['pub']['mean'] > 0 and v['honest']['pub']['pos'] >= 5,
        'L2': v['honest']['priv']['mean'] > 0 and v['honest']['priv']['pos'] >= 5,
        'L3': v['honest']['fresh']['mean'] >= -0.0003,
        'L4': all(v['full'][rg][d] > 0 for rg in ('pub', 'priv') for d in ('A', 'B')),
    }
    out.update(
        pick=best,
        rules=L,
        recommended=all(L.values()),
        forecast_public=[0.5 * v['honest']['pub']['mean'], 1.0 * v['honest']['pub']['mean']],
    )
    print(
        f'\nPICK {best}: rules {L} -> {"RECOMMENDED (L5 checked at build)" if all(L.values()) else "NOT recommended"}; '
        f'Public forecast vs #86 {out["forecast_public"][0]:+.6f} … {out["forecast_public"][1]:+.6f}'
    )
    OUT_JSON.write_text(json.dumps(out, indent=1))
    print(f'-> {OUT_JSON.name}')


def build():
    res = json.loads(OUT_JSON.read_text())
    v = res['variants'][res['pick']]
    S, T = tuple(v['S']), tuple(v['T'])
    if hashlib.sha256(pf.FILE86.read_bytes()).hexdigest() != pf.SHA86:
        raise SystemExit('#86 file sha mismatch')
    d = bal.load_variant('test', BASE_FAM, R_ALL).with_columns(pl.col('jx').alias('jx0'))
    d = apply(d, S, T)
    target = pl.read_parquet(DATA / 'sample_submission.parquet').select(KEY).with_columns(pl.col(KEY).cast(pl.Int64))
    parts, top1, changed = [], 0, 0
    for n in NAMES:
        r = Region(d, n)
        r84 = r.ranks(r.rows['f84'].to_numpy())
        rank = pf.form86(r, n, 'test', r84)
        r86 = r.ranks(r.rows['f86'].to_numpy())
        top1 += int((r.order(-rank.astype(float))[r.start] != r.order(-r84.astype(float))[r.start]).sum())
        changed += int((np.add.reduceat((rank != r86).astype(int), r.start) > 0).sum())
        parts.append(r.rows.select(KEY).with_columns(pl.Series('score', -rank.astype(np.float32))))
    if top1:
        raise SystemExit(f'L5 FAIL: first place of #84 changed in {top1} feeds')
    out = ROOT / f'submissions/cand_lib3_{res["pick"].lower()}_{date.today().isoformat().replace("-", "_")}.parquet'
    if out.exists():
        raise FileExistsError(out)
    sub = target.join(pl.concat(parts), on=KEY, how='left', validate='1:1')
    assert sub['score'].null_count() == 0 and sub.height == target.height
    tmp = out.with_suffix('.tmp')
    sub.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), 'score').write_parquet(tmp)
    tmp.rename(out)
    print(
        f'{res["pick"]}: E4 + {list(S)}, JX + {list(T)}; feeds changed vs #86 {changed}; L5 first place = #84 everywhere -> '
        f'{out.name} sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}'
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--judge', action='store_true')
    ap.add_argument('--build', action='store_true')
    ap.add_argument('--selfcheck', action='store_true', help='base variant of the frame = #86 recipe on test')
    a = ap.parse_args()
    if a.selfcheck:
        d = bal.load_variant('test', BASE_FAM, R_ALL).with_columns(pl.col('jx').alias('jx0'))
        d = apply(d, (), ())
        for n in NAMES:
            r = Region(d, n)
            rk = pf.form86(r, n, 'test', r.ranks(r.rows['f84'].to_numpy()))
            assert np.array_equal(rk, r.ranks(r.rows['f86'].to_numpy())), n
        print('self-check OK: empty variant reproduces #86 on test rank for rank')
    if a.judge:
        judge()
    if a.build:
        build()
