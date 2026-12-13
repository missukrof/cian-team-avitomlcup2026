from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, __file__.rsplit('/', 1)[0])
spec = importlib.util.spec_from_file_location('lib4', Path(__file__).with_name('lib4_probe.py'))
l4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(l4)
from base import DATA, KEY, ROOT, scores
from submission_sweep import join_required_scores

l3, bal, fs = l4.l3, l4.bal, l4.fs
NAMES, REGIMES, BASE_FAM = l3.NAMES, l3.REGIMES, l3.BASE_FAM
S0, T0_ = l3.V0
FILE89 = ROOT / 'submissions/cand_lib4_j1_2026_11_21.parquet'
SHA89 = '95a3735135323edbcc113f82303827ede9fb906993adab97de17fb76070d5d3d'
ROB = list(S0)
J1T = T0_ + ('e5j_gate',)
DOSE_UP = {'medium': 0.85, 'long': 0.95}

V = {
    'base89': (None, S0, J1T, True, None, None),
    'M1': ({**BASE_FAM, 'f3': ROB, 'f6': ROB, 'fb': ROB}, (), J1T, True, None, None),
    'M2': ({**BASE_FAM, 'f3': ['e5_gate'], 'f6': ['e5_gate'], 'fb': ['e5_gate']}, (), ('e5j_gate',), False, None, None),
    'M3': (None, S0, J1T, True, DOSE_UP, None),
    'M4': ({**BASE_FAM, 'f3': ROB, 'f6': ROB, 'fb': ROB}, (), J1T, True, DOSE_UP, None),
    'M5': (None, S0, ('e5j_gate',), False, None, None),
    'M6': (None, S0, J1T, True, None, 'f3_jx0.15'),
    'M7': ({**BASE_FAM, **{f: BASE_FAM[f] + ['p5'] for f in ('f3', 'f6', 'fb')}}, (), (), True, None, None),
}
SCALE = np.sqrt(14398 / 8521)
OUT_JSON = Path(__file__).with_name(f'probe_design_{date.today()}.json')
P5 = 'l4_s397_2026-11-20/e4_stats_calibrated_p5_s40'


def apply(d, fam, S, T, keep):
    parts = ([fs.zc('jx0')] if keep else []) + [fs.zc(t) for t in T]
    jx = pl.col('jx0') if (keep and not T) else sum(parts) / len(parts)
    return bal.derive(d.with_columns(jx.alias('jx')), fam if fam is not None else l3.fam_for(S))


class Judge(l3.Judge):
    def __init__(self):
        super().__init__()
        for rg in REGIMES:
            self.frames[rg] = join_required_scores(self.frames[rg], scores(f'{P5}_val.parquet', 'score', 'p5'), 'p5')

    def per_feed(self, rg, *spec):
        if not spec or len(spec) == 2:
            spec = (None, (), (), True, None, None)
        key = (rg, json.dumps(spec, sort_keys=True, default=list))
        if key not in self.cache:
            fam, S, T, keep, dose, top = spec
            ro = l4.rank_of(apply(self.frames[rg], fam, S, T, keep), 'val', dose, top)
            meta = {n: (r.id[r.start], r.keep, r.late) for n, (_, r) in ro.items()}
            if not hasattr(self, 'meta0'):
                self.meta0 = meta
            assert all(np.array_equal(self.meta0[n][0], meta[n][0]) for n in NAMES)
            self.cache[key] = np.concatenate([fs.ndcg(r, -rk.astype(float)) for rk, r in ro.values()])
            return self.cache[key], meta
        return self.cache[key], None


def judge():
    J = Judge()
    base = {rg: J.per_feed(rg, *V['base89'])[0] for rg in REGIMES}
    print(
        '#89 form on val: '
        + ' | '.join(f'{rg} {bal.wmean(base[rg][J.keep], J.w[rg][J.keep])[0]:.6f}' for rg in REGIMES),
        flush=True,
    )
    out = {}
    for name in V:
        if name == 'base89':
            continue
        row = {}
        g = {rg: J.per_feed(rg, *V[name])[0] - base[rg] for rg in REGIMES}
        for rg in REGIMES:
            mu, se = bal.wmean(g[rg][J.keep], J.w[rg][J.keep])
            row[rg] = {
                'mean': mu,
                'se_val': se,
                'A': bal.wmean(g[rg][J.keep & ~J.late], J.w[rg][J.keep & ~J.late])[0],
                'B': bal.wmean(g[rg][J.keep & J.late], J.w[rg][J.keep & J.late])[0],
            }
        se_pub = row['pub']['se_val'] * SCALE
        dd = g['pub'] - g['fresh']
        se_dis = bal.wmean(dd[J.keep], J.w['pub'][J.keep])[1] * SCALE
        row.update(
            se_public=se_pub,
            z_gain=row['pub']['mean'] / se_pub,
            z_judge=(row['pub']['mean'] - row['fresh']['mean']) / se_pub,
            z_dis_own=(row['pub']['mean'] - row['fresh']['mean']) / se_dis,
        )
        out[name] = row
        print(
            f'{name} - #89: '
            + ' | '.join(
                f'{rg} {row[rg]["mean"]:+.6f} (A {row[rg]["A"]:+.6f} / B {row[rg]["B"]:+.6f})' for rg in REGIMES
            )
            + f' | SE_Public {se_pub:.6f}; z gain {row["z_gain"]:+.2f}; z judge {row["z_judge"]:+.2f}',
            flush=True,
        )
    pick = {}
    zj = max(out, key=lambda n: abs(out[n]['z_judge']))
    if abs(out[zj]['z_judge']) >= 2:
        pick['Q-judge'] = zj
    dose = [n for n in ('M1', 'M2', 'M3', 'M4', 'M5') if n not in pick.values()]
    zg = max(dose, key=lambda n: abs(out[n]['z_gain']))
    if abs(out[zg]['z_gain']) >= 2:
        pick['Q-dose'] = zg
    if 'M6' not in pick.values() and abs(out['M6']['z_judge']) >= 1.5:
        pick['Q-top1'] = 'M6'
    print(f'PICK (rule PROBE-0): {pick or "nothing clears the thresholds"}')
    OUT_JSON.write_text(json.dumps({'rows': out, 'pick': pick}, indent=1))
    print(f'-> {OUT_JSON.name}')


def test_frame():
    d = l4.test_frame()
    d = join_required_scores(d, scores(f'{P5}_test.parquet', 'score', 'p5'), 'p5')
    return join_required_scores(d, scores(FILE89.resolve(), 'score', 'f89'), 'f89')


def selfcheck():
    if hashlib.sha256(FILE89.read_bytes()).hexdigest() != SHA89:
        raise SystemExit('#89 sha mismatch')
    d = test_frame()
    fam, S, T, keep, dose, top = V['base89']
    for rk, r in l4.rank_of(apply(d, fam, S, T, keep), 'test', dose, top).values():
        assert np.array_equal(rk, r.ranks(r.rows['f89'].to_numpy())), r.region
    print('self-check OK: base89 spec reproduces the #89 file on test rank for rank')


def build(names):
    d = test_frame()
    target = pl.read_parquet(DATA / 'sample_submission.parquet').select(KEY).with_columns(pl.col(KEY).cast(pl.Int64))
    tag = date.today().isoformat().replace('-', '_')
    for name in names:
        fam, S, T, keep, dose, top = V[name]
        parts, top1, changed = [], 0, 0
        for rk, r in l4.rank_of(apply(d, fam, S, T, keep), 'test', dose, top).values():
            r84 = r.ranks(r.rows['f84'].to_numpy())
            r89 = r.ranks(r.rows['f89'].to_numpy())
            top1 += int((r.order(-rk.astype(float))[r.start] != r.order(-r84.astype(float))[r.start]).sum())
            changed += int((np.add.reduceat((rk != r89).astype(int), r.start) > 0).sum())
            parts.append(r.rows.select(KEY).with_columns(pl.Series('score', -rk.astype(np.float32))))
        if top1 and not top:
            raise SystemExit(f'{name}: first place changed in {top1} feeds')
        out = ROOT / f'submissions/cand_probe0_{name.lower()}_{tag}.parquet'
        if out.exists():
            raise FileExistsError(out)
        sub = target.join(pl.concat(parts), on=KEY, how='left', validate='1:1')
        assert sub['score'].null_count() == 0 and sub.height == target.height
        assert sub.group_by('feed_id').agg((pl.col('score').n_unique() == pl.len()).alias('u'))['u'].all(), 'ties'
        tmp = out.with_suffix('.tmp')
        sub.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), 'score').write_parquet(tmp)
        tmp.rename(out)
        print(
            f'{name}: feeds changed vs #89 {changed}; first place vs #84 changed in {top1} -> {out.name} sha256 '
            f'{hashlib.sha256(out.read_bytes()).hexdigest()}',
            flush=True,
        )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--selfcheck', action='store_true')
    ap.add_argument('--judge', action='store_true')
    ap.add_argument('--build', default='')
    a = ap.parse_args()
    if a.selfcheck:
        selfcheck()
    if a.judge:
        judge()
    if a.build:
        build([x.strip() for x in a.build.split(',') if x.strip()])
