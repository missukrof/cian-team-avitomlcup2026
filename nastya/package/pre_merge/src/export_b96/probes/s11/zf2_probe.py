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

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('zf', HERE / 'zf_probe.py')
zf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zf)
pd, l4, bal, fs, Region = zf.pd, zf.l4, zf.bal, zf.fs, zf.Region
sys.path.insert(0, str(HERE))
import wrake

wrake.install(pd)
from base import DATA, KEY, ROOT, scores
from submission_sweep import join_required_scores

NAMES, REGIMES = zf.NAMES, zf.REGIMES
FM_W = [-0.0112, 0.696, -0.0614]
FILE91 = ROOT / 'submissions/cand_zf0_h50_2026_11_22.parquet'
SHA91 = 'bb326ba203a5b3ebd8d11936fa6d01223ebfae72ebbb504c847d275c8536a657'
Z6 = ('g1', 'e5_gate', 'e7v2', 'jxp5', 'mw', 'ageb')
POOL = (
    'g1',
    'g1c',
    'mw',
    'age',
    'ageb',
    'e5_gate',
    'e5_fixed',
    'e7v2',
    'jxp5',
    'jx0',
    'sfr',
    'e4',
    'e5c_gate',
    'e5j_gate',
    'e7v2c',
    'e7v2j',
    'e7v3',
    'e7v3c',
    'e7v3j',
    's9',
    'dro',
)
DOSES = (0.35, 0.5, 0.65, 0.8)
BASE = (Z6, 0.5)
FIXED = {
    'D35': (Z6, 0.35),
    'D65': (Z6, 0.65),
    'D80': (Z6, 0.8),
    'A9': (Z6 + ('e5_fixed', 'g1c', 'age'), 0.5),
    'N8': (Z6 + ('jx0', 'sfr'), 0.5),
    'C10': (Z6 + ('e5c_gate', 'e5j_gate', 'e7v2c', 'e7v2j'), 0.5),
    'E7': (Z6 + ('e4',), 0.5),
}
N3 = Z6 + ('e7v3', 's9', 'dro')
FIXED = {
    'N3': (N3, 0.5),
    'N4': (N3 + ('e7v3j',), 0.5),
    'R3': (tuple('e7v3' if m == 'e7v2' else m for m in Z6) + ('s9', 'dro'), 0.5),
    'N3D65': (N3, 0.65),
    **FIXED,
}
OUT_JSON = HERE / f'zf2_probe_{date.today()}.json'
E7 = 'h100_2026-11-21/e7v2/{}_e7v2_s28_{}.parquet'
NEW = {
    'e7v3': 'h100_2026-11-21/e7v3/e5_e7v3_s29_{}.parquet',
    'e7v3c': 'h100_2026-11-21/e7v3/e5c_e7v3_s29_{}.parquet',
    'e7v3j': 'h100_2026-11-21/e7v3/e5j_e7v3_s29_{}.parquet',
    's9': 's9_results_2026-11-21/x/e4_s9_s60_{}.parquet',
    'dro': 'm3_results_2026-11-22/x/e4_e7_dro_s52_{}.parquet',
}


def extend(d, suffix, fm_name):
    d = zf.extend(d, suffix, fm_name)
    for col, pre in (('e7v2c', 'e5c'), ('e7v2j', 'e5j')):
        d = join_required_scores(d, scores(E7.format(pre, suffix), 'score', col), col)
    for col, pat in NEW.items():
        d = join_required_scores(d, scores(pat.format(suffix), 'score', col), col)
    return d.sort(KEY)


def set_fm(J):
    """the exact FM weights of the #91 build (deterministic refit on all val, pub-like regime)"""
    _, ws = zf.fm_layer(zf.extend(J.frames['pub'], zf.SUF['pub'], 'fm_val_test.parquet'), 'zm6', crossfit=False)
    FM_W[:] = ws[0]
    print(f'FM weights of #91: {np.round(FM_W, 4).tolist()}', flush=True)


def zraw(r, v):
    """within-feed z as fs.zc (no clipping), the form used for the members of #91"""
    m = np.add.reduceat(v, r.start) / r.size
    d = v - m[r.group]
    sd = np.sqrt(np.add.reduceat(d * d, r.start) / r.size)
    return d / np.maximum(sd[r.group], 1e-9)


class Arena:
    def __init__(self, d, rank89):
        self.reg = []
        for n in NAMES:
            r = Region(d, n)
            z = {m: zraw(r, r.rows[m].to_numpy().astype(np.float64)) for m in POOL}
            fm = FM_W[1] * r.rows['fmc'].to_numpy() + FM_W[2] * r.rows['fmu'].to_numpy()
            self.reg.append((r, z, fm, r.norm(-rank89[n].astype(np.float64), 'z')))
        self.ids = np.concatenate([r.id[r.start] for r, *_ in self.reg])
        self.cache = {}

    def score(self, r, z, fm, zform, members, dose):
        zm = sum(z[m] for m in members) / len(members)
        return (1 - dose) * zform + dose * r.norm((1 + FM_W[0]) * zm + fm, 'z')

    def ndcg(self, members, dose):
        key = (tuple(sorted(members)), dose)
        if key not in self.cache:
            self.cache[key] = np.concatenate(
                [fs.ndcg(r, self.score(r, z, fm, zf_, key[0], dose)) for r, z, fm, zf_ in self.reg]
            )
        return self.cache[key]


def form_rank(frame, split):
    fam, S, T, keep, dose, top = pd.V['base89']
    ro = l4.rank_of(pd.apply(frame, fam, S, T, keep), split, dose, top)
    return {n: ro[n][0] for n in NAMES}


def judge():
    J = pd.Judge()
    set_fm(J)
    A = {}
    for rg in REGIMES:
        A[rg] = Arena(extend(J.frames[rg], zf.SUF[rg], 'fm_val_test.parquet'), form_rank(J.frames[rg], 'val'))
        assert np.array_equal(A[rg].ids, J.fid)
    base = {rg: A[rg].ndcg(*BASE) for rg in REGIMES}
    print(
        '#91 form on val: '
        + ' | '.join(f'{rg} {bal.wmean(base[rg][J.keep], J.w[rg][J.keep])[0]:.6f}' for rg in REGIMES),
        flush=True,
    )
    gain = lambda rg, spec: A[rg].ndcg(*spec) - base[rg]
    wm = lambda rg, spec, mask: bal.wmean(gain(rg, spec)[J.keep & mask], J.w[rg][J.keep & mask])[0]
    full = np.ones_like(J.keep)

    def report(spec):
        row = {}
        for rg in REGIMES:
            g, w = gain(rg, spec), J.w[rg]
            mu, se = bal.wmean(g[J.keep], w[J.keep])
            hv = [wm(rg, spec, h == side) for h, side in J.halves]
            row[rg] = {
                'mean': mu,
                'se_val': se,
                'A': wm(rg, spec, ~J.late),
                'B': wm(rg, spec, J.late),
                'halves_pos': int(sum(x > 0 for x in hv)),
            }
        row['se_public'] = row['pub']['se_val'] * pd.SCALE
        row['z_gain'] = row['pub']['mean'] / max(row['se_public'], 1e-12)
        return row

    def fmt(row):
        return (
            ' | '.join(
                f'{rg} {row[rg]["mean"]:+.6f} (A {row[rg]["A"]:+.6f} / B {row[rg]["B"]:+.6f}; {row[rg]["halves_pos"]}/6)'
                for rg in REGIMES
            )
            + f' | SE_Public {row["se_public"]:.6f}; z {row["z_gain"]:+.2f}'
        )

    out = {'variants': {}}
    ok = lambda r: bool(r['mean'] > 0 and r['A'] > 0 and r['B'] > 0 and r['halves_pos'] >= 5)
    for name, spec in FIXED.items():
        row = report(spec)
        row['rules'] = {
            'R1': ok(row['pub']),
            'R2': ok(row['priv']),
            'R3': bool(row['fresh']['mean'] >= -3e-4),
            'R4': bool(row['z_gain'] >= 0.5),
        }
        row.update(PASS=all(row['rules'].values()), members=list(spec[0]), dose=spec[1])
        out['variants'][name] = row
        print(f'{name:4s} - #91: {fmt(row)}; {row["rules"]} -> {"PASS" if row["PASS"] else "no"}', flush=True)
    print('single moves from #91 on full val (information):')
    for m in POOL:
        spec = (tuple(x for x in Z6 if x != m), 0.5) if m in Z6 else (Z6 + (m,), 0.5)
        r = report(spec)
        print(
            f'  {"-" if m in Z6 else "+"}{m:9s}: ' + ' | '.join(f'{rg} {r[rg]["mean"]:+.6f}' for rg in REGIMES),
            flush=True,
        )

    def greedy(mask, tag):
        members, dose, cur = list(Z6), 0.5, 0.0
        obj = lambda spec: min(wm('pub', spec, mask), wm('priv', spec, mask))
        while True:
            moves = [(tuple(members + [m]), dose) for m in POOL if m not in members]
            moves += [(tuple(x for x in members if x != m), dose) for m in members if len(members) > 2]
            moves += [(tuple(members), d) for d in DOSES if d != dose]
            best = max(((obj(s), s) for s in moves), key=lambda x: x[0])
            if best[0] - cur <= 1e-6:
                break
            cur, (mem, dose) = best[0], best[1]
            members = list(mem)
            print(f'  [{tag}] -> {sorted(members)} dose {dose}: min(pub, priv) {cur:+.6f}', flush=True)
        return tuple(sorted(members)), dose

    honest = {rg: [] for rg in REGIMES}
    picks = []
    for i, (h, side) in enumerate(J.halves):
        spec = greedy(h == side, f'VG half {i}')
        picks.append([list(spec[0]), spec[1]])
        for rg in REGIMES:
            honest[rg].append(wm(rg, spec, h != side))
    spec = greedy(full, 'VG full')
    row = report(spec)
    hon = {rg: {'mean': float(np.mean(v)), 'pos': int(sum(x > 0 for x in v)), 'reads': v} for rg, v in honest.items()}
    row['rules'] = {
        'R1': bool(hon['pub']['mean'] > 0 and hon['pub']['pos'] >= 5),
        'R2': bool(hon['priv']['mean'] > 0 and hon['priv']['pos'] >= 5),
        'R3': bool(row['fresh']['mean'] >= -3e-4),
        'R4': bool(row['z_gain'] >= 0.5),
    }
    row.update(PASS=all(row['rules'].values()), members=list(spec[0]), dose=spec[1], honest=hon, half_picks=picks)
    out['variants']['VG'] = row
    print(f'VG   - #91 (full-val pick {list(spec[0])} dose {spec[1]}): {fmt(row)}')
    print(
        '  honest (6 halves): '
        + ' | '.join(f'{rg} {hon[rg]["mean"]:+.6f} ({hon[rg]["pos"]}/6)' for rg in REGIMES)
        + f'; {row["rules"]} -> '
        f'{"PASS" if row["PASS"] else "no"}'
    )
    passed = [n for n, r in out['variants'].items() if r['PASS']]
    pick = None
    if passed:
        hon_min = {}
        for n in passed:
            if n == 'VG':
                hon_min[n] = min(hon['pub']['mean'], hon['priv']['mean'])
            else:
                s = FIXED[n]
                hon_min[n] = float(
                    np.mean([min(wm('pub', s, h != side), wm('priv', s, h != side)) for h, side in J.halves])
                )
        pick = max(hon_min, key=hon_min.get)
        out['honest_min'] = hon_min
        print(f'passed {passed}; honest min(pub, priv) {hon_min}')
    out.update(passed=passed, pick=pick)
    print(f'ZF-2: {"BUILD " + pick if pick else "NO FILE - #91 stays"}')
    OUT_JSON.write_text(json.dumps(out, indent=1, default=float))
    print(f'-> {OUT_JSON.name}')


def test_arena():
    d = extend(pd.test_frame(), 'test', 'fm_test.parquet')
    d = join_required_scores(d, scores(FILE91.resolve(), 'score', 'f91'), 'f91')
    rank89 = {}
    regs = {n: Region(d, n) for n in NAMES}
    for n, r in regs.items():
        rank89[n] = r.ranks(r.rows['f89'].to_numpy())
    return d, Arena(d, rank89)


def selfcheck():
    if hashlib.sha256(FILE91.read_bytes()).hexdigest() != SHA91:
        raise SystemExit('#91 sha mismatch')
    set_fm(pd.Judge())
    d, A = test_arena()
    diff = feeds = 0
    for r, z, fm, zform in A.reg:
        rk = r.ranks(A.score(r, z, fm, zform, Z6, 0.5))
        diff += int((np.add.reduceat((rk != r.ranks(r.rows['f91'].to_numpy())).astype(int), r.start) > 0).sum())
        feeds += len(r.start)
    print(f'self-check: base spec vs the #91 file on test - feeds with any rank difference {diff} of {feeds}')
    if diff > 0.002 * feeds:
        raise SystemExit('base spec does not reproduce #91')


def build(name):
    res = json.loads(OUT_JSON.read_text())
    if name not in res['passed']:
        raise SystemExit(f'{name} did not pass ZF-2 (passed: {res["passed"]})')
    v = res['variants'][name]
    set_fm(pd.Judge())
    d, A = test_arena()
    target = pl.read_parquet(DATA / 'sample_submission.parquet').select(KEY).with_columns(pl.col(KEY).cast(pl.Int64))
    parts, top91, changed, feeds = [], 0, 0, 0
    for r, z, fm, zform in A.reg:
        rk = r.ranks(A.score(r, z, fm, zform, tuple(v['members']), v['dose']))
        r91 = r.ranks(r.rows['f91'].to_numpy())
        top91 += int((r.order(-rk.astype(float))[r.start] != r.order(-r91.astype(float))[r.start]).sum())
        changed += int((np.add.reduceat((rk != r91).astype(int), r.start) > 0).sum())
        feeds += len(r.start)
        parts.append(r.rows.select(KEY).with_columns(pl.Series('score', -rk.astype(np.float32))))
    out = ROOT / f'submissions/cand_zf2_{name.lower()}_{date.today().isoformat().replace("-", "_")}.parquet'
    if out.exists():
        raise FileExistsError(out)
    sub = target.join(pl.concat(parts), on=KEY, how='left', validate='1:1')
    assert sub['score'].null_count() == 0 and sub.height == target.height
    assert sub.group_by('feed_id').agg((pl.col('score').n_unique() == pl.len()).alias('u'))['u'].all(), 'ties'
    tmp = out.with_suffix('.tmp')
    sub.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), 'score').write_parquet(tmp)
    tmp.rename(out)
    print(
        f'{name}: members {v["members"]} dose {v["dose"]}; feeds {feeds}; changed vs #91 {changed}; first place differs from #91 in {top91} -> '
        f'{out.name} sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}'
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
        build(a.build)
