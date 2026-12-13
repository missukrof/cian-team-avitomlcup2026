from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('zf2', HERE / 'zf2_probe.py')
z2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(z2)
pd, bal, fs = z2.pd, z2.bal, z2.fs
from base import DATA, KEY, ROOT, scores
from submission_sweep import join_required_scores

REGIMES = z2.REGIMES
Z6 = z2.Z6
NEW = ('e7v3', 'e7v3j', 's9', 'dro')
POOL = z2.POOL
FILE92 = ROOT / 'submissions/cand_probe1_q3_2026_11_22.parquet'
SHA92 = '5820ae0d66d93bd91b42d6720bb79ae120d9fb9c0c32340821e37101596cc53d'
DOSES = (0.5, 0.65, 0.75, 0.85, 1.0)
BASE = (NEW, 0.65, 0.0)
FIXED = {
    'D75': (NEW, 0.75, 0.0),
    'D85': (NEW, 0.85, 0.0),
    'D100': (NEW, 1.0, 0.0),
    **{f'+{m}': (NEW + (m,), 0.65, 0.0) for m in ('jxp5', 'e7v2', 'g1', 'e5_gate', 'e7v3c')},
    '-dro': (('e7v3', 'e7v3j', 's9'), 0.65, 0.0),
    '-e7v3j': (('e7v3', 's9', 'dro'), 0.65, 0.0),
    'M25': (NEW, 0.65, 0.25),
    'M50': (NEW, 0.65, 0.5),
}
OUT_JSON = HERE / f'zf4_probe_{date.today()}.json'
BASE_NAME = '#92'


def layers_of(lay):
    if not lay:
        return ()
    return (tuple(lay),) if isinstance(lay[0], str) else tuple(tuple(t) for t in lay)


LAYER = None


class Arena4(z2.Arena):
    def score4(self, r, z, fm, zform, members, dose, alpha):
        zm = sum(z[m] for m in members) / len(members)
        if alpha:
            zm = alpha * sum(z[m] for m in Z6) / len(Z6) + (1 - alpha) * zm
        mean = r.norm((1 + z2.FM_W[0]) * zm + fm, 'z')
        s = mean if dose >= 1.0 else (1 - dose) * zform + dose * mean
        if LAYER is None:
            return s
        out = z2.zraw(r, s)
        for col, w, form in layers_of(LAYER):
            x = r.rows[col].to_numpy().astype(np.float64)
            if form.startswith('z>') or form.startswith('z<='):
                m = r.size[r.group]
                gate = (m > int(form[2:])) if form.startswith('z>') else (m <= int(form[3:]))
                out = out + w * np.where(gate, z2.zraw(r, x), 0.0)
                continue
            out = out + w * (np.maximum(x, 0.0) if form == 'pos' else z2.zraw(r, x) if form == 'z' else x)
        return out

    def ndcg4(self, spec):
        global LAYER
        members, dose, alpha = spec[:3]
        extra = tuple(tuple(t) for t in spec[3]) if len(spec) > 3 and spec[3] else ()
        lay = (layers_of(LAYER) + extra) if extra else LAYER
        key = (tuple(sorted(members)), dose, alpha, lay)
        if key not in self.cache:
            keep, LAYER = LAYER, lay
            try:
                self.cache[key] = np.concatenate(
                    [fs.ndcg(r, self.score4(r, z, fm, zf_, key[0], dose, alpha)) for r, z, fm, zf_ in self.reg]
                )
            finally:
                LAYER = keep
        return self.cache[key]


def judge():
    J = pd.Judge()
    z2.set_fm(J)
    A = {
        rg: Arena4(z2.extend(J.frames[rg], z2.zf.SUF[rg], 'fm_val_test.parquet'), z2.form_rank(J.frames[rg], 'val'))
        for rg in REGIMES
    }
    base = {rg: A[rg].ndcg4(BASE) for rg in REGIMES}
    print(
        f'{BASE_NAME} on val: '
        + ' | '.join(f'{rg} {bal.wmean(base[rg][J.keep], J.w[rg][J.keep])[0]:.6f}' for rg in REGIMES),
        flush=True,
    )
    gain = lambda rg, spec: A[rg].ndcg4(spec) - base[rg]
    wm = lambda rg, spec, mask: bal.wmean(gain(rg, spec)[J.keep & mask], J.w[rg][J.keep & mask])[0]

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

    fmt = lambda row: (
        ' | '.join(
            f'{rg} {row[rg]["mean"]:+.6f} (A {row[rg]["A"]:+.6f} / B {row[rg]["B"]:+.6f}; {row[rg]["halves_pos"]}/6)'
            for rg in REGIMES
        )
        + f' | SE_Public {row["se_public"]:.6f}; z {row["z_gain"]:+.2f}'
    )
    ok = lambda r: bool(r['mean'] > 0 and r['A'] > 0 and r['B'] > 0 and r['halves_pos'] >= 5)
    out = {'variants': {}}
    for name, spec in FIXED.items():
        row = report(spec)
        row['rules'] = {
            'R1': ok(row['pub']),
            'R2': ok(row['priv']),
            'R3': bool(row['fresh']['mean'] >= -3e-4),
            'R4': bool(row['z_gain'] >= 0.5),
        }
        row.update(PASS=all(row['rules'].values()), members=list(spec[0]), dose=spec[1], alpha=spec[2])
        out['variants'][name] = row
        print(f'{name:9s} - {BASE_NAME}: {fmt(row)}; {row["rules"]} -> {"PASS" if row["PASS"] else "no"}', flush=True)

    def greedy(mask, tag):
        members, dose, cur = list(NEW), 0.65, 0.0
        obj = lambda spec: min(wm('pub', spec, mask), wm('priv', spec, mask))
        while True:
            moves = [(tuple(members + [m]), dose, 0.0) for m in POOL if m not in members]
            moves += [(tuple(x for x in members if x != m), dose, 0.0) for m in members if len(members) > 2]
            moves += [(tuple(members), d, 0.0) for d in DOSES if d != dose]
            best = max(((obj(s), s) for s in moves), key=lambda x: x[0])
            if best[0] - cur <= 1e-6:
                break
            cur, (mem, dose, _) = best[0], best[1]
            members = list(mem)
            print(f'  [{tag}] -> {sorted(members)} dose {dose}: min(pub, priv) {cur:+.6f}', flush=True)
        return tuple(sorted(members)), dose, 0.0

    honest = {rg: [] for rg in REGIMES}
    picks = []
    for i, (h, side) in enumerate(J.halves):
        spec = greedy(h == side, f'VG half {i}')
        picks.append([list(spec[0]), spec[1]])
        for rg in REGIMES:
            honest[rg].append(wm(rg, spec, h != side))
    spec = greedy(np.ones_like(J.keep), 'VG full')
    row = report(spec)
    hon = {rg: {'mean': float(np.mean(v)), 'pos': int(sum(x > 0 for x in v)), 'reads': v} for rg, v in honest.items()}
    row['rules'] = {
        'R1': bool(hon['pub']['mean'] > 0 and hon['pub']['pos'] >= 5),
        'R2': bool(hon['priv']['mean'] > 0 and hon['priv']['pos'] >= 5),
        'R3': bool(row['fresh']['mean'] >= -3e-4),
        'R4': bool(row['z_gain'] >= 0.5),
    }
    row.update(
        PASS=all(row['rules'].values()), members=list(spec[0]), dose=spec[1], alpha=0.0, honest=hon, half_picks=picks
    )
    out['variants']['VG'] = row
    print(f'VG        - {BASE_NAME} (full-val pick {list(spec[0])} dose {spec[1]}): {fmt(row)}')
    print(
        '  honest (6 halves): '
        + ' | '.join(f'{rg} {hon[rg]["mean"]:+.6f} ({hon[rg]["pos"]}/6)' for rg in REGIMES)
        + f'; {row["rules"]} -> '
        f'{"PASS" if row["PASS"] else "no"}',
        flush=True,
    )
    passed = [n for n, r in out['variants'].items() if r['PASS']]
    pick, hon_min = None, {}
    for n in passed:
        if n == 'VG':
            hon_min[n] = min(hon['pub']['mean'], hon['priv']['mean'])
        else:
            s = FIXED[n]
            hon_min[n] = float(
                np.mean([min(wm('pub', s, h != side), wm('priv', s, h != side)) for h, side in J.halves])
            )
    if passed:
        pick = max(hon_min, key=hon_min.get)
        print(f'passed {passed}; honest min(pub, priv) ' + ', '.join(f'{k} {v:+.6f}' for k, v in hon_min.items()))
    out.update(passed=passed, pick=pick, honest_min=hon_min)
    print(f'ZF-4: {"BUILD " + pick if pick else "NO FILE - " + BASE_NAME + " stays"}', flush=True)
    OUT_JSON.write_text(json.dumps(out, indent=1, default=float))


def test_arena():
    d = z2.extend(pd.test_frame(), 'test', 'fm_test.parquet')
    d = join_required_scores(d, scores(FILE92.resolve(), 'score', 'f92'), 'f92')
    rank89 = {n: (lambda r: r.ranks(r.rows['f89'].to_numpy()))(z2.Region(d, n)) for n in z2.NAMES}
    return d, Arena4(d, rank89)


def selfcheck():
    if hashlib.sha256(FILE92.read_bytes()).hexdigest() != SHA92:
        raise SystemExit(f'{BASE_NAME} sha mismatch')
    z2.set_fm(pd.Judge())
    _, A = test_arena()
    diff = feeds = 0
    for r, z, fm, zform in A.reg:
        rk = r.ranks(A.score4(r, z, fm, zform, *BASE))
        diff += int((np.add.reduceat((rk != r.ranks(r.rows['f92'].to_numpy())).astype(int), r.start) > 0).sum())
        feeds += len(r.start)
    print(
        f'self-check: base spec vs the {BASE_NAME} file on test - feeds with any rank difference {diff} of {feeds}',
        flush=True,
    )
    if diff > 0.002 * feeds:
        raise SystemExit(f'base spec does not reproduce {BASE_NAME}')


def build(name):
    res = json.loads(OUT_JSON.read_text())
    if name not in res['passed']:
        raise SystemExit(f'{name} did not pass ZF-4 (passed: {res["passed"]})')
    v = res['variants'][name]
    z2.set_fm(pd.Judge())
    _, A = test_arena()
    target = pl.read_parquet(DATA / 'sample_submission.parquet').select(KEY).with_columns(pl.col(KEY).cast(pl.Int64))
    parts, top92, changed, feeds = [], 0, 0, 0
    for r, z, fm, zform in A.reg:
        rk = r.ranks(A.score4(r, z, fm, zform, tuple(v['members']), v['dose'], v['alpha']))
        r92 = r.ranks(r.rows['f92'].to_numpy())
        top92 += int((r.order(-rk.astype(float))[r.start] != r.order(-r92.astype(float))[r.start]).sum())
        changed += int((np.add.reduceat((rk != r92).astype(int), r.start) > 0).sum())
        feeds += len(r.start)
        parts.append(r.rows.select(KEY).with_columns(pl.Series('score', -rk.astype(np.float32))))
    safe = name.lower().replace('+', 'p').replace('-', 'm')
    out = ROOT / f'submissions/cand_zf4_{safe}_{date.today().isoformat().replace("-", "_")}.parquet'
    if out.exists():
        raise FileExistsError(out)
    sub = target.join(pl.concat(parts), on=KEY, how='left', validate='1:1')
    assert sub['score'].null_count() == 0 and sub.height == target.height
    assert sub.group_by('feed_id').agg((pl.col('score').n_unique() == pl.len()).alias('u'))['u'].all(), 'ties'
    tmp = out.with_suffix('.tmp')
    sub.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), 'score').write_parquet(tmp)
    tmp.rename(out)
    print(
        f'{name}: members {v["members"]} dose {v["dose"]} alpha {v["alpha"]}; feeds {feeds}; changed vs {BASE_NAME} {changed}; first place differs '
        f'from {BASE_NAME} in {top92} -> {out.name} sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}',
        flush=True,
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--selfcheck', action='store_true')
    ap.add_argument('--judge', action='store_true')
    ap.add_argument('--build', nargs='*', default=[])
    a = ap.parse_args()
    if a.selfcheck:
        selfcheck()
    if a.judge:
        judge()
    for n in a.build:
        build(n)
