import argparse
import importlib.util
import itertools
import json
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('zf12', HERE / 'zf12_probe.py')
z12 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(z12)
z4, z2 = z12.z4, z12.z2
pd, bal = z2.pd, z2.bal
from base import ROOT

NEW5 = z4.NEW + ('e9j',)
z4.BASE = (NEW5, 0.65, 0.0)
z4.FILE92 = ROOT / 'submissions/cand_zf4_pe9j_2026_11_24.parquet'
z4.BASE_NAME = '#95'
z4.SHA92 = '1a8e02a1ee0e130fbe4a0a5463f1d420d787d9e3c3fac90a922bb45a25aa8ac3'
OTHERS = tuple(m for m in z2.POOL if m not in NEW5)
OUT_JSON = HERE / f'zf13_probe_{date.today()}.json'
z4.OUT_JSON = OUT_JSON


def classes():
    c = {
        'N1': {f'+{m}': (NEW5 + (m,), 0.65, 0.0) for m in OTHERS},
        'N2': {f'+{a}+{b}': (NEW5 + (a, b), 0.65, 0.0) for a, b in itertools.combinations(OTHERS, 2)},
        'R1m': {f'-{m}': (tuple(x for x in NEW5 if x != m), 0.65, 0.0) for m in NEW5},
        'SW': {f'{b}<-{a}': (tuple(b if x == a else x for x in NEW5), 0.65, 0.0) for a in NEW5 for b in OTHERS},
        'D': {f'D{int(d * 100)}': (NEW5, d, 0.0) for d in (0.5, 0.75, 0.85, 1.0)},
    }
    return c


def judge():
    J = pd.Judge()
    z2.set_fm(J)
    A = {
        rg: z4.Arena4(z2.extend(J.frames[rg], z2.zf.SUF[rg], 'fm_val_test.parquet'), z2.form_rank(J.frames[rg], 'val'))
        for rg in z2.REGIMES
    }
    base = {rg: A[rg].ndcg4(z4.BASE) for rg in z2.REGIMES}
    print(
        f'{z4.BASE_NAME} on val: '
        + ' | '.join(f'{rg} {bal.wmean(base[rg][J.keep], J.w[rg][J.keep])[0]:.6f}' for rg in z2.REGIMES),
        flush=True,
    )
    G = {}

    def gains(spec4):
        k = (tuple(sorted(spec4[0])), spec4[1], spec4[2]) + tuple(spec4[3:])
        if k not in G:
            G[k] = {rg: (A[rg].ndcg4(spec4) - base[rg]).astype(np.float32) for rg in z2.REGIMES}
        return G[k]

    wm = lambda g, rg, mask: bal.wmean(g[rg][J.keep & mask].astype(np.float64), J.w[rg][J.keep & mask])[0]
    full = np.ones_like(J.keep)

    def report(spec4):
        g, row = gains(spec4), {}
        for rg in z2.REGIMES:
            mu, se = bal.wmean(g[rg][J.keep].astype(np.float64), J.w[rg][J.keep])
            row[rg] = {
                'mean': mu,
                'se_val': se,
                'A': wm(g, rg, ~J.late),
                'B': wm(g, rg, J.late),
                'halves_pos': int(sum(wm(g, rg, h == s) > 0 for h, s in J.halves)),
            }
        row['se_public'] = row['pub']['se_val'] * pd.SCALE
        row['z_gain'] = row['pub']['mean'] / max(row['se_public'], 1e-12)
        row['minpp'] = min(row['pub']['mean'], row['priv']['mean'])
        return row

    def passes(row, zmin):
        p, q = row['pub'], row['priv']
        return bool(
            p['mean'] > 0
            and p['A'] > 0
            and p['B'] > 0
            and p['halves_pos'] >= 5
            and q['mean'] > 0
            and q['halves_pos'] >= 5
            and row['fresh']['mean'] >= -3e-4
            and row['z_gain'] >= zmin
        )

    out = {'classes': {}, 'variants': {}}
    for cname, variants in classes().items():
        zmin = 0.5 if cname.startswith('N') else 1.0
        rows = {}
        for i, (name, s4) in enumerate(variants.items()):
            rows[name] = report(s4)
            rows[name].update(members=list(s4[0]), dose=s4[1], alpha=s4[2], cls=cname, PASS=passes(rows[name], zmin))
            if (i + 1) % 50 == 0:
                print(f'  {cname}: {i + 1}/{len(variants)}', flush=True)
        hon = {'pub': [], 'priv': [], 'picks': []}
        for h, s in J.halves:
            sel = max(
                variants,
                key=lambda n: min(wm(gains(variants[n]), 'pub', h == s), wm(gains(variants[n]), 'priv', h == s)),
            )
            hon['picks'].append(sel)
            for rg in ('pub', 'priv'):
                hon[rg].append(wm(gains(variants[sel]), rg, h != s))
        hon_ok = bool(np.mean(hon['pub']) > 0 and np.mean(hon['priv']) > 0)
        top = sorted(rows, key=lambda n: rows[n]['minpp'], reverse=True)[:8]
        out['classes'][cname] = {
            'honest_pub': float(np.mean(hon['pub'])),
            'honest_priv': float(np.mean(hon['priv'])),
            'honest_ok': hon_ok,
            'half_picks': hon['picks'],
            'passed': [n for n in rows if rows[n]['PASS']],
            'top': top,
        }
        out['variants'].update({n: rows[n] for n in top})
        out['variants'].update({n: rows[n] for n in rows if rows[n]['PASS']})
        print(
            f'== {cname} ({len(variants)}): honest best-of-class pub {np.mean(hon["pub"]):+.6f} priv {np.mean(hon["priv"]):+.6f} '
            f'(picks {hon["picks"]}) -> {"class OK" if hon_ok else "class NOT honest"}; passed {len(out["classes"][cname]["passed"])}',
            flush=True,
        )
        for n in top:
            r = rows[n]
            print(
                f'   {n:24s} pub {r["pub"]["mean"]:+.6f} (A {r["pub"]["A"]:+.6f} / B {r["pub"]["B"]:+.6f}; {r["pub"]["halves_pos"]}/6) '
                f'priv {r["priv"]["mean"]:+.6f} ({r["priv"]["halves_pos"]}/6) fresh {r["fresh"]["mean"]:+.6f} z {r["z_gain"]:+.2f}'
                f'{" PASS" if r["PASS"] else ""}',
                flush=True,
            )
    cand = {n: r for n, r in out['variants'].items() if r['PASS'] and out['classes'][r['cls']]['honest_ok']}
    pick = None
    if cand:
        best = lambda cls: max((n for n in cand if cand[n]['cls'] == cls), key=lambda n: cand[n]['minpp'], default=None)
        n1, n2 = best('N1'), best('N2')
        others = [n for n in cand if cand[n]['cls'] not in ('N1', 'N2')]
        pool = [x for x in (n1, n2) if x] + others
        pick = max(pool, key=lambda n: cand[n]['minpp'])
        if n1 and pick == n2 and cand[n2]['minpp'] - cand[n1]['minpp'] < cand[n2]['se_public'] / 2:
            pick = n1
    out['pick'] = pick
    OUT_JSON.write_text(json.dumps(out, indent=1, default=float))
    if pick:
        r = cand[pick]
        print(
            f'ZF-13: BUILD {pick} ({r["cls"]}): members {r["members"]} dose {r["dose"]}; pub {r["pub"]["mean"]:+.6f} priv {r["priv"]["mean"]:+.6f} '
            f'fresh {r["fresh"]["mean"]:+.6f} z {r["z_gain"]:+.2f}'
        )
    else:
        print(f'ZF-13: NO FILE - {z4.BASE_NAME} stays')


def build(name):
    res = json.loads(OUT_JSON.read_text())
    if name != res['pick'] and not res['variants'].get(name, {}).get('PASS'):
        raise SystemExit(f'{name} is not the ZF-13 pick ({res["pick"]}) nor a passed variant')
    res['passed'] = [name]
    z4.OUT_JSON = OUT_JSON.with_name(OUT_JSON.stem + '_build.json')
    z4.OUT_JSON.write_text(json.dumps(res, default=float))
    z4.build(name)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--selfcheck', action='store_true')
    ap.add_argument('--judge', action='store_true')
    ap.add_argument('--build', default='')
    a = ap.parse_args()
    if a.selfcheck:
        z4.selfcheck()
    if a.judge:
        judge()
    if a.build:
        build(a.build)
