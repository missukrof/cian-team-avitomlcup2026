from __future__ import annotations

import argparse
import json

from . import common as C


def load(tag: str) -> dict:
    return json.loads((C.ART / f'result_{tag}.json').read_text())


def raw(r: dict) -> dict:
    return r.get('raw', r) if r.get('weights') == 'ema' else r


def row(tag: str, r: dict) -> str:
    rr = raw(r)
    ema = (
        f'  ema {r["A"]:.5f} / {r["B"]:.5f} / {r["mean"]:.5f} ({r["mean"] - rr["mean"]:+.5f})'
        if r.get('weights') == 'ema'
        else ''
    )
    g = f'  g {rr["g"]:+.5f}  ρ {rr["rho"]:.3f}' if 'g' in rr else ''
    return (
        f'{tag:14s} ep {r["epochs"]:g} stats {int(bool(r.get("stats")))} seed {r["seed"]}  raw {rr["A"]:.5f} / {rr["B"]:.5f} / '
        f'{rr["mean"]:.5f}{g}{ema}'
    )


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(
        prog='avito-ranker-v2 report', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('tags', nargs='+')
    ap.add_argument('--base', default='full_e2')
    a = ap.parse_args(argv)
    base = load(a.base)
    print('tag            setup                    raw weights val-A / val-B / mean            EMA weights (EMA − raw)')
    print(row(a.base, base))
    verdicts = {}
    for t in a.tags:
        r = load(t)
        print(row(t, r))
        rr, br = raw(r), raw(base)
        dA, dB = rr['A'] - br['A'], rr['B'] - br['B']
        dm = (dA + dB) / 2
        v = {'dA': round(dA, 5), 'dB': round(dB, 5), 'dmean': round(dm, 5)}
        if r.get('weights') == 'ema':
            v['ema'] = 'keep EMA' if r['mean'] - rr['mean'] >= 0 else f'use raw: predict {t}_raw'
        same_stats, same_ep = bool(r.get('stats')) == bool(base.get('stats')), r['epochs'] == base['epochs']
        if r['epochs'] > base['epochs'] and same_stats:
            v['epochs'] = 'ADOPT' if dm >= 0.0010 and dB >= 0 else 'keep base epochs'
        if r.get('stats') and not base.get('stats') and same_ep:
            v['stats'] = 'ADOPT' if dm >= 0.0015 and dA > 0 and dB > 0 and dB >= 0.5 * dA else 'reject'
        if r.get('syn') and not base.get('syn') and same_ep and same_stats:
            first = r.get('seed') == base.get('seed')
            v['syn'] = (
                ('ADOPT (confirm with a second seed)' if dm >= 0.0015 and dA >= 0 and dB >= 0 else 'reject')
                if first
                else ('confirmed' if dm >= 0.0010 else 'not confirmed')
            )
        print(
            f'{"":14s} vs {a.base}: ΔA {dA:+.5f}  ΔB {dB:+.5f}  Δmean {dm:+.5f}  '
            + '  '.join(f'{k}: {v[k]}' for k in ('ema', 'epochs', 'stats', 'syn') if k in v)
        )
        verdicts[t] = v
    return verdicts
