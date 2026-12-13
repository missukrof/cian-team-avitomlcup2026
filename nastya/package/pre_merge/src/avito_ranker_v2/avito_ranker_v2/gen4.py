from __future__ import annotations

import json
import sys
import time

from . import common as C

MEMBERS = [
    'kd3aux_st4_d128_s3',
    'kd3aux_st4_d128_s4',
    'kd3aux_st4_d128_s5',
    'kd3aux_st4_d128_s6',
    'syn2_kd_s3',
    'syn2_kdhead_s3',
]

TEACHERS = {'t4a': [1, 1, 1, 1, 3, 1], 't4b': [1, 3, 1, 1, 1, 1], 't4c': [1, 1, 1, 1, 1, 3], 't4d': [1, 1, 1, 3, 1, 1]}
SEED_TEACHER = {7: 't4a', 8: 't4b', 9: 't4c', 10: 't4d'}
REF_TAG = 'syn2_kd_s3'
T1_MARGIN, L1_HALF = 0.0005, -0.0005
PREFIX = {('t4', True): 'g4len', ('t4', False): 'g4', ('t3', False): 'g4ref'}


def read(tag: str) -> dict | None:
    """A, B, mean of a finished run (None if it has no result file)"""
    p = C.ART / f'result_{tag}.json'
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    return {
        'A': float(r['A']),
        'B': float(r['B']),
        'mean': (float(r['A']) + float(r['B'])) / 2,
        'g': r.get('g'),
        'rho': r.get('rho'),
    }


def decide(g: dict, l: dict | None, ref_mean: float, r: dict | None = None) -> dict:
    """the screen rules T1 / T2 / L1 -> {"family": "t4" | "t3" | "ref", "len": bool, "why": [...]}"""
    why = []
    if g['mean'] >= ref_mean - T1_MARGIN:
        family = 't4'
        why.append(f'T1 pass: G {g["mean"]:.5f} >= {REF_TAG} {ref_mean:.5f} - {T1_MARGIN}')
    elif r is None:
        return {
            'family': 'ref',
            'len': False,
            'why': [
                f'T1 FAIL: G {g["mean"]:.5f} < {REF_TAG} {ref_mean:.5f} - {T1_MARGIN} -> the control R (teacher t3, same seed) is needed'
            ],
        }
    else:
        family = 't4' if g['mean'] >= r['mean'] else 't3'
        why.append(
            f'T1 fail, T2: G {g["mean"]:.5f} vs R {r["mean"]:.5f} ({g["mean"] - r["mean"]:+.5f}) -> teacher family {family}'
        )
    use_len = False
    if family == 't3':
        why.append('family t3 = the measured recipe: --len_attn is not added (it was judged on the t4 teacher only)')
    elif l is None:
        why.append('L1: no L run -> --len_attn off')
    else:
        d, da, db = l['mean'] - g['mean'], l['A'] - g['A'], l['B'] - g['B']
        use_len = d >= 0 and min(da, db) >= L1_HALF
        why.append(
            f'L1 {"pass" if use_len else "FAIL"}: L - G mean {d:+.5f} (A {da:+.5f}, B {db:+.5f}; needs >= 0 and both halves >= {L1_HALF})'
            f' -> --len_attn {"on" if use_len else "off"}'
        )
    return {'family': family, 'len': use_len, 'why': why}


def screen() -> dict:
    g, l, r, ref = read('g4_s7'), read('g4len_s7'), read('g4ref_s7'), read(REF_TAG)
    if g is None:
        raise SystemExit('gen4 screen: result_g4_s7.json is missing (the G run has not finished)')
    if ref is None:
        raise SystemExit(f'gen4 screen: result_{REF_TAG}.json is missing (the reference of rule T1)')
    d = decide(g, l, ref['mean'], r)
    d['prefix'] = PREFIX.get((d['family'], d['len']), '')
    log = C.HOME / 'logs' / 'gen4_decisions.txt'
    log.parent.mkdir(exist_ok=True)
    with log.open('a') as fh:
        fh.write(
            f'[{time.strftime("%F %T")}] screen: family {d["family"]}, len_attn {int(d["len"])}, prefix {d["prefix"] or "-"}\n'
        )
        for w in d['why']:
            fh.write(f'    {w}\n')
    return d


def report() -> list[str]:
    rows = [f'{"tag":<16} {"val-A":>8} {"val-B":>8} {"mean":>8}  {"g":>8} {"rho":>6}']
    tags = MEMBERS + sorted(
        p.name[len('result_') : -len('.json')]
        for p in C.ART.glob('result_g4*.json')
        if not p.name.endswith('_raw.json') and 'smoke' not in p.name
    )
    for t in tags:
        x = read(t)
        if x is not None:
            rows.append(
                f'{t:<16} {x["A"]:8.5f} {x["B"]:8.5f} {x["mean"]:8.5f}  {x["g"] if x["g"] is not None else float("nan"):+8.5f} '
                f'{x["rho"] if x["rho"] is not None else float("nan"):6.4f}'
            )
    return rows


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['screen']:
        d = screen()
        print(f'FAMILY={d["family"]} LEN={int(d["len"])} PREFIX={d["prefix"]}')
        for w in d['why']:
            print(f'# {w}')
        return 0
    if argv[:1] == ['report']:
        print('\n'.join(report()))
        return 0
    if argv[:1] == ['teacher-args']:
        names = list(TEACHERS)
        first = names[0]
        out = [first] + MEMBERS + ['--weights', ','.join(str(w) for w in TEACHERS[first])]
        for n in names[1:]:
            out += ['--also', f'{n}=' + ','.join(str(w) for w in TEACHERS[n])]
        print(' '.join(out))
        return 0
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main())
