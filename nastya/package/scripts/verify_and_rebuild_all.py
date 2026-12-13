#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg-root', default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument(
        '--artifacts-root', default=os.environ.get('ARTIFACTS_ROOT') or str(Path(__file__).resolve().parents[3] / '..')
    )
    ap.add_argument('--check-only', action='store_true')
    a = ap.parse_args()
    pkg = Path(a.pkg_root).resolve()
    art = (Path(a.artifacts_root) / 'nastya/package').resolve()
    bad = 0

    print('=== [1] weights/WEIGHTS_INVENTORY.csv ===')
    inv = pkg / 'weights/WEIGHTS_INVENTORY.csv'
    n = 0
    with inv.open(encoding='utf-8') as fh:
        for row in csv.DictReader(fh):
            if not row['weight_status'].startswith('PRESENT'):
                continue
            p = art / row['weight_path']
            if not p.is_file():
                print(f'  MISSING {row["weight_path"]}')
                bad += 1
                continue
            got = md5_file(p)
            if got != row['weight_md5']:
                print(f'  MD5 MISMATCH {row["weight_path"]}: {got} != {row["weight_md5"]}')
                bad += 1
            n += 1
    print(f'  checked {n} PRESENT weight files, problems: {bad}')

    print('=== [2] STACK_MANIFEST.json ===')
    man = json.loads((pkg / 'STACK_MANIFEST.json').read_text(encoding='utf-8'))
    m = 0
    for section in ('full_solo_submissions', 'team_delivery', 'key_blocks'):
        for rel, meta in man.get(section, {}).items():
            p = art / rel
            if not p.is_file():
                print(f'  MISSING {rel}')
                bad += 1
                continue
            got = md5_file(p)
            if got != meta['md5']:
                print(f'  MD5 MISMATCH {rel}: {got} != {meta["md5"]}')
                bad += 1
            m += 1
    print(f'  checked {m} manifest files, problems so far: {bad}')

    print('=== [3] member scores read by the stacker ===')
    scores = art / 'pre_merge/best-solution/inputs/scores'
    members = [
        'b96parts',
        'f5t2',
        'e10j80',
        'e11j82',
        'ln_all6',
        'e5_ns_T1',
        'r1_joint_s82',
        'r1_xdec_s82',
        'r2_cf_full_s82',
        'r3_debiased_s82',
        'joint_v2_s82',
        'joint_v2_s83',
        'xdec_v2_s82',
        'hstu_rf_s82',
        'hstu_rf_s83',
    ]
    k = 0
    for mname in members:
        for suf in ('val', 'val_k4', 'val_k7', 'test'):
            p = scores / mname / f'{mname}_{suf}.parquet'
            if not p.is_file():
                print(f'  MISSING {p.relative_to(art)}')
                bad += 1
            else:
                k += 1
    print(f'  present {k} score files')
    print('MANIFEST_PASS' if bad == 0 else f'MANIFEST_FAIL problems={bad}')
    return 0 if bad == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
