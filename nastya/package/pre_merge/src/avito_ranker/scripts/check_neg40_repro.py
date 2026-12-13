import argparse
import json
import sys
from pathlib import Path

STORES = {
    'feeds_train': {
        'feeds': 3151208,
        'rows': 99521895,
        'features': 72,
        'positives_per_feed': 1.7285028471621042,
        'embeddings': 24724881,
    },
    'feeds_val': {
        'feeds': 14423,
        'rows': 1389971,
        'features': 72,
        'positives_per_feed': 1.5241627955349095,
        'embeddings': 1239206,
    },
    'feeds_test': {'feeds': 28595, 'rows': 2904806, 'features': 72, 'positives_per_feed': 0.0, 'embeddings': 2381331},
    'hist_train': {
        'rows': 3151208,
        'max_len': 64,
        'mean_length': 59.424568927217756,
        'embeddings': 37907211,
        'candidates': 0,
    },
    'hist_val': {
        'rows': 14423,
        'max_len': 64,
        'mean_length': 59.247867988629274,
        'embeddings': 553675,
        'candidates': 0,
    },
    'hist_test': {
        'rows': 28595,
        'max_len': 64,
        'mean_length': 59.62077286238853,
        'embeddings': 1065044,
        'candidates': 0,
    },
}
MEMBERS = {
    'NN_BNEG40_ep4_b_hist_ple_tower_pd0.3_aux0.5_s0': 'd597902fd46e694ab1e9a12769c89e3c37057cec',
    'NN_BNEG40_ep4_b_hist_ple_tower_pd0.3_aux0.5_wa_s1': '53ec0965dfa65130ed3212681d99201c286cbb3a',
    'NN_BNEG40_ep4_b_hist_ple_tower_pd0.3_aux0.5_wa_s2': '85db4890ebed0490dc7719a514a6312e8d3b942f',
    'NN_BNEG40_ep6_b_hist_ple_tower_pd0.3_aux0.5_wa_s0': 'dccf2ac61260663dceecec765502b48d6963b73f',
    'NN_BNEG40_ep4_b_hist_tower_pd0.3_aux0.5_wa_s0': 'e134b174ac8493f9f1311f1d2398f41065e02c5c',
    'NN_BNEG40_ep4_b_hist_tower_pd0.3_aux0.5_wa_s1': '29453e7430ed1e11b836cb94065a4a2b2d1732f5',
}


def check_stores(out: Path) -> bool:
    ok = True
    for name, want in STORES.items():
        path = out / f'{name}.json'
        if not path.exists():
            print(f'  {name}: no {path.name}')
            ok = False
            continue
        got = json.loads(path.read_text())
        bad = {
            k: (got.get(k), v)
            for k, v in want.items()
            if not (isinstance(v, float) and isinstance(got.get(k), (int, float)) and abs(got[k] - v) <= 1e-9)
            and got.get(k) != v
        }
        print(
            f'  {name}: {"OK" if not bad else "DIFFERS " + ", ".join(f"{k} {a} (A100 {b})" for k, (a, b) in bad.items())}'
        )
        ok &= not bad
    return ok


def check_teacher(out: Path) -> bool:
    import numpy as np
    import polars as pl

    meta = json.loads((out / 'teacher_n22rel_val.json').read_text())
    got = {Path(m['checkpoint']).stem: m['sha1'] for m in meta['members']}
    members_ok = got == MEMBERS
    print(f'  members: {"the six №22 checkpoints (sha1 match)" if members_ok else f"DIFFER: {got}"}')
    new, old = (
        pl.read_parquet(out / 'teacher_n22rel_val.parquet'),
        pl.read_parquet(out / 'teacher_n22rel_val_a100.parquet'),
    )
    j = new.join(old, on=['feed_id', 'item_id'], how='inner', suffix='_a100')
    if not (j.height == new.height == old.height):
        print(f'  rows: rebuilt {new.height}, A100 {old.height}, matched {j.height} - DIFFER')
        return False
    a, b = j['score'].to_numpy().astype(np.float64), j['score_a100'].to_numpy().astype(np.float64)
    d = np.abs(a - b)
    corr = float(np.corrcoef(a, b)[0, 1])
    print(
        f'  log p on val ({j.height:,} rows): corr {corr:.6f}, mean |diff| {d.mean():.5f}, 99.9% {np.quantile(d, 0.999):.4f}, max {d.max():.4f}'
    )
    return members_ok and corr >= 0.999


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['stores', 'teacher'])
    ap.add_argument('--out', default='artifacts_nn_full_neg40')
    args = ap.parse_args()
    print(f'repro {args.mode} vs the A100 build of 2026-11-01:')
    ok = check_stores(Path(args.out)) if args.mode == 'stores' else check_teacher(Path(args.out))
    print(f'repro {args.mode}: {"REPRODUCED" if ok else "NOT REPRODUCED - stop and compare the build logs"}')
    sys.exit(0 if ok else 1)
