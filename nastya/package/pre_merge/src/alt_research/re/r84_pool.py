import os
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from complement_check import load_val, per_feed_ndcg, zfeed, feed_spearman

H = Path(os.environ.get('WORK_ROOT', '.'))
W6 = ROOT / 'r6_prelim_work'
REG = {'fresh': 'val', 'k4': 'val_k4', 'k7': 'val_k7', 'test': 'test'}
BASE = {
    'b96': str(ROOT / 'interface/base96_{}.parquet'),
    'lay': str(ROOT / 'deliveries/f5t2/f5t2_{}.parquet'),
    'e10j': str(H / 'e10_results/x/e5j_e10_s80_{}.parquet'),
    'e11j': str(H / 'e11_results/x/e5j_e11_s82_{}.parquet'),
}
MEM = {
    'r1j': 'run_r1_joint_s82/out/r1_joint_s82_{}.parquet',
    'r1x': 'run_r1_xdec_s82/out/r1_xdec_s82_{}.parquet',
    'r3': 'run_r3_debiased_s82/out/r3_debiased_s82_{}.parquet',
    'r2f': 'run_r2_cf_full_s82/out/r2_cf_full_s82_{}.parquet',
    'r2p': 'run_r2_cf_primary_s91/out/r2_cf_primary_s91_{}.parquet',
    'xv2': 'run_xdec_v2_s82/out/xdec_v2_s82_{}.parquet',
    'hstu': 'run_hstu_rf_s82/out/hstu_rf_s82_{}.parquet',
}

POOLS = {
    'r1x': ['r1x'],
    'r3': ['r3'],
    'xv2': ['xv2'],
    'hstu': ['hstu'],
    'r2f': ['r2f'],
    'r2p': ['r2p'],
    'r1x+r3': ['r1x', 'r3'],
    'r1x+r3+hstu': ['r1x', 'r3', 'hstu'],
    'nn4': ['r1x', 'r3', 'xv2', 'hstu'],
    'nn3_noxv2': ['r1x', 'r3', 'hstu'],
    'cf2': ['r2f', 'r2p'],
    'all6': ['r1x', 'r3', 'xv2', 'hstu', 'r2f', 'r2p'],
    'all6_noxv2': ['r1x', 'r3', 'hstu', 'r2f', 'r2p'],
    'hstu+cf2': ['hstu', 'r2f', 'r2p'],
}
REP = {
    'r1j+r1x': ['r1j', 'r1x'],
    'r1j+r1x+r3': ['r1j', 'r1x', 'r3'],
    'r1j+nn3': ['r1j', 'r1x', 'r3', 'hstu'],
    'r1j+all6_noxv2': ['r1j', 'r1x', 'r3', 'hstu', 'r2f', 'r2p'],
}
WGRID = [0.03, 0.05, 0.08, 0.12, 0.16, 0.2, 0.25]
SEG_W = {'short': 0.0, 'mid': 0.12, 'long': 0.06, 'anonH0': 0.22}


def read(p, name):
    return pl.read_parquet(p).select(
        pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col('score').cast(pl.Float64).alias(name)
    )


def load_test_meta():
    v = (
        pl.scan_parquet(str(ROOT / 'data/test/impressions/*.parquet'))
        .select(
            'feed_id',
            'user_id',
            'item_id',
            pl.col('history__item_id').list.len().alias('H'),
            pl.col('item_id').list.len().alias('M'),
        )
        .collect()
    )
    f = v.select(pl.col('feed_id').cast(pl.Int64), 'user_id', 'H', 'M').sort('feed_id')
    e = (
        v.select('feed_id', 'item_id')
        .explode('item_id')
        .with_columns(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64))
    )
    return e.sort('feed_id'), f


def attach(e, part_regs):
    """left-join every source/regime onto the row frame e; assert full coverage."""
    d = e.with_row_index('r')
    for name, path in part_regs:
        x = read(path, name)
        assert x.select(pl.struct('feed_id', 'item_id').is_duplicated().any()).item() is False, f'dup keys in {path}'
        d = d.join(x, on=['feed_id', 'item_id'], how='left')
        n = d[name].null_count()
        assert n == 0, f'{path}: {n} rows missing'
    return d.sort('r')


def seg_vec(M, H, uid):
    w = np.where(M <= 40, SEG_W['short'], np.where(M <= 120, SEG_W['mid'], SEG_W['long']))
    return np.where((uid == 0) | (H == 0), SEG_W['anonH0'], w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', default='')
    a = ap.parse_args()
    t0 = time.time()
    e, f = load_val()
    assert e.select(pl.struct('feed_id', 'item_id').is_duplicated().any()).item() is False
    fid = f['feed_id'].to_numpy()
    code = np.searchsorted(fid, e['feed_id'].to_numpy())
    tgt = e['target'].to_numpy()
    keep = f['keep'].to_numpy()
    ukey = f['ukey'].to_numpy()
    Mf, Hf, Uf = f['M'].to_numpy(), f['H'].to_numpy(), f['user_id'].to_numpy()
    Mr, Hr, Ur = Mf[code], Hf[code], Uf[code]
    print(f'val rows {len(e)} feeds {len(fid)} scored {keep.sum()} ({time.time() - t0:.0f}s)', flush=True)

    srcs = [(f'{c}_{r}', p.format(s)) for c, p in BASE.items() for r, s in REG.items() if r != 'test']
    srcs += [(f'{m}_{r}', str(W6 / p.format(s))) for m, p in MEM.items() for r, s in REG.items() if r != 'test']
    d = attach(e.select('feed_id', 'item_id'), srcs)
    print(f'val sources joined ({time.time() - t0:.0f}s)', flush=True)

    def Z(col):
        return zfeed(code, d[col].to_numpy())

    def alt10(r, cd=code, dd=None, M=Mr):
        dd = d if dd is None else dd
        z = lambda c: zfeed(cd, dd[c].to_numpy())
        return (
            z(f'b96_{r}')
            + 0.3 * np.maximum(dd[f'lay_{r}'].to_numpy(), 0)
            + 0.05 * z(f'e10j_{r}')
            + 0.2 * (M > 120) * z(f'e11j_{r}')
        )

    segr = seg_vec(Mr, Hr, Ur)
    short_r = (Mr > 40).astype(float)
    nd = lambda s: per_feed_ndcg(code, tgt, s)
    regs = ['fresh', 'k4', 'k7']
    A10 = {r: alt10(r) for r in regs}
    F4 = {r: A10[r] + segr * Z(f'r1j_{r}') for r in regs}
    nA10 = {r: nd(A10[r]) for r in regs}
    nF4 = {r: nd(F4[r]) for r in regs}
    rep = {
        'alt10': {r: round(float(nA10[r][keep].mean()), 6) for r in regs},
        'final4': {r: round(float(nF4[r][keep].mean()), 6) for r in regs},
    }
    print('alt10 ', rep['alt10'], '\nfinal4', rep['final4'], flush=True)

    singles = {}
    for m in MEM:
        singles[m] = {r: round(float(nd(d[f'{m}_{r}'].to_numpy())[keep].mean()), 6) for r in regs}
        sub = keep[code]
        singles[m]['corr_final4'] = round(
            feed_spearman(code[sub], d[f'{m}_fresh'].to_numpy()[sub], F4['fresh'][sub]), 4
        )
        print(f'{m:5s}', singles[m], flush=True)
    rep['singles'] = singles

    uk = np.unique(ukey[keep])
    halves = []
    for sd in (0, 1, 2):
        side = np.random.default_rng(100 + sd).random(len(uk)) < 0.5
        s_f = np.isin(ukey, uk[side])
        halves += [(keep & s_f, keep & ~s_f), (keep & ~s_f, keep & s_f)]

    zm = {r: {m: Z(f'{m}_{r}') for m in MEM} for r in regs}

    def poolz(names, r):
        return zfeed(code, np.mean([zm[r][m] for m in names], axis=0))

    D = {}
    for pn, names in POOLS.items():
        PZ = {r: poolz(names, r) for r in regs}
        for w in WGRID:
            D[f'add|{pn}|flat|{w}'] = {r: nd(F4[r] + w * PZ[r]) - nF4[r] for r in regs}
            D[f'add|{pn}|noshort|{w}'] = {r: nd(F4[r] + w * short_r * PZ[r]) - nF4[r] for r in regs}
        print(f'  pool {pn} ({time.time() - t0:.0f}s)', flush=True)

    for pn, names in REP.items():
        PZ = {r: poolz(names, r) for r in regs}
        for k in (0.75, 1.0, 1.25, 1.5):
            D[f'rep|{pn}|seg|{k}'] = {r: nd(A10[r] + k * segr * PZ[r]) - nF4[r] for r in regs}
    print(f'{len(D)} candidates, ndcg done ({time.time() - t0:.0f}s)', flush=True)
    names = list(D)
    obj = lambda nm, msk: 0.3 * D[nm]['k4'][msk].mean() + 0.7 * D[nm]['k7'][msk].mean()

    reads = []
    for fit, ev in halves:
        best = max(names, key=lambda nm: obj(nm, fit))
        reads.append({'pick': best, **{r: float(D[best][r][ev].mean()) for r in regs}})
    hon = {r: float(np.mean([x[r] for x in reads])) for r in regs}
    pos = {r: int(sum(x[r] > 0 for x in reads)) for r in regs}
    full_pick = max(names, key=lambda nm: obj(nm, keep))
    rep['honest'] = {'reads': reads, 'mean': {r: round(v, 6) for r, v in hon.items()}, 'pos_halves': pos}
    rep['full_pick'] = {'name': full_pick, **{r: round(float(D[full_pick][r][keep].mean()), 6) for r in regs}}

    top = sorted(names, key=lambda nm: -obj(nm, keep))[:15]
    rep['top15_insample'] = [
        {
            'name': nm,
            **{r: round(float(D[nm][r][keep].mean()), 6) for r in regs},
            'k4_pos': int(sum(D[nm]['k4'][ev].mean() > 0 for _, ev in halves)),
            'k7_pos': int(sum(D[nm]['k7'][ev].mean() > 0 for _, ev in halves)),
        }
        for nm in top
    ]
    passed = hon['k4'] > 1e-4 and hon['k7'] > 1e-4 and pos['k4'] >= 4 and pos['k7'] >= 4
    rep['rule_passed'] = passed

    day = f['day'].to_numpy()
    rep['full_pick_by_day'] = {
        int(dy): {r: round(float(D[full_pick][r][keep & (day == dy)].mean()), 6) for r in ('k4', 'k7')}
        for dy in np.unique(day[keep])
    }
    print(
        json.dumps({k: rep[k] for k in ('honest', 'full_pick', 'rule_passed', 'full_pick_by_day')}, indent=1),
        flush=True,
    )
    for x in rep['top15_insample']:
        print(x)
    out = ROOT / 're/r84_report.json'
    out.write_text(json.dumps(rep, indent=1))

    et, ft = load_test_meta()
    ctest = np.searchsorted(ft['feed_id'].to_numpy(), et['feed_id'].to_numpy())
    Mt, Ht, Utt = ft['M'].to_numpy()[ctest], ft['H'].to_numpy()[ctest], ft['user_id'].to_numpy()[ctest]
    tsrc = [(f'{c}_test', p.format('test')) for c, p in BASE.items()] + [
        (f'{m}_test', str(W6 / p.format('test'))) for m, p in MEM.items()
    ]
    dt = attach(et, tsrc)
    zt = lambda c: zfeed(ctest, dt[c].to_numpy())
    A10t = alt10('test', ctest, dt, Mt)
    segt = seg_vec(Mt, Ht, Utt)
    F4t = A10t + segt * zt('r1j_test')
    f4file = read(W6 / 'submissions/final4_alt10_r1_verified.parquet', 'f4')
    chk = et.with_columns(pl.Series('mine', F4t)).join(f4file, on=['feed_id', 'item_id'], how='left')
    assert chk['f4'].null_count() == 0
    sp = feed_spearman(ctest, chk['mine'].to_numpy(), chk['f4'].to_numpy())
    print(f'rebuilt final4 vs file (test): mean within-feed Spearman {sp:.6f}', flush=True)
    rep['final4_rebuild_spearman'] = sp
    out.write_text(json.dumps(rep, indent=1))
    if a.build:
        kind, pn, shape, w = full_pick.split('|') if a.build != 'final4_clean' else ('f4', '', '', '0')
        assert passed or kind == 'f4', 'rule not passed - nothing is built'
        w = float(w)
        if kind == 'f4':
            S = F4t
        elif kind == 'add':
            P = zfeed(ctest, np.mean([zt(f'{m}_test') for m in POOLS[pn]], axis=0))
            S = F4t + w * (1.0 if shape == 'flat' else (Mt > 40)) * P
        else:
            P = zfeed(ctest, np.mean([zt(f'{m}_test') for m in REP[pn]], axis=0))
            S = A10t + w * segt * P
        sub = et.with_columns(pl.Series('score', S.astype(np.float32)))
        n_ties = sub.group_by('feed_id', 'score').len().filter(pl.col('len') > 1).height
        samp = pl.read_parquet(W6 / 'sample_submission.parquet').select('feed_id', 'item_id')
        sub = (
            samp.with_columns(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64))
            .join(sub, on=['feed_id', 'item_id'], how='left')
            .select(
                pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').cast(pl.Float32)
            )
        )
        assert sub.height == samp.height and sub['score'].null_count() == 0
        assert (sub['feed_id'] == samp['feed_id']).all() and (sub['item_id'] == samp['item_id']).all()
        p = ROOT / f'submissions/{a.build}.parquet'
        sub.write_parquet(p)
        spf = feed_spearman(
            np.searchsorted(ft['feed_id'].to_numpy(), sub['feed_id'].to_numpy().astype(np.int64)),
            sub['score'].to_numpy().astype(np.float64),
            samp.with_columns(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64))
            .join(f4file, on=['feed_id', 'item_id'], how='left')['f4']
            .to_numpy(),
        )
        print(f'new file vs final4 (test): mean within-feed Spearman {spf:.5f}')
        print(
            f'built {p}: {sub.height} rows, {sub["feed_id"].n_unique()} feeds, float32 tie groups {n_ties}, form {full_pick}'
        )
    print(f'done ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
