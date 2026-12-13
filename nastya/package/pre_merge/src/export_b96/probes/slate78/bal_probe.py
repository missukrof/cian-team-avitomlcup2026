from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, __file__.rsplit('/', 1)[0])
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from base import DATA, KEY, ROOT, scores
from submission_sweep import Region, join_required_scores
from priv_judge import PUB_END, weights as comp_weights

spec = importlib.util.spec_from_file_location('pf', Path(__file__).with_name('p5fam_probe.py'))
pf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pf)
fs, s84, cm = pf.fs, pf.s84, pf.cm
NAMES = pf.NAMES
AGED_E4 = {
    'pub': ROOT / 'a100_goal_2026-11-19/a100_rest/pop6_age/e4_s17_val_k4.parquet',
    'priv': ROOT / 'a100_goal_2026-11-19/a100_rest/pop6_age/e4_s17_val_k7.parquet',
}
SUFFIX = {'pub': 'val_k4', 'priv': 'val_k7'}
DEFAULT_R = {
    'ageb': 'a100_day_2026-11-21/age/e4_stats_calibrated_age_b_s25',
    'mw': 'a100_day_2026-11-21/mw/e4_stats_calibrated_mw_s33',
}
BASE_FAM = copy.deepcopy(pf.BASE_FAM)
OUT_JSON = Path(__file__).with_name(f'bal_probe_{date.today()}.json')


def variants(R):
    r = list(R)
    no_e4 = {f: [m for m in BASE_FAM[f] if m != 'e4'] for f in ('f3', 'f6')}
    return {
        'base': BASE_FAM,
        'add': {**BASE_FAM, **{f: BASE_FAM[f] + r for f in ('f3', 'f6', 'fb')}},
        'rep': {**BASE_FAM, 'f3': no_e4['f3'] + r, 'f6': no_e4['f6'] + r, 'fb': BASE_FAM['fb'] + r},
        'amp': {**BASE_FAM, 'f3': r, 'f6': r, 'fb': r},
    }


def load_variant(split, fam, R):
    saved = dict(fs.MEMBERS)
    fs.MEMBERS.update(R)
    fs.FAMILIES.clear()
    fs.FAMILIES.update(fam)
    try:
        d = pf.add_cols(s84.load(split))
    finally:
        fs.FAMILIES.clear()
        fs.FAMILIES.update(BASE_FAM)
        fs.MEMBERS.clear()
        fs.MEMBERS.update(saved)
    if split == 'test':
        d = join_required_scores(d, scores(s84.FILE84.resolve(), 'score', 'f84'), 'f84')
        d = join_required_scores(d, scores(s84.FILE83.resolve(), 'score', 'f83'), 'f83')
        d = join_required_scores(d, scores(pf.FILE86.resolve(), 'score', 'f86'), 'f86')
    return d.sort(KEY)


def derive(d, fam):
    return d.with_columns([e.alias(c) for c, e in family_exprs(fam).items()])


def family_exprs(fam):
    famz = {f: sum(fs.zc(m) for m in ms) / len(ms) for f, ms in fam.items()}
    ex = {f'{f}_jx{w}': (((1 - w) * famz[f] + w * fs.zc('jx')) if w else famz[f]) for f in fam for w in fs.JXW}
    ex['f3_jx0.5'] = 0.5 * famz['f3'] + 0.5 * fs.zc('jx')
    for f in ('f3', 'f6'):
        ex[f'{f}_jx0.15'] = 0.85 * famz[f] + 0.15 * fs.zc('jx')
    return ex


def age(d, regime, R, fam):
    paths = {'e4': AGED_E4[regime], **{n: ROOT / f'{stem}_{SUFFIX[regime]}.parquet' for n, stem in R.items()}}
    for c, p in paths.items():
        if not p.is_file():
            raise FileNotFoundError(f'{c}: no aged file {p}')
        d = d.drop(c).join(scores(p, 'score', c), on=KEY, how='left', validate='1:1')
        if d[c].null_count():
            raise ValueError(f'{c}: aged file misses {d[c].null_count()} rows')
    return derive(d, fam).sort(KEY)


def frame(fam, R, regime):
    d = load_variant('val', fam, R)
    return d if regime == 'fresh' else age(d, regime, R, fam)


def per_feed(d):
    regions = {n: Region(d, n) for n in NAMES}
    out = {}
    for n, r in regions.items():
        r84 = s84.base_rank(r, n, 'val')
        out[n] = fs.ndcg(r, -pf.form86(r, n, 'val', r84).astype(float))
    meta = {n: (r.id[r.start], r.keep, r.late) for n, r in regions.items()}
    return out, meta


def wmean(g, w):
    m = (g * w).sum() / w.sum()
    se = np.sqrt((w**2 * (g - m) ** 2).sum()) / w.sum()
    return float(m), float(se)


def judge(R):
    V = variants(R)
    W = comp_weights().select('feed_id', 'w_pub', 'w_priv')
    res, meta0 = {}, None
    for v, fam in V.items():
        Rv = {} if v == 'base' else R
        base_frame = load_variant('val', fam, Rv)
        for regime in ('fresh', 'pub', 'priv'):
            d = base_frame if regime == 'fresh' else age(base_frame, regime, Rv, fam)
            res[v, regime], meta = per_feed(d)
            if meta0 is None:
                meta0 = meta
            assert all(np.array_equal(meta0[n][0], meta[n][0]) for n in NAMES), 'feed order differs'
            del d
        del base_frame
    fid = np.concatenate([meta0[n][0] for n in NAMES])
    keep = np.concatenate([meta0[n][1] for n in NAMES])
    late = np.concatenate([meta0[n][2] for n in NAMES])
    wv = pl.DataFrame({'feed_id': fid}).join(W, on='feed_id', how='left').fill_null(1.0)
    wcol = {'fresh': np.ones(len(fid)), 'pub': wv['w_pub'].to_numpy(), 'priv': wv['w_priv'].to_numpy()}
    halves = [(cm.salt_half(fid, s), side) for s in (1, 2, 3) for side in (True, False)]
    base_val = {rg: wmean(np.concatenate([res['base', rg][n] for n in NAMES])[keep], wcol[rg][keep])[0] for rg in wcol}
    print(
        f'#86 form on val: fresh {base_val["fresh"]:.6f} | pub-like (k4, w) {base_val["pub"]:.6f} | priv-like (k7, w) {base_val["priv"]:.6f}'
    )
    out = {'robust': {k: str(v) for k, v in R.items()}, 'base': base_val, 'variants': {}}
    G = {}
    for v in ('add', 'rep', 'amp'):
        row = {}
        for rg in ('fresh', 'pub', 'priv'):
            g = np.concatenate([res[v, rg][n] - res['base', rg][n] for n in NAMES])
            G[v, rg] = g
            m, se = wmean(g[keep], wcol[rg][keep])
            a = wmean(g[keep & ~late], wcol[rg][keep & ~late])[0]
            b = wmean(g[keep & late], wcol[rg][keep & late])[0]
            hs = [wmean(g[keep & (h == side)], wcol[rg][keep & (h == side)])[0] for h, side in halves]
            row[rg] = {'mean': m, 'se': se, 'A': a, 'B': b, 'halves': hs}
        row['J'] = 0.3 * row['pub']['mean'] + 0.7 * row['priv']['mean']
        out['variants'][v] = row
        print(
            f'{v:4s} - #86: fresh {row["fresh"]["mean"]:+.6f} ± {row["fresh"]["se"]:.6f} (A {row["fresh"]["A"]:+.6f} / B {row["fresh"]["B"]:+.6f}) | '
            f'pub-like {row["pub"]["mean"]:+.6f} ± {row["pub"]["se"]:.6f} (A {row["pub"]["A"]:+.6f} / B {row["pub"]["B"]:+.6f}) | '
            f'priv-like {row["priv"]["mean"]:+.6f} ± {row["priv"]["se"]:.6f} (A {row["priv"]["A"]:+.6f} / B {row["priv"]["B"]:+.6f}) | J {row["J"]:+.6f}'
        )

    def jh(v, mask):
        return (
            0.3 * wmean(G[v, 'pub'][mask], wcol['pub'][mask])[0]
            + 0.7 * wmean(G[v, 'priv'][mask], wcol['priv'][mask])[0]
        )

    honest = []
    for h, side in halves:
        pick = max(('add', 'rep'), key=lambda v: jh(v, keep & (h == side)))
        honest.append((pick, jh(pick, keep & (h != side))))
    pick = max(('add', 'rep'), key=lambda v: out['variants'][v]['J'])
    hj = [x for _, x in honest]
    out['z3'] = {
        'pick': pick,
        'honest_J': hj,
        'honest_mean': float(np.mean(hj)),
        'honest_pos': int(sum(x > 0 for x in hj)),
        'honest_picks': [p for p, _ in honest],
    }
    amp = out['variants']['amp']
    out['z1'] = {
        'pred_pub_raw': amp['pub']['mean'],
        'pred_pub_x0.5': 0.5 * amp['pub']['mean'],
        'pred_priv_raw': amp['priv']['mean'],
        'informative': amp['pub']['mean'] >= 0.0012,
    }
    out['z2'] = {
        'pred_pub_raw_late_feeds': amp['pub']['B'],
        'note': 'day B of val stands in for the late half of Public; '
        'Public delta of the file = this x the share of Public feeds changed (printed by --build)',
    }
    print(
        f'Z1 (amp) prediction: Public-like {out["z1"]["pred_pub_raw"]:+.6f} raw / {out["z1"]["pred_pub_x0.5"]:+.6f} x0.5; '
        f'Private-like {out["z1"]["pred_priv_raw"]:+.6f}; informative (>= +0.0012): {out["z1"]["informative"]}'
    )
    print(
        f'Z3 pick {pick}: honest J {out["z3"]["honest_mean"]:+.6f} ({out["z3"]["honest_pos"]}/6 > 0; picks {out["z3"]["honest_picks"]})'
    )
    OUT_JSON.write_text(json.dumps(out, indent=1))
    print(f'-> {OUT_JSON.name} (predictions are written BEFORE any probe is sent)')
    return out


def selfcheck(R):
    for v, fam in variants(R).items():
        d = load_variant('val', fam, {} if v == 'base' else R)
        cols = list(family_exprs(fam))
        e = derive(d.drop(cols), fam)
        worst = max(float((e[c] - d[c]).abs().max()) for c in cols)
        print(f'derive {v}: max |diff| over {len(cols)} family columns {worst:.2e}')
        assert worst < 1e-9, v
        del d, e
    if hashlib.sha256(pf.FILE86.read_bytes()).hexdigest() != pf.SHA86:
        raise SystemExit('#86 file sha mismatch')
    d = load_variant('test', BASE_FAM, {})
    for n in NAMES:
        r = Region(d, n)
        rk = pf.form86(r, n, 'test', r.ranks(r.rows['f84'].to_numpy()))
        if not np.array_equal(rk, r.ranks(r.rows['f86'].to_numpy())):
            raise SystemExit(f'self-check failed in {n}: the frozen recipe does not reproduce #86')
    for n, stem in R.items():
        for suf in ('val', 'val_k4', 'val_k7', 'test'):
            p = ROOT / f'{stem}_{suf}.parquet'
            assert p.is_file(), p
    print(
        'self-check OK: derive() exact, the #86 recipe reproduces the #86 file on test, every robust member has val / k4 / k7 / test'
    )


def test_feed_times():
    fs_ = sorted((DATA / 'test' / 'impressions').glob('*.parquet'))
    t = (
        pl.scan_parquet(fs_)
        .select(pl.col('feed_id').cast(pl.Int64), pl.col('timestamp').cast(pl.Int64))
        .unique('feed_id')
        .collect()
    )
    pub = t.filter(pl.col('timestamp') <= PUB_END)
    med = float(pub['timestamp'].median())
    return t.with_columns(
        (pl.col('timestamp') <= PUB_END).alias('pub'),
        ((pl.col('timestamp') <= PUB_END) & (pl.col('timestamp') > med)).alias('late_pub'),
    )


def build(R, which, pick):
    if hashlib.sha256(pf.FILE86.read_bytes()).hexdigest() != pf.SHA86:
        raise SystemExit('#86 file sha mismatch')
    V = variants(R)
    target = pl.read_parquet(DATA / 'sample_submission.parquet').select(KEY).with_columns(pl.col(KEY).cast(pl.Int64))
    times = test_feed_times()
    need = {'z1': 'amp', 'z2': 'amp', 'z3': pick}
    tag = date.today().isoformat().replace('-', '_')
    ranks = {}
    for v in sorted({need[w] for w in which}):
        d = load_variant('test', V[v], R)
        ranks[v] = {}
        for n in NAMES:
            r = Region(d, n)
            r84 = r.ranks(r.rows['f84'].to_numpy())
            ranks[v][n] = (pf.form86(r, n, 'test', r84), r84, r.ranks(r.rows['f86'].to_numpy()), r)
        del d
    late = set(times.filter('late_pub')['feed_id'].to_list())
    pubset = set(times.filter('pub')['feed_id'].to_list())
    for w in which:
        v = need[w]
        parts, top1, changed, ch_pub, ch_late = [], 0, 0, 0, 0
        for n, (rank, r84, r86, r) in ranks[v].items():
            if w == 'z2':
                mask = np.isin(r.id, np.fromiter(late, np.int64))
                rank = np.where(mask, rank, r86)
            top1 += int((r.order(-rank.astype(float))[r.start] != r.order(-r84.astype(float))[r.start]).sum())
            moved = np.add.reduceat((rank != r86).astype(int), r.start) > 0
            ids = r.id[r.start]
            changed += int(moved.sum())
            ch_pub += int(sum(moved[i] for i in range(len(ids)) if ids[i] in pubset))
            ch_late += int(sum(moved[i] for i in range(len(ids)) if ids[i] in late))
            parts.append(r.rows.select(KEY).with_columns(pl.Series('score', -rank.astype(np.float32))))
        if top1:
            raise SystemExit(f'{w}: first place of #84 changed in {top1} feeds')
        name = {
            'z1': f'cand_bal_z1_amp_{tag}',
            'z2': f'cand_bal_z2_amp_latepub_{tag}',
            'z3': f'cand_bal_z3_{pick}_{tag}',
        }[w]
        out = ROOT / f'submissions/{name}.parquet'
        if out.exists():
            raise FileExistsError(out)
        sub = target.join(pl.concat(parts), on=KEY, how='left', validate='1:1')
        assert sub['score'].null_count() == 0 and sub.height == target.height
        tmp = out.with_suffix('.tmp')
        sub.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), 'score').write_parquet(tmp)
        tmp.rename(out)
        print(
            f'{w} ({v}): feeds changed vs #86 {changed} (Public {ch_pub} of {len(pubset)}, late Public {ch_late} of {len(late)}); '
            f'first place = #84 everywhere -> {out.name} sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}'
        )


def parse_robust(items):
    if not items:
        return dict(DEFAULT_R)
    R = {}
    for it in items:
        name, stem = it.split('=', 1)
        R[name] = stem
    return R


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--robust', action='append', help='name=stem (repeat); default: E4-AGE B and MW-0')
    ap.add_argument('--selfcheck', action='store_true')
    ap.add_argument('--judge', action='store_true')
    ap.add_argument('--build', default='', help='comma list of z1, z2, z3 (after --judge)')
    ap.add_argument(
        '--pick', choices=('add', 'rep'), default=None, help="Z3 variant; default = the judge's pick from the JSON"
    )
    a = ap.parse_args()
    R = parse_robust(a.robust)
    if a.selfcheck:
        selfcheck(R)
    if a.judge:
        judge(R)
    if a.build:
        pick = a.pick or json.loads(OUT_JSON.read_text())['z3']['pick']
        build(R, [w.strip() for w in a.build.split(',') if w.strip()], pick)
