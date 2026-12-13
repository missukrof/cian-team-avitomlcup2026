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
import torch

SL = Path(__file__).resolve().parents[1] / 'slate78'
sys.path.insert(0, str(SL))
spec = importlib.util.spec_from_file_location('probe_design', SL / 'probe_design.py')
pd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pd)
from base import DATA, KEY, ROOT, scores
from submission_sweep import Region, join_required_scores

l4, l3, bal, fs = pd.l4, pd.l3, pd.bal, pd.fs
NAMES, REGIMES = pd.NAMES, pd.REGIMES
SUF = {'fresh': 'val', 'pub': 'val_k4', 'priv': 'val_k7'}
E7V2 = 'h100_2026-11-21/e7v2/e5_e7v2_s28'
JXP5 = 'h100_2026-11-21/jxp5/jx_joint_free_p5_s42'
FMD = ROOT / 'avito-ranker/artifacts/future_model'
Z6 = ('g1', 'e5_gate', 'e7v2', 'jxp5', 'mw', 'ageb')
Z5 = ('p5', 'g1', 'e5_gate', 'e7v2', 'jxp5')
OUT_JSON = Path(__file__).with_name(f'zf_probe_{date.today()}.json')
MAIN = ('Z6F', 'K1', 'H50')


def fm_frame(name):
    return pl.read_parquet(FMD / name).select(
        pl.col(KEY).cast(pl.Int64),
        (pl.col('adj') * pl.col('covered')).alias('fmc'),
        (pl.col('adj') * (~pl.col('covered'))).alias('fmu'),
    )


def extend(d, e7_suffix, fm_name):
    d = join_required_scores(d, scores(f'{E7V2}_{e7_suffix}.parquet', 'score', 'e7v2'), 'e7v2')
    d = join_required_scores(
        d, scores(f'{JXP5}_{"test" if e7_suffix == "test" else "val"}.parquet', 'score', 'jxp5'), 'jxp5'
    )
    d = d.join(fm_frame(fm_name), on=KEY, how='left', validate='1:1')
    if d['fmc'].null_count():
        raise ValueError('FM file misses rows')
    return d.with_columns(
        (sum(fs.zc(c) for c in Z6) / len(Z6)).alias('zm6'), (sum(fs.zc(c) for c in Z5) / len(Z5)).alias('zm5')
    ).sort(KEY)


def fit(group, off, X, y):
    g = torch.tensor(np.unique(group, return_inverse=True)[1])
    nf = int(g.max()) + 1
    o, Xt, yt = torch.tensor(off), torch.tensor(X), torch.tensor(y)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        s = o + Xt @ w
        mx = torch.zeros(nf, dtype=torch.float64).scatter_reduce(0, g, s, 'amax', include_self=False)
        lse = torch.log(torch.zeros(nf, dtype=torch.float64).index_add(0, g, torch.exp(s - mx[g]))) + mx
        loss = -(yt * (s - lse[g])).sum() / yt.sum() + 1e-3 * (w**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy()


def fm_layer(d, zcol, crossfit=True):
    fid, y = d['feed_id'].to_numpy(), d['target'].to_numpy().astype(np.float64)
    zm = d[zcol].to_numpy().astype(np.float64)
    X = np.c_[zm, d['fmc'].to_numpy(), d['fmu'].to_numpy()]
    if not crossfit:
        w = fit(fid, zm, X, y)
        return zm + X @ w, [w.tolist()]
    late = d['b'].to_numpy().astype(bool)
    out, ws = np.zeros(len(zm)), []
    for tr in (False, True):
        m = late == tr
        w = fit(fid[m], zm[m], X[m], y[m])
        ws.append(w.tolist())
        out[~m] = (zm + X @ w)[~m]
    return out, ws


def per_feed(d, col, split='val', keep1=False, mix=None):
    out, ids = [], []
    for n in NAMES:
        r = Region(d, n)
        v = r.norm(r.rows[col].to_numpy().astype(np.float64), 'z')
        if mix is not None:
            v = 0.5 * v + 0.5 * r.norm(-mix[n].astype(np.float64), 'z')
        if keep1:
            r84 = pd.s84.base_rank(r, n, split) if hasattr(pd, 's84') else bal.s84.base_rank(r, n, split)
            v = v.copy()
            v[r.order(-r84.astype(float))[r.start]] = 1e6
        out.append(fs.ndcg(r, v))
        ids.append(r.id[r.start])
    return np.concatenate(out), np.concatenate(ids)


def judge():
    J = pd.Judge()
    base = {rg: J.per_feed(rg, *pd.V['base89'])[0] for rg in REGIMES}
    print(
        '#89 form on val: '
        + ' | '.join(f'{rg} {bal.wmean(base[rg][J.keep], J.w[rg][J.keep])[0]:.6f}' for rg in REGIMES),
        flush=True,
    )
    G, levels, weights = {}, {}, {}
    for rg in REGIMES:
        d = extend(J.frames[rg], SUF[rg], 'fm_val_test.parquet')
        z6f, w6 = fm_layer(d, 'zm6')
        z5f, _ = fm_layer(d, 'zm5')
        d = d.with_columns(pl.Series('z6f', z6f), pl.Series('z5f', z5f))
        weights[rg] = w6
        fam, S, T, keep, dose, top = pd.V['base89']
        ro = l4.rank_of(pd.apply(J.frames[rg], fam, S, T, keep), 'val', dose, top)
        rank89 = {n: ro[n][0] for n in NAMES}
        V = {
            'Z6F': per_feed(d, 'z6f'),
            'Z6': per_feed(d, 'zm6'),
            'Z5F': per_feed(d, 'z5f'),
            'K1': per_feed(d, 'z6f', keep1=True),
            'H50': per_feed(d, 'z6f', mix=rank89),
        }
        for name, (nd, ids) in V.items():
            assert np.array_equal(ids, J.fid), 'feed order differs from the judge'
            G[name, rg] = nd - base[rg]
            levels[name, rg] = bal.wmean(nd[J.keep], J.w[rg][J.keep])[0]
    out = {'fm_weights': weights, 'variants': {}}
    for name in ('Z6F', 'Z6', 'Z5F', 'K1', 'H50'):
        row = {}
        for rg in REGIMES:
            g, w = G[name, rg], J.w[rg]
            mu, se = bal.wmean(g[J.keep], w[J.keep])
            halves = [bal.wmean(g[J.keep & (h == side)], w[J.keep & (h == side)])[0] for h, side in J.halves]
            row[rg] = {
                'level': levels[name, rg],
                'mean': mu,
                'se_val': se,
                'A': bal.wmean(g[J.keep & ~J.late], w[J.keep & ~J.late])[0],
                'B': bal.wmean(g[J.keep & J.late], w[J.keep & J.late])[0],
                'halves_pos': int(sum(x > 0 for x in halves)),
                'halves': halves,
            }
        se_pub = row['pub']['se_val'] * pd.SCALE
        row.update(se_public=se_pub, z_gain=row['pub']['mean'] / se_pub)
        ok = lambda r: r['mean'] > 0 and r['A'] > 0 and r['B'] > 0 and r['halves_pos'] >= 5
        row['rules'] = {
            'R1': bool(ok(row['pub'])),
            'R2': bool(ok(row['priv'])),
            'R3': bool(row['fresh']['mean'] >= -3e-4),
            'R4': bool(row['z_gain'] >= 1.0),
        }
        row['PASS'] = all(row['rules'].values())
        out['variants'][name] = row
        print(
            f'{name:4s} - #89: '
            + ' | '.join(
                f'{rg} {row[rg]["mean"]:+.6f} ± {row[rg]["se_val"]:.6f} (A {row[rg]["A"]:+.6f} / B {row[rg]["B"]:+.6f}; '
                f'{row[rg]["halves_pos"]}/6)'
                for rg in REGIMES
            )
            + f' | SE_Public {se_pub:.6f}; z {row["z_gain"]:+.2f}; '
            f'{row["rules"]} -> {"PASS" if row["PASS"] else "no"}',
            flush=True,
        )

    passed = [n for n in MAIN if out['variants'][n]['PASS']]
    pick, bo = None, None
    if passed:
        picks, reads = [], {n: [] for n in passed}
        for h, side in J.halves:
            sel, rd = J.keep & (h == side), J.keep & (h != side)
            obj = {n: min(bal.wmean(G[n, rg][sel], J.w[rg][sel])[0] for rg in ('pub', 'priv')) for n in passed}
            picks.append(max(obj, key=obj.get))
            for n in passed:
                reads[n].append(min(bal.wmean(G[n, rg][rd], J.w[rg][rd])[0] for rg in ('pub', 'priv')))
        hon = {n: float(np.mean(v)) for n, v in reads.items()}
        bo = {'picks': picks, 'honest_min': hon}
        if 'Z6F' in passed:
            pick = 'Z6F'
            for alt in ('K1', 'H50'):
                if (
                    alt in passed
                    and sum(p != 'Z6F' for p in picks) >= 4
                    and picks.count(alt) >= picks.count('Z6F')
                    and hon[alt] > hon[pick]
                ):
                    pick = alt
        else:
            pick = max(passed, key=hon.get)
        print(f'best-of on halves: picks {picks}; honest min(pub, priv) {hon}')
    out.update(passed=passed, best_of=bo, pick=pick)
    print(f'ZF-0: {"BUILD " + pick if pick else "NO FILE - #89 stays"}')
    OUT_JSON.write_text(json.dumps(out, indent=1, default=float))
    print(f'-> {OUT_JSON.name}')


def build(name):
    res = json.loads(OUT_JSON.read_text())
    if name not in res['passed']:
        raise SystemExit(f'{name} did not pass ZF-0 (passed: {res["passed"]})')
    pd.selfcheck()
    J = pd.Judge()
    dv = extend(J.frames['pub'], SUF['pub'], 'fm_val_test.parquet')
    _, ws = fm_layer(dv, 'zm6', crossfit=False)
    w = np.asarray(ws[0])
    d = extend(pd.test_frame(), 'test', 'fm_test.parquet')
    zm = d['zm6'].to_numpy().astype(np.float64)
    d = d.with_columns(pl.Series('z6f', zm + np.c_[zm, d['fmc'].to_numpy(), d['fmu'].to_numpy()] @ w))
    fam, S, T, keep, dose, top = pd.V['base89']
    target = pl.read_parquet(DATA / 'sample_submission.parquet').select(KEY).with_columns(pl.col(KEY).cast(pl.Int64))
    parts, top84, top89, changed, feeds = [], 0, 0, 0, 0
    for n in NAMES:
        r = Region(d, n)
        v = r.norm(r.rows['z6f'].to_numpy().astype(np.float64), 'z')
        r84 = r.ranks(r.rows['f84'].to_numpy())
        r89 = r.ranks(r.rows['f89'].to_numpy())
        if name == 'H50':
            v = 0.5 * v + 0.5 * r.norm(-r89.astype(np.float64), 'z')
        if name == 'K1':
            v = v.copy()
            v[r.order(-r84.astype(float))[r.start]] = 1e6
        rk = r.ranks(v)
        first = r.order(-rk.astype(float))[r.start]
        top84 += int((first != r.order(-r84.astype(float))[r.start]).sum())
        top89 += int((first != r.order(-r89.astype(float))[r.start]).sum())
        changed += int((np.add.reduceat((rk != r89).astype(int), r.start) > 0).sum())
        feeds += len(r.start)
        parts.append(r.rows.select(KEY).with_columns(pl.Series('score', -rk.astype(np.float32))))
    out = ROOT / f'submissions/cand_zf0_{name.lower()}_{date.today().isoformat().replace("-", "_")}.parquet'
    if out.exists():
        raise FileExistsError(out)
    sub = target.join(pl.concat(parts), on=KEY, how='left', validate='1:1')
    assert sub['score'].null_count() == 0 and sub.height == target.height
    assert sub.group_by('feed_id').agg((pl.col('score').n_unique() == pl.len()).alias('u'))['u'].all(), 'ties'
    tmp = out.with_suffix('.tmp')
    sub.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), 'score').write_parquet(tmp)
    tmp.rename(out)
    print(
        f'{name}: FM weights {np.round(w, 4).tolist()}; feeds {feeds}; changed vs #89 {changed}; first place differs from #84 in {top84}, '
        f'from #89 in {top89} -> {out.name} sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}'
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--judge', action='store_true')
    ap.add_argument('--build', default='')
    a = ap.parse_args()
    if a.judge:
        judge()
    if a.build:
        build(a.build)
