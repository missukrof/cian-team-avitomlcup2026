from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from . import data as D
from . import x2 as X2

BUCK = [0, 6, 12, 24, 48, 60.5, 72, 96]


def rows_of(eng: X2.Engine, sp: D.Split, feeds: np.ndarray, policy: str, epoch: int = 0, rand=None, chunk: int = 400):
    """features [rows, N_FEATURES] of the given feeds, the row -> feed code and the per-feed draw"""
    xs, hor = [], []
    for i in range(0, len(feeds), chunk):
        f = feeds[i : i + chunk]
        b = sp.gather(torch.from_numpy(f).to(sp.device))
        x = eng.batch(sp, b, policy=policy, epoch=epoch, random_order=None if rand is None else rand[f])
        xs.append(x[b['cm'].to(x.device)].cpu().numpy())
        hor.append(
            eng.draw(sp.feed_id[f], sp.ts[f], None if rand is None else rand[f], policy=policy, epoch=epoch)['hor']
        )
    return np.concatenate(xs), np.repeat(np.arange(len(feeds)), sp.M_np[feeds]), np.concatenate(hor)


def auc(a: np.ndarray, b: np.ndarray) -> float:
    """P(a random value of b > a random value of a), ties count half"""
    v = np.concatenate([a, b])
    o = np.argsort(v, kind='stable')
    r = np.empty(len(v))
    r[o] = np.arange(1, len(v) + 1)
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    r = (np.bincount(inv, r) / cnt)[inv]
    return float((r[len(a) :].sum() - len(b) * (len(b) + 1) / 2) / (len(a) * len(b)))


def parity(a):
    dev, t0 = torch.device(a.device), time.time()
    assert dev.type == 'cuda', '--parity compares the GPU with the CPU: run it with --device cuda'
    say = lambda *s: print(f'[{time.time() - t0:6.0f}s]', *s, flush=True)
    cpu = torch.device('cpu')
    te, va = D.Split(a.store, ['test'], 0, cpu), D.Split(a.store, ['val'], 0, cpu)
    tr = D.Split(a.store, ['train_0_32'], 0, cpu)
    bank = X2.horizon_bank(te.ts, te.user_id)
    worst = 0.0
    rng = np.random.default_rng(0)
    rand = rng.random(tr.nf) < 0.15
    cases = [
        ('val', [va, te], va, False, ('test', 'public', 'private')),
        ('test', [te], te, False, ('natural',)),
        ('train_0_32', [tr], tr, True, ('train', 'public', 'private')),
    ]
    for name, src, sp, train, pols in cases:
        kw = dict(train=train, super_pool=0.08, probe=128) if train else dict(train=False, probe=160, bank=bank)
        ec, eg = X2.Engine.build(src, device=cpu, **kw), X2.Engine.build(src, device=dev, **kw)
        f = np.sort(rng.choice(sp.nf, min(a.feeds, sp.nf), replace=False))
        for pol in pols:
            xc = rows_of(ec, sp, f, pol, epoch=3, rand=rand if train else None)[0]
            xg = rows_of(eg, sp, f, pol, epoch=3, rand=rand if train else None)[0]
            d = float(np.abs(xc - xg).max())
            worst = max(worst, d)
            say(
                f'{name} / {pol}: {len(xc)} rows, covered {xc[:, X2.FI["x2_covered"]].mean():.4f}, max |GPU - CPU| {d:.2e}'
            )
        b = sp.gather(torch.from_numpy(f[:600]))
        n = int(b['cm'].sum())
        eg.batch(sp, b, policy=pols[0], epoch=1, random_order=rand[f[:600]] if train else None)
        torch.cuda.synchronize()
        t1 = time.time()
        for ep in range(5):
            eg.batch(sp, b, policy=pols[0], epoch=ep, random_order=rand[f[:600]] if train else None)
        torch.cuda.synchronize()
        say(
            f'{name}: {(time.time() - t1) / 5 * 32768 / n * 1000:.1f} ms per 32 768 rows on {torch.cuda.get_device_name()}'
        )
    say(('PARITY OK' if worst <= 1e-5 else 'PARITY FAILED') + f' (largest difference {worst:.2e})')
    raise SystemExit(0 if worst <= 1e-5 else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--store', required=True)
    ap.add_argument('--tags', default='')
    ap.add_argument('--assets', default='')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--feeds', type=int, default=6000)
    ap.add_argument('--no-train', action='store_true')
    ap.add_argument('--parity', action='store_true', help='compare the engine on the GPU with the CPU (see parity())')
    a = ap.parse_args()
    if a.parity:
        parity(a)
    dev, t0, ok_all = torch.device(a.device), time.time(), True
    say = lambda *s: print(f'[{time.time() - t0:6.0f}s]', *s, flush=True)

    def verdict(ok: bool, text: str):
        nonlocal ok_all
        ok_all &= bool(ok)
        say('OK  ' if ok else 'WARN', text)

    cov_i, FI = X2.FI['x2_has_first'], X2.FI
    te, va = D.Split(a.store, ['test'], 0, dev), D.Split(a.store, ['val'], 0, dev)
    bank = X2.horizon_bank(te.ts, te.user_id)
    e_te = X2.Engine.build([te], device=dev, train=False, probe=160)
    e_va = X2.Engine.build([va, te], device=dev, train=False, probe=160, bank=bank)
    say(
        f'indices: test {e_te.n} rows, val+test {e_va.n} rows; scored test feeds {len(bank["test"])} (Public {len(bank["public"])}, Private {len(bank["private"])})'
    )

    xt, ct, ht = rows_of(e_te, te, np.arange(te.nf), 'natural')
    pub = (te.ts <= X2.PUB_TS)[ct]
    c = (xt[:, cov_i].mean(), xt[pub, cov_i].mean(), xt[~pub, cov_i].mean())
    verdict(
        abs(c[0] - 0.1758) < 0.003 and abs(c[1] - 0.2513) < 0.004 and abs(c[2] - 0.1425) < 0.004,
        f'1. test coverage all / Public / Private {c[0]:.4f} / {c[1]:.4f} / {c[2]:.4f} (expected 0.1758 / 0.2513 / 0.1425); {e_te.stats(False)}',
    )
    tr_te = e_te.stat['truncated'] / max(e_te.stat['rows'], 1)
    tte = (ht / 3600.0)[ct]
    bt = np.digitize(tte, BUCK[1:-1])
    ref = np.array([xt[bt == i, cov_i].mean() if (bt == i).sum() > 5000 else np.nan for i in range(len(BUCK) - 1)])
    say(
        '   test coverage by time-to-end '
        + ' '.join(f'{BUCK[i]:g}-{BUCK[i + 1]:g}h {ref[i]:.3f}' for i in range(len(ref)))
    )

    cv = {}
    for pol in ('natural', 'public', 'test', 'private'):
        cv[pol] = float(rows_of(e_va, va, np.arange(va.nf), pol)[0][:, cov_i].mean())
    verdict(
        cv['natural'] > cv['public'] > cv['test'] > cv['private'] > 0.04,
        '2. val coverage by policy '
        + ', '.join(f'{k} {v:.4f}' for k, v in cv.items())
        + ' (the future model: 0.184 / 0.157 / 0.100 / 0.076)',
    )
    e_vo = X2.Engine.build([va], device=dev, train=False, probe=160)
    say(
        f'   val with its own part as the pool: {rows_of(e_vo, va, np.arange(va.nf), "natural")[0][:, cov_i].mean():.4f} (R57: 0.10)'
    )

    if not a.no_train:
        tags = a.tags.split(',') if a.tags else D.train_tags()
        tr = D.Split(a.store, tags, 0, dev)
        say(f'train: {tr.nf} feeds, {tr.nc} rows')
        rand = np.zeros(tr.nf, bool)
        if a.assets:
            z = np.load(f'{a.assets}/rand_p.npz')
            k = np.searchsorted(z['feed_id'], tr.feed_id).clip(0, len(z['feed_id']) - 1)
            rand = np.where(z['feed_id'][k] == tr.feed_id, np.nan_to_num(z['p'][k]), 0.0) > 0.5
        e_tr = X2.Engine.build([tr], device=dev, train=True, super_pool=0.08, probe=128)
        say(
            f'train index: {e_tr.n} rows ({e_tr.n / tr.nc:.4f} of train), islands of data days {e_tr.cal.has.astype(int).tolist()}, random-order feeds {rand.mean():.4f}'
        )
        rng = np.random.default_rng(0)
        for name, pool in (('production-order', np.flatnonzero(~rand)), ('random-order', np.flatnonzero(rand))):
            if len(pool) < 500:
                say(f'   3. no {name} query feeds (rand_p.npz not given?) - skipped')
                continue
            f = np.sort(rng.choice(pool, min(a.feeds, len(pool)), replace=False))
            x, cd, h = rows_of(e_tr, tr, f, 'natural', rand=rand)
            b = np.digitize((h / 3600.0)[cd], BUCK[1:-1])
            ratio = np.array(
                [
                    x[b == i, cov_i].mean() / ref[i] if ((b == i).sum() > 5000 and ref[i] == ref[i]) else np.nan
                    for i in range(len(BUCK) - 1)
                ]
            )
            good = np.nanmax(np.abs(ratio - 1)) < 0.30 and abs(np.nanmean(ratio) - 1) < 0.18
            verdict(
                good,
                f'3. train {name} queries: coverage / test at the same time-to-end '
                + ' '.join('  -- ' if r != r else f'{r:.2f}' for r in ratio)
                + f' (mean {np.nanmean(ratio):.2f}); {e_tr.stats()}',
            )

        f = np.sort(rng.choice(tr.nf, min(6 * a.feeds, tr.nf), replace=False))
        lo_, hi_ = e_tr.cal.island(tr.ts[f])
        free = {
            pol: f[np.clip(hi_ - tr.ts[f], 0, X2.H96) >= X2.policy_horizon(tr.feed_id[f], pol)]
            for pol in ('public', 'private')
        }
        k = min(len(free['public']), int(len(free['private']) * 3 / 7))
        fp, fq = free['public'][:k], free['private'][: int(k * 7 / 3)]
        say(
            f'   feeds with room for the asked horizon: public {len(free["public"]) / len(f):.3f}, private {len(free["private"]) / len(f):.3f} of train feeds; compared: {len(fp)} + {len(fq)}'
        )
        xa = np.concatenate(
            [rows_of(e_tr, tr, fp, 'public', rand=rand)[0], rows_of(e_tr, tr, fq, 'private', rand=rand)[0]]
        )
        tr_tr = e_tr.stat['truncated'] / max(e_tr.stat['rows'], 1)
        sub = rng.choice(len(xt), min(len(xt), 400_000), replace=False)
        cols = [(n, auc(xt[sub, j], xa[:, j])) for j, n in enumerate(X2.FEATURE_NAMES)]
        badc = [(n, round(v, 3)) for n, v in cols if abs(v - 0.5) > 0.06]
        verdict(
            all(n == 'x2_past_obs' for n, _ in badc),
            f'4. single-column AUC, train (hold-out policies 30 / 70) vs test: max |AUC - 0.5| = {max(abs(v - 0.5) for _, v in cols):.3f}; outside 0.5 +- 0.06: {badc if badc else "none"}',
        )
        cm = lambda X_, n: float(X_[:, FI[n]].mean())
        say(
            '   means train | test: '
            + ', '.join(
                f'{n[3:]} {cm(xa, n):.3f} | {cm(xt, n):.3f}'
                for n in (
                    'x2_covered',
                    'x2_has_first',
                    'x2_has_second',
                    'x2_has_1d',
                    'x2_has_4d',
                    'x2_has_past',
                    'x2_n_all',
                    'x2_f30_df5',
                    'x2_f30_gap',
                )
            )
        )

        xr = rows_of(e_tr, tr, f[:3000], 'train', epoch=3, rand=rand)[0]
        say(
            f'   a training draw (epoch 3): covered {xr[:, FI["x2_covered"]].mean():.4f}, first >= 30 min {xr[:, cov_i].mean():.4f}, past {xr[:, FI["x2_has_past"]].mean():.4f}, '
            f'zero future horizon {float((xr[:, FI["x2_fut_obs"]] == 0).mean()):.3f}'
        )
        verdict(tr_tr < 1e-3 and tr_te < 1e-3, f'5. probe-truncated rows: train {tr_tr:.5f}, test {tr_te:.5f}')
        b = tr.gather(torch.from_numpy(f[:400]).to(tr.device))
        n = int(b['cm'].sum())
        t1 = time.time()
        for ep in range(3):
            e_tr.batch(tr, b, policy='train', epoch=ep, random_order=rand[f[:400]])
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        say(f'6. speed on {dev}: {(time.time() - t1) / 3 * 32768 / n:.3f} s per 32 768 rows (batch of {n} rows)')
    say('ALL CHECKS PASSED' if ok_all else 'SOME CHECKS NEED ATTENTION (see WARN)')


if __name__ == '__main__':
    main()
