import os
import glob, sys, time

sys.path.insert(0, os.path.join(os.environ.get('WORK_ROOT', '.'), 'pylib'))
sys.path.insert(0, os.path.join(os.environ.get('WORK_ROOT', '.'), 're'))
import numpy as np, polars as pl, lightgbm as lgb

D, DOMROWS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
t0 = time.time()
NG = 12
KN = 5
from f5feat import footprint, ALLF, NCTX


def feats(files, part):
    cols = ['feed_id', 'user_id', 'timestamp', 'item_id', 'f4', 'f5'] + (['target'] if part != 'test' else [])
    ex = ['item_id', 'f4', 'f5'] + (['target'] if part != 'test' else [])
    e = (
        pl.concat([pl.read_parquet(f, columns=cols) for f in files])
        .explode(ex)
        .with_columns(
            pl.col('timestamp').cast(pl.Int64).alias('ts'),
            pl.col('user_id').cast(pl.Int64),
            pl.int_range(pl.len()).alias('r'),
        )
    )
    e = e.with_columns((((pl.col('ts') + 10800) // 86400 - 20702) // 4 if part == 'train' else pl.lit(0)).alias('win'))
    return footprint(e).sort('r')


tf = sorted(glob.glob(D + '/train/impressions/*.parquet'))
rng = np.random.default_rng(0)
perm = rng.permutation(len(tf))
Xs = []
for g in range(NG):
    s = feats([tf[i] for i in perm[g * 17 : (g + 1) * 17]], 'train').filter(pl.col('dnA').is_not_null())
    Xs.append(
        (
            s.select(ALLF).to_numpy().astype(np.float32),
            s['target'].to_numpy().astype(np.int8),
            np.full(s.height, g, np.int8),
        )
    )
    print(
        f'ordinary group {g}: covered rows {s.height}, CTR {s["target"].mean():.4f} [{time.time() - t0:.0f}s]',
        flush=True,
    )
XP = np.concatenate([a for a, _, _ in Xs])
yP = np.concatenate([b for _, b, _ in Xs])
gP = np.concatenate([c for _, _, c in Xs])
del Xs
hP = gP >= NG - 2
dr = pl.read_parquet(DOMROWS)
d0 = dr.filter(pl.col('seed') == 0)
XD = d0.select(ALLF).to_numpy().astype(np.float32)
yD = d0['target'].to_numpy().astype(np.int8)
hD = d0['world'].to_numpy() == 3
d1 = dr.filter(pl.col('seed') == 1)
XD1 = d1.select(ALLF).to_numpy().astype(np.float32)
yD1 = d1['target'].to_numpy().astype(np.int8)
print(
    f'ordinary rows {len(yP)} (held out {int(hP.sum())}), CTR {yP.mean():.4f} | domain rows split 0: {len(yD)} (held-out world {int(hD.sum())}), CTR {yD.mean():.4f} | split 1: {len(yD1)} [{time.time() - t0:.0f}s]',
    flush=True,
)
PR = dict(
    objective='binary',
    learning_rate=0.05,
    num_leaves=63,
    min_data_in_leaf=200,
    bagging_fraction=0.8,
    bagging_freq=1,
    feature_fraction=0.8,
    lambda_l2=5.0,
    verbose=-1,
    num_threads=14,
)


def fit(X, y, ncol, seeds, rounds=500, extra=None):
    A = X[:, :ncol] if extra is None else np.column_stack([X[:, :ncol], extra])
    return [lgb.train({**PR, 'seed': sd}, lgb.Dataset(A, label=y), num_boost_round=rounds) for sd in seeds]


def pred(ms, X, ncol, extra=None):
    A = X[:, :ncol] if extra is None else np.column_stack([X[:, :ncol], extra])
    return np.mean([m.predict(A) for m in ms], 0)


def ll(p, yy):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-(yy * np.log(p) + (1 - yy) * np.log(1 - p)).mean())


NF = len(ALLF)
S3 = [0, 1, 2]
M = {
    'P_ctx': fit(XP[~hP], yP[~hP], NCTX, [0]),
    'P_full': fit(XP[~hP], yP[~hP], NF, S3),
    'D_ctx': fit(XD[~hD], yD[~hD], NCTX, [0], 300),
    'D_full': fit(XD[~hD], yD[~hD], NF, S3, 300),
}
print(f'P and D fitted [{time.time() - t0:.0f}s]', flush=True)
Xpd = np.concatenate([XP[~hP], XD[~hD]])
ypd = np.concatenate([yP[~hP], yD[~hD]])
fl = np.r_[np.zeros(int((~hP).sum()), np.float32), np.ones(int((~hD).sum()), np.float32)]
M['PD_ctx'] = fit(Xpd, ypd, NCTX, [0], extra=fl)
M['PD_full'] = fit(Xpd, ypd, NF, S3, extra=fl)
print(f'PD fitted [{time.time() - t0:.0f}s]', flush=True)


def gains(X, y, dom):
    out = {}
    one = np.full(len(y), 1.0 if dom else 0.0, np.float32)
    for k in ('P', 'D', 'PD'):
        ex = one if k == 'PD' else None
        c = ll(pred(M[k + '_ctx'], X, NCTX, ex), y)
        f_ = ll(pred(M[k + '_full'], X, NF, ex), y)
        out[k] = (c, f_, c - f_)
    return out


for nm, X, y, dom in [
    ('held-out ORDINARY groups', XP[hP], yP[hP], False),
    ('held-out DOMAIN world', XD[hD], yD[hD], True),
]:
    g = gains(X, y, dom)
    print(
        f'{nm} (rows {len(y)}, constant-rate logloss {ll(np.full(len(y), y.mean()), y):.5f}): '
        + ' | '.join(f'{k}: context {v[0]:.5f} -> full {v[1]:.5f}, gain {v[2]:.5f}' for k, v in g.items()),
        flush=True,
    )
    if dom:
        print(
            f'   RULE: gain of D / gain of P on the domain world = {g["D"][2] / g["P"][2]:.2f}; PD / P = {g["PD"][2] / g["P"][2]:.2f} | full-model logloss: P {g["P"][1]:.5f}, D {g["D"][1]:.5f}, PD {g["PD"][1]:.5f}'
        )

MD = {
    'D_ctx': fit(np.concatenate([XD, XD1]), np.concatenate([yD, yD1]), NCTX, [0], 300),
    'D_full': fit(np.concatenate([XD, XD1]), np.concatenate([yD, yD1]), NF, S3, 300),
}
Xall = np.concatenate([XP, XD, XD1])
yall = np.concatenate([yP, yD, yD1])
fla = np.r_[np.zeros(len(yP), np.float32), np.ones(len(yD) + len(yD1), np.float32)]
MD['PD_ctx'] = fit(Xall, yall, NCTX, [0], extra=fla)
MD['PD_full'] = fit(Xall, yall, NF, S3, extra=fla)
MD['P_ctx'] = fit(XP, yP, NCTX, [0])
MD['P_full'] = fit(XP, yP, NF, S3)
print(f'final models fitted [{time.time() - t0:.0f}s]', flush=True)
lo = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
for part in ('val', 'test'):
    s = feats(sorted(glob.glob(f'{D}/{part}/impressions/*.parquet')), part)
    x = s.select(ALLF).to_numpy().astype(np.float32)
    cn = s['dnA'].is_not_null().to_numpy()
    one = np.ones(int(cn.sum()), np.float32)
    for k in ('P', 'D', 'PD'):
        ex = one if k == 'PD' else None
        sc = np.zeros(s.height)
        sc[cn] = lo(pred(MD[k + '_full'], x[cn], NF, ex)) - lo(pred(MD[k + '_ctx'], x[cn], NCTX, ex))
        pl.DataFrame(
            {
                'feed_id': s['feed_id'].cast(pl.Int64),
                'item_id': s['item_id'].cast(pl.Int64),
                'score': sc.astype(np.float32),
                'cov_next': cn,
                'cov_prev': s['dp1'].is_not_null(),
            }
        ).write_parquet(f'{OUT}/f5{k.lower()}_{part}.parquet')
        print(
            f'{part} {k}: covered {cn.mean():.3f}, layer mean {sc[cn].mean():+.3f} sd {sc[cn].std():.3f} [{time.time() - t0:.0f}s]',
            flush=True,
        )
