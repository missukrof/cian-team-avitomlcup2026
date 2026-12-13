from __future__ import annotations

import numpy as np
from catboost import CatBoostRanker, Pool
import lightgbm as lgb


def fit_pos_offset_baseline(
    pos: np.ndarray,
    c_off: np.ndarray,
    f4: np.ndarray,
    tgt: np.ndarray,
    p_rand: np.ndarray,
) -> np.ndarray:
    """Estimate smooth counterfactual production position+freshness offset on train ONLY (zeroed on val/test!)."""
    nf = len(c_off) - 1
    n_rows = len(pos)
    q_prod = (1.0 - np.clip(p_rand, 0.0, 1.0)).astype(np.float64)

    rk_bin = np.zeros(n_rows, dtype=np.int32)
    fresh_flag = (f4 < 0.08).astype(np.int32)
    row_qp = np.zeros(n_rows, dtype=np.float64)
    for fi in range(nf):
        lo, hi = int(c_off[fi]), int(c_off[fi + 1])
        m = hi - lo
        if m == 0:
            continue
        order = np.argsort(pos[lo:hi])
        rk = np.empty(m, dtype=np.int32)
        rk[order] = np.arange(m, dtype=np.int32)
        rk_bin[lo:hi] = np.clip((rk * 32) // max(m, 1), 0, 31)
        row_qp[lo:hi] = q_prod[fi]

    prod_m = row_qp > 0.5
    if not prod_m.any():
        return np.zeros(n_rows, dtype=np.float32)

    key = rk_bin * 2 + fresh_flag
    y = (tgt > 0).astype(np.float64)
    base_rate = float(np.clip(y[prod_m].mean(), 1e-4, 0.5))
    base_lo = np.log(base_rate / (1.0 - base_rate))

    table = np.zeros(64, dtype=np.float64)
    for k in range(64):
        mk = prod_m & (key == k)
        cnt = float(mk.sum())
        clk = float(y[mk].sum())
        p_k = (clk + 5.0 * base_rate) / (cnt + 5.0)
        table[k] = np.log(p_k / max(1.0 - p_k, 1e-6)) - base_lo

    return (row_qp * table[key]).astype(np.float32)


def train_catboost_qsm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    gid_tr: np.ndarray,
    w_tr: np.ndarray,
    base_tr: np.ndarray,
    *,
    X_va: np.ndarray | None = None,
    y_va: np.ndarray | None = None,
    gid_va: np.ndarray | None = None,
    iterations: int = 1200,
    depth: int = 6,
    l2_leaf_reg: float = 10.0,
    lr: float = 0.05,
    seed: int = 42,
    use_gpu: bool = False,
) -> CatBoostRanker:
    """CatBoostRanker with QuerySoftMax, counterfactual train baseline (0 on val/test), and 1/n_pos weights."""

    order_tr = np.argsort(gid_tr, kind='mergesort')
    pool_tr = Pool(
        data=X_tr[order_tr],
        label=y_tr[order_tr].astype(np.float32),
        group_id=gid_tr[order_tr],
        weight=w_tr[order_tr].astype(np.float32),
        baseline=base_tr[order_tr].astype(np.float32),
    )
    pool_va = None
    if X_va is not None and y_va is not None and gid_va is not None:
        order_va = np.argsort(gid_va, kind='mergesort')
        pool_va = Pool(
            data=X_va[order_va],
            label=y_va[order_va].astype(np.float32),
            group_id=gid_va[order_va],
            baseline=np.zeros(len(X_va), dtype=np.float32),
        )

    model = CatBoostRanker(
        loss_function='QuerySoftMax',
        iterations=iterations,
        depth=depth,
        l2_leaf_reg=l2_leaf_reg,
        learning_rate=lr,
        random_seed=seed,
        task_type='GPU' if use_gpu else 'CPU',
        thread_count=4 if len(X_tr) > 50_000 else 1,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(
        pool_tr,
        eval_set=pool_va,
        use_best_model=pool_va is not None,
        early_stopping_rounds=100 if pool_va is not None else None,
    )
    return model


def train_lgbm_xendcg(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    group_tr: np.ndarray,
    fw_tr: np.ndarray,
    base_tr: np.ndarray,
    *,
    X_va: np.ndarray | None = None,
    y_va: np.ndarray | None = None,
    group_va: np.ndarray | None = None,
    n_estimators: int = 1200,
    num_leaves: int = 63,
    min_data_in_leaf: int = 500,
    colsample_bytree: float = 0.7,
    lr: float = 0.04,
    seed: int = 42,
) -> lgb.LGBMRanker:
    """LightGBM rank_xendcg with counterfactual train init_score (0 on val/test) and query weights."""

    eff_min_leaf = min(min_data_in_leaf, max(5, len(X_tr) // 40))
    row_w = np.repeat(fw_tr.astype(np.float32), group_tr)
    model = lgb.LGBMRanker(
        objective='rank_xendcg',
        n_estimators=n_estimators,
        num_leaves=num_leaves,
        min_child_samples=eff_min_leaf,
        colsample_bytree=colsample_bytree,
        subsample=0.8,
        subsample_freq=1,
        reg_lambda=10.0,
        learning_rate=lr,
        random_state=seed,
        n_jobs=4 if len(X_tr) > 50_000 else 1,
        verbose=-1,
    )
    fit_kw = {'group': group_tr, 'sample_weight': row_w, 'init_score': base_tr.astype(np.float64)}
    if X_va is not None and y_va is not None and group_va is not None:
        fit_kw['eval_set'] = [(X_va, (y_va > 0).astype(np.int32))]
        fit_kw['eval_group'] = [group_va]
        fit_kw['eval_init_score'] = [np.zeros(len(X_va), dtype=np.float64)]
        fit_kw['callbacks'] = [lgb.early_stopping(80, verbose=False)]
    model.fit(X_tr, (y_tr > 0).astype(np.int32), **fit_kw)
    return model
