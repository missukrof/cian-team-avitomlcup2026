from __future__ import annotations

import csv
import re
import gc
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from .data import feature_table
from .config import Config
from .debias import ips_weights, load_curve
from .features import feature_names
from .metrics import evaluate
from .models.lgbm import FitResult, fit_ranker, fit_regressor, predict
from .positions import add_pos_rel, fill_positions, fill_values, predict_marginal


def _model_file(exp: str, variant: str) -> str:
    safe = ''.join(ch if ch.isalnum() or ch in '._-' else '_' for ch in variant)
    return f'{exp}_{safe}.txt'


LOG_COLUMNS = [
    'exp',
    'variant',
    'train_rows',
    'train_feeds',
    'best_iter',
    'val_a_ft',
    'val_b',
    'val_b_se',
    'seconds',
    'notes',
]


def split_val(val: pl.DataFrame, vc) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    val_a = val.filter(pl.col('day') < vc.val_b_from_day)
    val_b = val.filter(pl.col('day') >= vc.val_b_from_day)
    feeds = val_a['feed_id'].unique().sort().to_numpy()
    es_feeds = np.random.default_rng(vc.seed).choice(feeds, size=int(len(feeds) * vc.es_fraction), replace=False)
    return val_a.filter(~pl.col('feed_id').is_in(es_feeds)), val_a.filter(pl.col('feed_id').is_in(es_feeds)), val_b


@dataclass
class Phase0:
    cfg: Config
    train_fraction: float = 1.0
    seed: int | None = None
    features: list[str] = field(init=False)
    train: pl.DataFrame = field(init=False)
    val_a_ft: pl.DataFrame = field(init=False)
    val_a_es: pl.DataFrame = field(init=False)
    val_b: pl.DataFrame = field(init=False)
    curve: np.ndarray = field(init=False)
    results: dict[str, dict] = field(default_factory=dict)

    def __post_init__(self):
        art = self.cfg.paths.artifacts
        self.features = feature_names(self.cfg.features)
        self.train = pl.read_parquet(feature_table(art, 'train'))
        if not 0 < self.train_fraction <= 1:
            raise ValueError('train_fraction must be in (0, 1]')
        if self.train_fraction < 1:
            feeds = self.train['feed_id'].unique().sort().to_numpy()
            order = np.random.default_rng(self.cfg.sample.seed).permutation(len(feeds))
            keep = feeds[order[: int(len(feeds) * self.train_fraction)]]
            self.train = self.train.filter(pl.col('feed_id').is_in(keep))
        self.val_a_ft, self.val_a_es, self.val_b = split_val(
            pl.read_parquet(feature_table(art, 'val')), self.cfg.validation
        )
        curve_file = art / 'ctr_curve.json'
        self.curve = load_curve(curve_file) if curve_file.exists() else None
        self.log_path = art / 'experiments.csv'
        print(
            f'train rows {len(self.train):,} feeds {self.train["feed_id"].n_unique():,} | '
            f'val-A-ft feeds {self.val_a_ft["feed_id"].n_unique():,} | val-A-es {self.val_a_es["feed_id"].n_unique():,} | '
            f'val-B {self.val_b["feed_id"].n_unique():,}',
            flush=True,
        )

    def _log(
        self,
        exp: str,
        variant: str,
        fit: FitResult | None,
        scores_b: np.ndarray,
        scores_a: np.ndarray | None,
        train: pl.DataFrame | None,
        seconds: float,
        notes: str = '',
    ) -> dict:
        if self.train_fraction < 1:
            variant = f'{variant}@f{self.train_fraction:.2f}'
        if self.seed is not None:
            variant = f'{variant}@s{self.seed}'
        mb = evaluate(self.val_b, scores_b)
        ma = evaluate(self.val_a_ft, scores_a)['ndcg'] if scores_a is not None else float('nan')
        row = {
            'exp': exp,
            'variant': variant,
            'train_rows': len(train) if train is not None else 0,
            'train_feeds': train['feed_id'].n_unique() if train is not None else 0,
            'best_iter': fit.best_iteration if fit else 0,
            'val_a_ft': round(ma, 5),
            'val_b': round(mb['ndcg'], 5),
            'val_b_se': round(mb['se'], 5),
            'seconds': round(seconds, 1),
            'notes': notes,
        }
        new = not self.log_path.exists()
        with self.log_path.open('a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
            if new:
                w.writeheader()
            w.writerow(row)
        if fit is not None:
            models = self.cfg.paths.artifacts / 'models'
            models.mkdir(exist_ok=True)
            fit.booster.save_model(str(models / _model_file(exp, variant)), num_iteration=fit.best_iteration)
        self.results[f'{exp}/{variant}'] = {**row, 'fit': fit}
        print(
            f'[{exp}/{variant}] val-B {mb["ndcg"]:.5f} ± {mb["se"]:.4f}  val-A-ft {ma:.5f}  iter {row["best_iter"]}  {seconds:.0f}s',
            flush=True,
        )
        return row

    def _fit(
        self,
        train: pl.DataFrame,
        features: list[str],
        weight=None,
        init_model=None,
        params=None,
        early_stop: pl.DataFrame | None = None,
    ) -> FitResult:
        es = self.val_a_es if early_stop is None else early_stop
        p = dict(params or self.cfg.lgbm)
        if self.seed is not None:
            p['seed'] = self.seed
        return fit_ranker(train, es, features, p, weight=weight, init_model=init_model)

    def _fills(self, features: list[str]) -> list[float]:
        return fill_values(features, self.cfg.pos_fill_values, self.cfg.pos_rel_fill_values)

    def _marginal(self, fit: FitResult, frame: pl.DataFrame, fills: list[float] | None = None) -> np.ndarray:
        return predict_marginal(
            lambda f: predict(fit, f), frame, fit.features, self._fills(fit.features) if fills is None else fills
        )

    def e0_val_only(self):
        t = time.time()
        fit = self._fit(self.val_a_ft, self.features)
        self._log(
            'E0',
            'val_a_ft',
            fit,
            predict(fit, self.val_b),
            None,
            self.val_a_ft,
            time.time() - t,
            'reference: unbiased domain only',
        )

    def e1_train_plain(self):
        t = time.time()
        fit = self._fit(self.train, self.features)
        self._log(
            'E1',
            'train_no_pos',
            fit,
            predict(fit, self.val_b),
            predict(fit, self.val_a_ft),
            self.train,
            time.time() - t,
        )

    def _position_experiment(self, exp: str, feats: list[str], train: pl.DataFrame, label: str):
        """Train with position feature(s); evaluate at each fill constant and marginalised over all of them."""
        t = time.time()
        fills = self._fills(feats)
        fit = self._fit(train, feats, early_stop=fill_positions(self.val_a_es, feats, fills[0]))
        preds_b, preds_a = [], []
        for v in fills:
            sb = predict(fit, fill_positions(self.val_b, feats, v))
            sa = predict(fit, fill_positions(self.val_a_ft, feats, v))
            preds_b.append(sb)
            preds_a.append(sa)
            self._log(exp, f'{label}_fill{v:g}', fit, sb, sa, train, time.time() - t)
        self._log(
            exp,
            f'{label}_avg',
            fit,
            np.mean(preds_b, 0),
            np.mean(preds_a, 0),
            train,
            time.time() - t,
            f'mean score over {"/".join(f for f in feats if f.startswith("pos"))} fills {fills}',
        )

    def e2_pos_feature(self):
        """Absolute position as a feature; inference marginalised over pos_fill_values."""
        self._position_experiment(
            'E2', self.features + ['pos'], self.train.with_columns(pl.col('pos').cast(pl.Float32)), 'pos_feature'
        )

    def e2r_pos_relative(self):
        """pos and pos_rel = pos/(M-1) as features; inference marginalised over relative fills (pos = r*(M-1))."""
        self._position_experiment('E2R', self.features + ['pos', 'pos_rel'], add_pos_rel(self.train), 'pos_rel')

    def e3_ips(self):
        for power in self.cfg.ips['powers']:
            t = time.time()
            w = ips_weights(
                self.train['pos'].to_numpy(), self.train['target'].to_numpy(), self.curve, self.cfg.ips['clip'], power
            )
            fit = self._fit(self.train, self.features, weight=w)
            self._log(
                'E3',
                f'ips_pow{power}',
                fit,
                predict(fit, self.val_b),
                predict(fit, self.val_a_ft),
                self.train,
                time.time() - t,
                f'positives weighted 1/propensity^{power}, clip {self.cfg.ips["clip"]}, mean w+ {w[self.train["target"].to_numpy() == 1].mean():.2f}',
            )
            del fit
            gc.collect()

    def e4_pos_cut(self):
        t = time.time()
        sub = self.train.filter(pl.col('pos') <= self.cfg.pos_cut)
        keep = (
            sub.group_by('feed_id')
            .agg(pl.col('target').sum().alias('p'), pl.len().alias('n'))
            .filter((pl.col('p') > 0) & (pl.col('n') >= 2))
        )
        sub = sub.filter(pl.col('feed_id').is_in(keep['feed_id']))
        fit = self._fit(sub, self.features)
        self._log(
            'E4',
            f'pos_le{self.cfg.pos_cut}',
            fit,
            predict(fit, self.val_b),
            predict(fit, self.val_a_ft),
            sub,
            time.time() - t,
        )

    def _best_train_variant(self) -> tuple[str, dict]:
        """Best of E1-E4 by val-B: from this run, or from experiments.csv + saved models of earlier runs."""
        train_exps = {'E1', 'E2', 'E2R', 'E3', 'E4'}
        cands = {k: v for k, v in self.results.items() if k.split('/')[0] in train_exps and v['fit'] is not None}
        if not cands and self.log_path.exists():
            import lightgbm as lgb

            for row in csv.DictReader(self.log_path.open()):
                path = self.cfg.paths.artifacts / 'models' / _model_file(row['exp'], row['variant'])
                if row['exp'] in train_exps and '@f' not in row['variant'] and path.exists():
                    booster = lgb.Booster(model_file=str(path))
                    fit = FitResult(booster, booster.current_iteration(), booster.feature_name(), {})
                    cands[f'{row["exp"]}/{row["variant"]}'] = {**row, 'val_b': float(row['val_b']), 'fit': fit}
        if not cands:
            raise RuntimeError('run E1-E4 before E5 (no results in memory or in experiments.csv/models)')
        key = max(cands, key=lambda k: cands[k]['val_b'])
        print(f'E5 starts from {key} (val-B {cands[key]["val_b"]})', flush=True)
        return key, cands[key]

    def e5_use_val(self):
        key, best = self._best_train_variant()
        fit0: FitResult = best['fit']
        feats = fit0.features
        fills = self._fills(feats)
        variant = key.split('/')[1]

        m = re.search(r'_fill([0-9.]+)', variant)
        fills_used = [float(m.group(1))] if m else fills
        train_fill = fills[0] if fills else None
        va_ft = fill_positions(self.val_a_ft, feats, train_fill) if fills else self.val_a_ft
        va_es = fill_positions(self.val_a_es, feats, train_fill) if fills else self.val_a_es
        score_b = lambda fit: self._marginal(fit, self.val_b, fills_used)
        conv = f'inference: mean over fills {fills_used}' if fills else ''

        t = time.time()
        ft_params = {**self.cfg.lgbm, **{k: v for k, v in self.cfg.finetune.items() if k != 'val_weights'}}
        fit = fit_ranker(va_ft, va_es, feats, ft_params, init_model=fit0.booster)
        self._log(
            'E5',
            f'finetune_from[{key}]',
            fit,
            score_b(fit),
            None,
            va_ft,
            time.time() - t,
            f'init {fit0.best_iteration} trees, +{fit.best_iteration - fit0.best_iteration} on val-A-ft, lr {ft_params["learning_rate"]}; {conv}',
        )

        train = (
            add_pos_rel(self.train)
            if 'pos_rel' in feats
            else (self.train.with_columns(pl.col('pos').cast(pl.Float32)) if fills else self.train)
        )
        base_w = np.ones(len(train), np.float32)
        if key.startswith('E3'):
            power = float(key.split('pow')[1])
            base_w = ips_weights(
                train['pos'].to_numpy(), train['target'].to_numpy(), self.curve, self.cfg.ips['clip'], power
            )
        common = [c for c in train.columns if c in va_ft.columns]
        for k in self.cfg.finetune['val_weights']:
            t = time.time()
            mixed = pl.concat([train.select(common), va_ft.select(common)], how='vertical').sort('feed_id')
            w = np.concatenate([base_w, np.full(len(va_ft), float(k), np.float32)])

            order_key = np.concatenate([train['feed_id'].to_numpy(), va_ft['feed_id'].to_numpy()])
            w = w[np.argsort(order_key, kind='stable')]
            fit = fit_ranker(mixed, va_es, feats, self.cfg.lgbm, weight=w)
            self._log(
                'E5',
                f'mixed_w{k}_from[{key}]',
                fit,
                score_b(fit),
                None,
                mixed,
                time.time() - t,
                f'val-A-ft rows weight {k}; {conv}',
            )
            del fit, mixed
            gc.collect()

    def e6_ranker_distillation(self):
        """pos_hat = predicted log1p(pos) from features (OOF on train, full model on val)."""
        t = time.time()
        label = np.log1p(self.train['pos'].to_numpy().astype(np.float32))
        fold = (self.train['feed_id'].to_numpy() % 2).astype(bool)
        reg_params = {**self.cfg.lgbm, 'num_rounds': 400, 'learning_rate': 0.1}
        pos_hat_train = np.zeros(len(self.train), np.float32)
        for f in (False, True):
            tr, te = self.train.filter(pl.Series(fold != f)), self.train.filter(pl.Series(fold == f))
            reg = fit_regressor(tr, self.features, reg_params, label[fold != f])
            pos_hat_train[fold == f] = predict(reg, te)
        reg_full = fit_regressor(self.train, self.features, reg_params, label)
        reg_full.booster.save_model(str(self.cfg.paths.artifacts / 'pos_hat_regressor.txt'))
        ph_b, ph_a, ph_es = (
            predict(reg_full, self.val_b),
            predict(reg_full, self.val_a_ft),
            predict(reg_full, self.val_a_es),
        )
        rmse = float(np.sqrt(np.mean((pos_hat_train - label) ** 2)))
        self._log(
            'E6',
            'pos_hat_single_feature',
            None,
            -ph_b,
            -ph_a,
            self.train,
            time.time() - t,
            f'score = -pos_hat; OOF rmse(log1p pos) {rmse:.3f}',
        )

        t = time.time()
        feats = self.features + ['pos_hat']
        tr = self.train.with_columns(pl.Series('pos_hat', pos_hat_train))
        self.val_a_es_ph = self.val_a_es.with_columns(pl.Series('pos_hat', ph_es))
        fit = fit_ranker(tr, self.val_a_es_ph, feats, self.cfg.lgbm)
        vb, va = (
            self.val_b.with_columns(pl.Series('pos_hat', ph_b)),
            self.val_a_ft.with_columns(pl.Series('pos_hat', ph_a)),
        )
        self._log(
            'E6',
            'train_no_pos+pos_hat',
            fit,
            predict(fit, vb),
            predict(fit, va),
            tr,
            time.time() - t,
            'E1 features + OOF pos_hat',
        )

        t = time.time()
        fit = fit_ranker(va, self.val_a_es_ph, feats, self.cfg.lgbm)
        self._log('E6', 'val_a_ft+pos_hat', fit, predict(fit, vb), None, va, time.time() - t, 'E0 features + pos_hat')

    def run(self, names: list[str]):
        table = {
            'E0': self.e0_val_only,
            'E1': self.e1_train_plain,
            'E2': self.e2_pos_feature,
            'E2R': self.e2r_pos_relative,
            'E3': self.e3_ips,
            'E4': self.e4_pos_cut,
            'E5': self.e5_use_val,
            'E6': self.e6_ranker_distillation,
        }
        for n in names:
            table[n]()
            gc.collect()
        summary = [{k: v for k, v in r.items() if k != 'fit'} for r in self.results.values()]
        (self.cfg.paths.artifacts / 'phase0_results.json').write_text(json.dumps(summary, indent=1))
        return summary
