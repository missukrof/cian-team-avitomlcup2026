"""Сборка test-файла смеси на X2-членах (08.11, kek): группы членов с весами → z по ленте, среднее в группе, сумма с весами
[→ z по ленте × --rescale, если смесь компактная и на val масштабировалась так же] + f5-поправка (out/f5fut/test_term.parquet, k 0,75)
+ M1 · --m1k (логит-поправка A − B test, центр по строкам с будущим) + tie 1e-7 → submissions/<name>_f5.parquet;
затем cup/leak_sub.py → cup/leak_link_sub.py test --w 0 → submissions/final_<name>_f5_leak_link20.parquet. Печатает md5 и сравнение с базой.
python cup/build_x2_file.py --name x2m10_m1k01 --g 0.1:lgb --g 0.2:aF@x2m10 --g 0.7:sF@x2m10 --m1k 0.1
  (aF@<суф> / sF@<суф> — все 5 / 18 членов dC_wide с суффиксом; иначе — имена ранов через «+» (runs/<имя>/ft5/score_test.npy))
"""

import os
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
R = Path.home() / 'avito_cup'
AF = [f'artF_{i}' for i in range(1, 6)]
SF = [
    'settf9F_e1',
    'settf9F_e2',
    'settf9F_e5',
    'settf9F_e6',
    'dX_flip',
    'dX_item',
    'dB_d192',
    'dB_tok128',
    'dC_d192s2',
    'dC_tok128s2',
    'dC_d192tok',
    'dC_L4',
    'dE_base301',
    'dE_base302',
    'dE_base303',
    'dE_base304',
    'r3_nohist301',
    'r3_nohist302',
]
BASE_FINAL = 'final_dC_wide_x2m3_f5_m1k01_leak_link20'


def z(g, s):
    d = pl.DataFrame({'g': g, 's': s})
    return (
        d.select((pl.col('s') - pl.col('s').mean().over('g')) / (pl.col('s').std().over('g').fill_null(0.0) + 1e-6))
        .to_series()
        .to_numpy()
    )


def members(spec):
    if spec == 'lgb':
        return ['lgb']
    if '@' in spec:
        grp, suf = spec.split('@')
        return [f'{m}__{suf}' for m in (AF if grp == 'aF' else SF)]
    return spec.split('+')


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--g', action='append', required=True)
    ap.add_argument('--m1k', type=float, default=0.1)
    ap.add_argument(
        '--rescale', type=float, default=0.0, help='> 0: смесь → z по ленте × это значение (как компакт на val)'
    )
    ap.add_argument(
        '--logit-fuse',
        default='',
        help='KM,KF: вместо term + m1k·M1 — (KM·M1 + KF·лифт f5) / σ_ленты (cup/logit_fuse.py)',
    )
    ap.add_argument(
        '--sigma-one',
        action='store_true',
        help='logit-fuse: σ ≡ 1 (проверка пути сборки: при KM 0,1, KF 0,75 и --f5-a 1 = база по рангам)',
    )
    ap.add_argument(
        '--f5-a',
        type=float,
        default=0.99975,
        help='наклон калибровки смеси на всём val (перевод test_term в логит-лифт)',
    )
    ap.add_argument(
        '--sigma-suf',
        default='x2m3',
        help='logit-fuse: σ_ленты — средний по 18 sF-сетям <сеть>__<суф> sd сырых логитов test в ленте',
    )
    ap.add_argument(
        '--f5-k',
        type=float,
        default=1.0,
        help='09.11: множитель f5-поправки (test_term × f5-k); 0 — без f5 (кандидат X: x2trt + M1 без f5)',
    )
    ap.add_argument(
        '--warm-limp0',
        type=float,
        default=0.0,
        help='Q1-ext (б), 09.11: + b к тёплым (есть в train_items) с it_limp = 0 (feats_v1s/test), до правил',
    )
    ap.add_argument(
        '--cold-hist',
        type=float,
        default=0.0,
        help='Q1: + b к кандидатам «только в историях» (нет среди кандидатов train, есть в историях train/val/test)',
    )
    ap.add_argument(
        '--covis-lift',
        type=float,
        default=0.0,
        help='11.11 (ревизор, PCTM): + k · covis_lift (ко-визиты окно 10, история 256; cup/covis.py) после смеси, рядом с M1 и сдвигом, до правил',
    )
    ap.add_argument(
        '--e0-drop',
        type=int,
        default=-1,
        help='12.11 (ревизор, K14): номер группы --g (с 0), выключаемой на лентах test с пустой историей; веса остальных групп масштабируются к прежней сумме (−1 — выкл.)',
    )
    ap.add_argument(
        '--covis-test',
        default=os.environ.get('COVIS_TEST', str(Path.home() / 'shared/sasha/avito_cup/out/pctm_1111/covis_test_w10_h256.parquet')),
    )
    ap.add_argument(
        '--corr-dir', default='out/m1', help='каталог поправки M1 (corr_test.parquet), напр. out/m1thin/avg'
    )
    ap.add_argument(
        '--ext-add',
        action='append',
        default=[],
        help='13.11 (ревизор): K:путь — + K · z по ленте скора внешнего решения (parquet feed_id, item_id, score) после смеси, до правил',
    )
    a = ap.parse_args()
    kd = pl.read_parquet(R / 'out/valfinal/test_lgb_big_bi__rf0.7_lr0.02_l31_K25.parquet')
    g = kd['feed_id'].to_numpy()
    sc = np.zeros(len(g))
    used = {}
    for spec in a.g:
        w, src = spec.split(':', 1)
        ms = members(src)
        used[src] = ms
        t = np.mean(
            [
                z(g, kd['score'].to_numpy())
                if m == 'lgb'
                else z(g, np.load(R / 'runs' / m / 'ft5/score_test.npy').astype(np.float64))
                for m in ms
            ],
            0,
        )
        sc += float(w) * t
        if a.e0_drop >= 0:
            used.setdefault('_parts', []).append((float(w), t))
    if (
        a.e0_drop >= 0
    ):  # K14: на лентах с пустой историей — смесь без группы e0_drop, веса остальных × (Σw / Σw без неё)
        parts = used.pop('_parts')
        wt = sum(w_ for w_, _ in parts)
        wr = wt - parts[a.e0_drop][0]
        rest = sum(w_ * t_ for i_, (w_, t_) in enumerate(parts) if i_ != a.e0_drop) * (wt / wr)
        import glob as _glob

        hl = pl.concat(
            [
                pl.read_parquet(p_, columns=['feed_id', 'history__item_id'])
                for p_ in sorted(_glob.glob(str(R / 'data/competition/test/impressions/*.parquet')))
            ]
        ).select(pl.col('feed_id').cast(pl.Int64), (pl.col('history__item_id').list.len() == 0).alias('e0'))
        e0 = (
            pl.DataFrame({'feed_id': g.astype(np.int64)})
            .with_row_index('r')
            .join(hl, on='feed_id', how='left')
            .sort('r')['e0']
            .fill_null(False)
            .to_numpy()
        )
        sc = np.where(e0, rest, sc)
        print(
            'E0_DROP',
            json.dumps(
                {
                    'group': a.g[a.e0_drop],
                    'rows': int(e0.sum()),
                    'share_rows': round(float(e0.mean()), 4),
                    'feeds': int(hl['e0'].sum()),
                    'share_feeds': round(float(hl['e0'].mean()), 4),
                }
            ),
            flush=True,
        )
    if a.rescale > 0:
        sc = z(g, sc) * a.rescale
    keys = kd.select(pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32))
    tt = (
        keys.with_row_index('r')
        .join(pl.read_parquet(R / 'out/f5fut/test_term.parquet'), on=['feed_id', 'item_id'], how='left')
        .sort('r')
    )
    term = tt['term'].to_numpy()
    cr = (
        keys.with_row_index('r')
        .join(
            pl.read_parquet(R / a.corr_dir / 'corr_test.parquet').with_columns(
                pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32)
            ),
            on=['feed_id', 'item_id'],
            how='left',
        )
        .sort('r')
    )
    x, cov = cr['corr'].to_numpy(), cr['covered'].to_numpy()
    m1 = np.where(cov, x - x[cov].mean(), 0.0)
    if a.logit_fuse:
        km, kf = (float(v) for v in a.logit_fuse.split(','))
        # лифт корзин f5 в логитах: test_term = 0,75 · L / a (f5fut_blend test_mode, w 0,75), a — наклон калибровки смеси на всём val
        # (leakbase: F.calib(s0, y) = 0,99975; таблицы val.json на kek нет) → L = term · a / 0,75
        lift = term * a.f5_a / 0.75
        sd = np.mean(
            [
                pl.DataFrame(
                    {'g': g, 's': np.load(R / 'runs' / f'{m}__{a.sigma_suf}' / 'ft5/score_test.npy').astype(np.float64)}
                )
                .select(pl.col('s').std().over('g').fill_null(1.0))
                .to_series()
                .to_numpy()
                for m in SF
            ],
            0,
        )
        sd = np.ones(len(g)) if a.sigma_one else np.maximum(sd, 1e-3)
        print(
            'LOGIT_FUSE',
            json.dumps(
                {
                    'km': km,
                    'kf': kf,
                    'sd_q': [round(float(v), 4) for v in np.quantile(sd, [0.1, 0.5, 0.9])],
                    'lift_by_bucket': sorted(
                        {int(b): round(float(v), 4) for b, v in zip(tt['bucket'].to_numpy(), lift)}.items()
                    ),
                }
            ),
            flush=True,
        )
        s = sc + 1e-7 * np.random.default_rng(0).random(len(sc)) + (km * m1 + kf * lift) / sd
    else:
        s = (
            sc
            + 1e-7 * np.random.default_rng(0).random(len(sc))
            + (term if a.f5_k == 1.0 else a.f5_k * term)
            + a.m1k * m1
        )
    for e_ in a.ext_add:  # 13.11 (ревизор): независимое решение — как на val в rev_blend.py: скор + K · z внутри ленты
        k_, p_ = e_.split(':', 1)
        raw_ = k_.startswith('r')
        k_ = (
            k_[1:] if raw_ else k_
        )  # 23.11: «rK:путь» — добавка как есть, без нормировки внутри ленты (поправка на расхождение семейств, p126)
        ex = pl.read_parquet(p_).select(
            pl.col('feed_id').cast(pl.Int32),
            pl.col('item_id').cast(pl.Int32),
            pl.col('score').cast(pl.Float64).alias('xs'),
        )
        je = keys.with_row_index('r').join(ex, on=['feed_id', 'item_id'], how='left', validate='1:1').sort('r')
        assert je['xs'].null_count() == 0 and ex.height == keys.height, (
            p_,
            je['xs'].null_count(),
            ex.height,
            keys.height,
        )
        ze = je['xs'].to_numpy() if raw_ else z(kd['feed_id'].to_numpy(), je['xs'].to_numpy())
        print(
            'EXT_ADD',
            json.dumps(
                {
                    'k': float(k_),
                    'file': p_,
                    'md5': md5(p_),
                    'rows': ex.height,
                    'z_sd': round(float(ze.std()), 4),
                    'sc_sd': round(float(sc.std()), 4),
                }
            ),
            flush=True,
        )
        s = s + float(k_) * ze
    if a.cold_hist:
        import glob

        tri = (
            pl.read_parquet(R / 'out/train_items.parquet')
            .select(pl.col('item_id').cast(pl.Int64))
            .unique()
            .with_columns(pl.lit(True).alias('w'))
        )
        hst = (
            pl.concat(
                [
                    pl.scan_parquet(p)
                    .select(pl.col('history__item_id').explode().alias('item_id'))
                    .filter(pl.col('item_id') > 0)
                    .unique()
                    .collect()
                    for sp in ('train', 'val', 'test')
                    for p in sorted(glob.glob(str(R / f'data/competition/{sp}/impressions/*.parquet')))
                ]
            )
            .select(pl.col('item_id').cast(pl.Int64))
            .unique()
            .with_columns(pl.lit(True).alias('h'))
        )
        kb = (
            keys.select(pl.col('item_id').cast(pl.Int64))
            .with_row_index('r')
            .join(tri, on='item_id', how='left')
            .join(hst, on='item_id', how='left')
            .sort('r')
        )
        hist_only = (~kb['w'].fill_null(False).to_numpy()) & kb['h'].fill_null(False).to_numpy()
        print(
            'COLD_HIST',
            json.dumps({'b': a.cold_hist, 'rows': int(hist_only.sum()), 'share': round(float(hist_only.mean()), 4)}),
            flush=True,
        )
        s = s + a.cold_hist * hist_only
    if a.warm_limp0:
        import glob

        f = pl.concat(
            [pl.read_parquet(p_, columns=['it_limp']) for p_ in sorted(glob.glob(str(R / 'feats_v1s/test/*.parquet')))]
        )
        g = pl.concat(
            [
                pl.read_parquet(p_, columns=['feed_id', 'item_id'])
                for p_ in sorted(glob.glob(str(R / 'feats_v1/test/*.parquet')))
            ]
        )
        lv = pl.concat(
            [g.with_columns(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64)), f], how='horizontal'
        )
        trw = (
            pl.read_parquet(R / 'out/train_items.parquet')
            .select(pl.col('item_id').cast(pl.Int64))
            .unique()
            .with_columns(pl.lit(True).alias('w'))
        )
        kw = (
            keys.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64))
            .with_row_index('r')
            .join(lv, on=['feed_id', 'item_id'], how='left', validate='1:1')
            .join(trw, on='item_id', how='left')
            .sort('r')
        )
        wl0 = kw['w'].fill_null(False).to_numpy() & (kw['it_limp'].to_numpy() == 0)
        print(
            'WARM_LIMP0',
            json.dumps(
                {
                    'b': a.warm_limp0,
                    'rows': int(wl0.sum()),
                    'share': round(float(wl0.mean()), 4),
                    'it_limp_null': int(kw['it_limp'].is_null().sum()),
                }
            ),
            flush=True,
        )
        s = s + a.warm_limp0 * wl0
    if a.covis_lift:
        cvt = pl.read_parquet(a.covis_test).select(
            pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), 'covis_lift', 'covis_sum'
        )
        jc = (
            keys.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64))
            .with_row_index('r')
            .join(cvt, on=['feed_id', 'item_id'], how='left', validate='1:1')
            .sort('r')
        )
        assert jc['covis_lift'].null_count() == 0, ('covis test: нет строк', jc['covis_lift'].null_count())
        cl = jc['covis_lift'].to_numpy().astype(np.float64)
        print(
            'COVIS_LIFT',
            json.dumps(
                {
                    'k': a.covis_lift,
                    'file': a.covis_test,
                    'covered': round(float((jc['covis_sum'].to_numpy() > 0).mean()), 4),
                    'mean_lift': round(float(cl.mean()), 5),
                }
            ),
            flush=True,
        )
        s = s + a.covis_lift * cl
    p0 = R / f'submissions/{a.name}_f5.parquet'
    keys.with_columns(pl.Series('score', s)).write_parquet(p0, compression='zstd')
    py = str(Path.home() / 'venv114/bin/python')
    p1, p2 = R / f'submissions/{a.name}_f5_leak.parquet', R / f'submissions/final_{a.name}_f5_leak_link20.parquet'
    subprocess.run([py, 'cup/leak_sub.py', '--sub', str(p0), '--out', str(p1)], cwd=R, check=True, capture_output=True)
    subprocess.run(
        [py, 'cup/leak_link_sub.py', 'test', '--sub', str(p1), '--out', str(p2), '--w', '0'],
        cwd=R,
        check=True,
        capture_output=True,
    )
    fin = pl.read_parquet(p2)
    base = pl.read_parquet(R / f'submissions/{BASE_FINAL}.parquet')
    j = base.join(fin.rename({'score': 's2'}), on=['feed_id', 'item_id'], validate='1:1').with_columns(
        pl.col('score').rank('ordinal').over('feed_id').alias('ra'),
        pl.col('s2').rank('ordinal').over('feed_id').alias('rb'),
    )
    ch = j.filter(pl.col('ra') != pl.col('rb'))
    fc = ch['feed_id'].unique().to_list()
    cc = j.filter(pl.col('feed_id').is_in(fc)).group_by('feed_id').agg(pl.corr('ra', 'rb').alias('c'))['c']
    ss = pl.read_parquet(R / 'data/competition/sample_submission.parquet')
    rep = {
        'name': a.name,
        'groups': a.g,
        'm1k': a.m1k,
        'corr_dir': a.corr_dir,
        'logit_fuse': a.logit_fuse,
        'cold_hist': a.cold_hist,
        'warm_limp0': a.warm_limp0,
        'covis_lift': a.covis_lift,
        'f5_k': a.f5_k,
        'rescale': a.rescale,
        'ext_add': a.ext_add,
        'md5_f5': md5(p0),
        'md5_final': md5(p2),
        'file': str(p2),
        'vs_base_feeds_changed': len(fc),
        'vs_base_rank_corr_changed': round(float(cc.mean()), 4) if len(fc) else 1.0,
        'keys_ok': bool(
            ss.select('feed_id', 'item_id').join(fin, on=['feed_id', 'item_id'], how='anti').height == 0
            and fin.height == ss.height
        ),
        'finite': bool(fin['score'].is_finite().all()),
    }
    print('BUILD', json.dumps(rep, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
