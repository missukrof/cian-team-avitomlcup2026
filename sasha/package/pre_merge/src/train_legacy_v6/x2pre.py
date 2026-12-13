"""«X2-train», шаг 1в (08.11, gpu2): сеть settf (обученная без X2) расширяется на столбцы X2 (нулевой старт, отдельные параметры —
settf_h21.split_x2) и дообучается ОДНУ эпоху на подмножестве train дней 11–13 с X2 (cup/make_x2train.py): тот же лосс, что в базовом
обучении (args.json), budget как в базе, lr базы 1e-4 и X2 × --mult, OneCycle (разогрев 5 %). Контроль — то же с X2 = нули (--zero-x2):
отделяет эффект будущего от эффекта «ещё одна эпоха на свежих днях». Сохраняется split-state_dict (ft потом — cup/x2ft.py --init-split).
SETTF_DIR — каталог, где train_* подмножества и val_* (settf9F) рядом, X2 обоих частей в --x2-dir (train_X2.npy, val_X2.npy nat).
python cup/x2pre.py --run <база> --x2-dir DIR --out <файл.pt> [--zero-x2]
"""

import json
import os
import sys
import time
from pathlib import Path

import click
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settf_h21 as S  # noqa: E402


class _Zeros:
    def __init__(self, n, k):
        self.shape, self.dtype, self.k = (n, k), np.float16, k

    def __getitem__(self, idx):
        return np.zeros((len(np.atleast_1d(idx)), self.k), np.float16)


@click.command()
@click.option('--run', type=click.Path(path_type=Path), required=True)
@click.option('--x2-dir', required=True)
@click.option('--out', type=click.Path(path_type=Path), required=True)
@click.option('--lr', type=float, default=1e-4)
@click.option('--mult', type=float, default=3.0)
@click.option('--warm', type=float, default=0.05)
@click.option('--budget', type=int, default=96000)
@click.option('--zero-x2', is_flag=True)
@click.option('--seed', type=int, default=0)
@click.option('--epochs', type=int, default=1, help='эпох по подмножеству train (OneCycle на все)')
@click.option(
    '--init-split', default='', help='этап 2: старт с split-state_dict предыдущего x2pre (напр. дни 4–8 → затем 11–13)'
)
@click.option(
    '--extra-parts',
    default='',
    help='08.11 B1/B3: новые части сети с нулевым стартом — tact (раннее слияние), ddx (свёртка повторов)',
)
@click.option(
    '--dedup', is_flag=True, help='B3: история свёрнута по объявлению (settf_h21.dedup_hist); нужна часть ddx'
)
@click.option('--new-mult', type=float, default=10.0, help='lr новых частей (tact_*, dd_*) = lr × new-mult')
@click.option(
    '--x2-mask',
    type=float,
    default=0.0,
    help='в обучении у такой доли строк train столбцы X2 обнуляются (регуляризация против переобучения на X2)',
)
@click.option(
    '--mix-val',
    type=int,
    default=0,
    help='11.11 ночь (п. 1): ленты val с метками вперемешку с train в том же x2pre — столько повторов за эпоху (0 — нет)',
)
@click.option(
    '--mix-arm',
    default='fwd50',
    help='--mix-val: какие ленты val в обучении — fwd50 / fwd70 (ранние ленты плеча), fold0…fold4 (все, кроме фолда), all (весь val — для test)',
)
@click.option('--feeds-dir', default='', help='--mix-val: каталог плеч (feeds_early50.npy …)')
@click.option(
    '--feed-half',
    type=int,
    default=-1,
    help='10.11 ночь: обучение на половине лент по хешу отбора f40 (seed 23): 0 — hash < 200, 1 — 200…999; -1 — все',
)
def main(
    run,
    x2_dir,
    out,
    lr,
    mult,
    warm,
    budget,
    zero_x2,
    seed,
    epochs,
    init_split,
    extra_parts,
    dedup,
    new_mult,
    x2_mask,
    mix_val,
    mix_arm,
    feeds_dir,
    feed_half,
):
    import torch

    torch.manual_seed(12345 + seed)
    dev = torch.device(os.environ.get('SETTF_DEV', 'cuda'))
    S._tf32()
    if (
        os.environ.get('SETTF_SDPA_MATH') == '1'
    ):  # 11.11: внимание без flash / mem-efficient / cudnn ядер (проверка «место счёта» H100 против 2080 Ti)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, 'enable_cudnn_sdp'):
            torch.backends.cuda.enable_cudnn_sdp(False)
        print(json.dumps({'sdpa': 'math'}), flush=True)
    a = json.loads((run / 'args.json').read_text())
    assert (
        not a.get('x2')
        and not a.get('keep_cols')
        and not a.get('dom')
        and not a.get('group_drop')
        and not a.get('no_x')
    ), a
    H = a.get('hist', 0)
    S.Feeds.keep = None
    if a.get('drop_prefix'):
        meta = json.loads((S.D / 'meta.json').read_text())
        names = meta['cols'] + [f'nan_{c}' for c in meta['nan_cols']]
        bad = tuple(a['drop_prefix']) + tuple(f'nan_{x}' for x in a['drop_prefix'])
        S.Feeds.keep = np.array([i for i, c in enumerate(names) if not c.startswith(bad)])
    S.Feeds.x2, S.Feeds.x2_dir = True, x2_dir
    S.Feeds.nohist, S.Feeds.iid, S.Feeds.dom = False, 'iid' in a.get('hist_parts', '').split(','), False
    S.Feeds.dedup = dedup
    va = S.Feeds('val', bool(H))
    tr = S.Feeds('train', bool(H))
    if H:
        S.Feeds.extra_tokens = 1 + S.hist_cfg(a.get('hist_parts', ''), H)[0]
        va.E = S.load_emb_table('val', dev)
        tr.E = S.load_emb_table('train', dev)
    n2 = va.X2.shape[1]
    if zero_x2:
        tr.X2 = _Zeros(tr.X2.shape[0], n2)
    S.setup_groups('')
    at = va.X.shape[1] if S.Feeds.keep is None else len(S.Feeds.keep)
    F_in = at + n2 + S.gd_width()
    net = S.load_widened(run, 'model.pt', F_in, a, H, dev, va, n2, split=True, extra_parts=extra_parts)
    if init_split:
        net.load_state_dict(torch.load(init_split, map_location=dev, weights_only=True))
    xp = {id(p) for p in net._x2params}
    newp = [p for n_, p in net.named_parameters() if n_.startswith(('tact_', 'dd_'))]
    npi = {id(p) for p in newp}
    groups = [
        {'params': [p for p in net.parameters() if id(p) not in xp and id(p) not in npi], 'lr': lr},
        {'params': list(net._x2params), 'lr': lr * mult},
    ]
    mx = [lr, lr * mult]
    if newp:
        groups.append({'params': newp, 'lr': lr * new_mult})
        mx.append(lr * new_mult)
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=1e-4)
    sub = None
    if feed_half >= 0:
        import polars as pl

        hh = (pl.Series(tr.feed.astype(np.uint64)).hash(seed=23) % 1000).to_numpy()
        sub = np.flatnonzero((hh < 200) if feed_half == 0 else (hh >= 200))
        print(json.dumps({'feed_half': feed_half, 'feeds': int(len(sub)), 'of': int(len(tr.feed))}), flush=True)
    mix = None
    if mix_val > 0:
        if mix_arm in ('fwd50', 'fwd70'):
            early = np.load(
                Path(feeds_dir) / {'fwd50': 'feeds_early50.npy', 'fwd70': 'feeds_early70.npy'}[mix_arm]
            ).astype(np.int64)
        else:  # 11.11: foldK — ленты val всех фолдов, кроме K (разбивка как в x2ft: rng 42 по уникальным лентам) → OOF фолда K честен; all — весь val (для test)
            uf = np.unique(va.feed)
            fo_ = dict(zip(uf, np.random.default_rng(42).integers(0, 5, len(uf))))
            fo = np.array([fo_[x] for x in va.feed])
            early = (
                np.arange(len(va.feed)) if mix_arm == 'all' else np.flatnonzero(fo != int(mix_arm.replace('fold', '')))
            )
        mix = [(va, early, mix_val)]
        print(json.dumps({'mix_val': mix_val, 'mix_arm': mix_arm, 'val_feeds': int(len(early))}), flush=True)
    if x2_mask > 0:
        _g0, mrng = tr.get, np.random.default_rng(777 + seed)

        def _get_masked(idx, _g0=_g0):
            X, c, y, m, rows = _g0(idx)
            sel = mrng.random(X.shape[:2]) < x2_mask
            xs = X[..., at : at + n2]
            xs[sel] = 0.0
            X[..., at : at + n2] = xs
            return X, c, y, m, rows

        tr.get = _get_masked
        print(json.dumps({'x2_mask': x2_mask, 'x2_cols': [int(at), int(at + n2)]}), flush=True)
    nb_mix = sum(
        len(va.batches(budget, True, np.random.default_rng(seed + 2), subset=f2)) * r for _, f2, r in (mix or [])
    )
    nb = (len(tr.batches(budget, True, np.random.default_rng(seed + 1), subset=sub)) + nb_mix + 20) * epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, mx, total_steps=nb, pct_start=warm)
    feedrow = np.repeat(va.feed, va.n)
    tie = 1e-9 * np.random.default_rng(0).random(int(va.n.sum()))
    from metric import ndcg_per_feed

    nd = lambda s: round(float(ndcg_per_feed(feedrow, va.y, s + tie)[1]['ndcg'].mean()), 5)  # noqa: E731
    v0 = nd(S.predict(net, va, budget, dev))
    t0 = time.time()
    for ep in range(epochs):
        loss = S.train_steps(
            net,
            tr,
            budget,
            np.random.default_rng(seed + 100 * ep),
            opt,
            sched,
            dev,
            feeds=sub,
            loss_kind=a.get('loss', 'softmax'),
            mix=mix,
        )
    v1 = nd(S.predict(net, va, budget, dev))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), out)
    (out.with_suffix('.json')).write_text(
        json.dumps(
            {
                'run': str(run),
                'zero_x2': zero_x2,
                'lr': lr,
                'mult': mult,
                'budget': budget,
                'epochs': epochs,
                'init_split': init_split,
                'n2': n2,
                'at': at,
                'extra_parts': extra_parts,
                'dedup': dedup,
                'new_mult': new_mult,
                'feed_half': feed_half,
                'x2_mask': x2_mask,
                'mix_val': mix_val,
                'mix_arm': mix_arm if mix_val else '',
                'n_new': int(sum(p.numel() for p in newp)),
                'val_raw_before': v0,
                'val_raw_after': v1,
                'train_loss': round(loss, 4),
                's': round(time.time() - t0),
                'peak_gb': round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == 'cuda' else None,
            }
        )
    )
    print(
        'X2PRE_DONE',
        json.dumps(
            {
                'val_raw_before': v0,
                'val_raw_after': v1,
                'loss': round(loss, 4),
                's': round(time.time() - t0),
                'peak_gb': round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == 'cuda' else None,
            }
        ),
        flush=True,
    )


if __name__ == '__main__':
    main()
