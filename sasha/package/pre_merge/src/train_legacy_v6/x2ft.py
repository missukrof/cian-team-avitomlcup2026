"""Дообучение сети settf с X2 (признаки будущего M1) — голова на признаках будущего (08.11, gpu2). Рецепт ft5 (5 эп, lr 1e-4, budget 96000),
сеть расширяется на столбцы X2 с нулевым стартом (settf_h21.load_widened; x2-lr-mult ≠ 1 — X2 отдельной группой AdamW).
Обучение — на естественном X2 (nat); предсказание отложенных лент — дважды: с nat и с X2 «по горизонту test» (th).
Режимы: --fold k (OOF фолд rng42), --arm fwd50|fwd70 (обучение на ранних лентах, предсказание поздних), --fold -1 (весь val → test, nat).
Выход: <out>/<tag>/oof_fold{k}.npy и <out>/<tag>th/oof_fold{k}.npy; плечи <out>/tw/<tag>{,th}/{fwd50,fwd70}_A.npy; test <out>/<tag>/score_test.npy.
python cup/x2ft.py --run <net> --x2-nat DIR --x2-th DIR --fold 0 --mult 10 --tag x2m10 --out OUT
"""

import json
import os
import sys
from pathlib import Path

import click
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settf_h21 as S  # noqa: E402


def _widen(net, keep, F_full, dev):
    """09.11 ночь (v3 F5): как fat_train.widen_input, но поверх SplitLinear (X2): база получает [X_keep, всё после X], выброшенные столбцы X —
    отдельный nn.Parameter с нулевым стартом. Возвращает новые параметры."""
    import torch
    import torch.nn as nn

    drop = np.setdiff1d(np.arange(F_full), keep)

    class WideIn(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            of = getattr(base, 'out_features', None) or base.base.out_features
            self.register_buffer('kidx', torch.as_tensor(keep, dtype=torch.long, device=dev))
            self.register_buffer('didx', torch.as_tensor(drop, dtype=torch.long, device=dev))
            self.neww = nn.Parameter(torch.zeros(of, len(drop), device=dev))

        def forward(self, x):
            xk = torch.cat([x[..., self.kidx], x[..., F_full:]], -1)
            return self.base(xk) + x[..., self.didx] @ self.neww.t()

    net.inp[0] = WideIn(net.inp[0])
    net.skip = WideIn(net.skip)
    return [net.inp[0].neww, net.skip.neww]


def _llrd(net, groups, lr, g, L):
    """09.11 ночь: группы AdamW по слоям — enc.layers.<i> → lr·g^(L−1−i), голова (out, skip, cross, cross_out) → lr, прочее (вход, эмбеддинги,
    DIN, проекции) → lr·g^L; параметры X2 (net._x2params) остаются в своей группе lr·mult."""
    names = {id(p): n for n, p in net.named_parameters()}
    xp = {id(p) for p in getattr(net, '_x2params', [])}

    def fac(n):
        if n.startswith(('out.', 'skip.', 'cross.', 'cross_out.')):
            return 1.0
        if n.startswith('enc.layers.'):
            return g ** (L - 1 - int(n.split('.')[2]))
        return g**L

    keep, by = [], {}
    for gr in groups:
        xs = [p for p in gr['params'] if id(p) in xp]
        if xs:
            keep.append(dict(gr, params=xs))
        for p in gr['params']:
            if id(p) not in xp:
                by.setdefault(fac(names[id(p)]), []).append(p)
    out = keep + [{'params': v, 'lr': lr * f} for f, v in sorted(by.items())]
    print(json.dumps({'llrd': g, 'groups': [[round(gr['lr'] / lr, 4), len(gr['params'])] for gr in out]}), flush=True)
    return out


@click.command()
@click.option('--run', type=click.Path(path_type=Path), required=True)
@click.option('--x2-nat', required=True)
@click.option('--x2-th', default='')
@click.option(
    '--x2-train', default='', help='X2 для обучения (по умолчанию --x2-nat); напр. th — сеть учится на коротком будущем'
)
@click.option('--fold', type=int, default=0)
@click.option('--arm', default='', help='fwd50 | fwd70 (вместо фолда)')
@click.option('--feeds-dir', default='')
@click.option('--mult', type=float, default=10.0)
@click.option('--epochs', type=int, default=5)
@click.option('--lr', type=float, default=1e-4)
@click.option('--budget', type=int, default=96000)
@click.option('--tag', required=True)
@click.option(
    '--x2-mode',
    type=click.Choice(['input', 'head', 'both']),
    default='input',
    help='input — X2 во вход сети (inp[0]/skip); head — отдельная голова на X2 (логит = сеть + голова), X2 во вход не идут; both — оба',
)
@click.option('--head-lr', type=float, default=1e-3)
@click.option(
    '--mix-th',
    type=float,
    default=0.0,
    help='P > 0: на каждой эпохе каждая лента val получает X2 th с вероятностью P (иначе nat) — учит короткий горизонт',
)
@click.option(
    '--init-split',
    default='',
    help='split-state_dict после x2pre.py (эпоха на train с X2) — грузится в расширенную сеть (нужен --mult ≠ 1)',
)
@click.option('--head-dim', type=int, default=64)
@click.option('--seed', 'ft_seed', type=int, default=0, help='сид дообучения (порядок батчей, dropout); 0 — как раньше')
@click.option(
    '--widen/--no-widen',
    default=False,
    help='09.11 ночь (v3 F5): сеть с drop_prefix — на ft вернуть сдвинутые столбцы X с нулевыми весами (как mlm_train / fat_train --widen)',
)
@click.option(
    '--llrd',
    type=float,
    default=1.0,
    help='09.11 ночь: послойный lr — слой i (с 0 снизу) lr·γ^(L−1−i), вход/эмбеддинги lr·γ^L, голова (out, skip, DCN) — lr; X2 — lr·mult',
)
@click.option('--out', type=click.Path(path_type=Path), required=True)
def main(
    run,
    x2_nat,
    x2_th,
    x2_train,
    fold,
    arm,
    feeds_dir,
    mult,
    epochs,
    lr,
    budget,
    tag,
    x2_mode,
    head_lr,
    head_dim,
    mix_th,
    init_split,
    ft_seed,
    widen,
    llrd,
    out,
):
    import torch

    dev = torch.device(os.environ.get('SETTF_DEV', 'cuda'))
    S._tf32()
    a = json.loads((run / 'args.json').read_text())
    assert not a.get('x2') and not a.get('keep_cols') and not a.get('dom') and not a.get('no_x'), (
        a
    )  # 09.11 ночь: group_drop разрешён (Р1)
    S.Feeds.keep = None
    if a.get('drop_prefix'):  # dX_flip / dX_item: те же столбцы, что в их ft (settf_h21.finetune)
        meta = json.loads((S.D / 'meta.json').read_text())
        names = meta['cols'] + [f'nan_{c}' for c in meta['nan_cols']]
        bad = tuple(a['drop_prefix']) + tuple(f'nan_{x}' for x in a['drop_prefix'])
        S.Feeds.keep = np.array([i for i, c in enumerate(names) if not c.startswith(bad)])
    H = a.get('hist', 0)
    S.Feeds.x2, S.Feeds.x2_dir = True, (x2_train or x2_nat)
    S.Feeds.nohist, S.Feeds.iid, S.Feeds.dom = False, 'iid' in a.get('hist_parts', '').split(','), False
    va = S.Feeds('val', bool(H))
    if H:
        S.Feeds.extra_tokens = 1 + S.hist_cfg(a.get('hist_parts', ''), H)[0]
        va.E = S.load_emb_table('val', dev)
    S.setup_groups(
        a.get('group_drop', ''), indep=bool(a.get('group_drop_indep', False))
    )  # 09.11 ночь: Р1 — флаги групп во входе, выброс групп на ft (как finetune Р1)
    S.Feeds._gd_rng = np.random.default_rng(54321 + fold + 1000 * ft_seed)
    S.SDEPTH = 0.0  # 09.11 ночь: ft и инференс — все слои (веса SDEnc грузятся в обычный энкодер)
    F_in = (va.X.shape[1] if S.Feeds.keep is None else len(S.Feeds.keep)) + va.X2.shape[1] + S.gd_width()
    at, n2 = F_in - va.X2.shape[1] - S.gd_width(), va.X2.shape[1]
    if x2_mode == 'head':  # базовая сеть без X2 во входе; X2 только в голову
        base = S.make_net(
            F_in - n2, a['d'], a['layers'], a['heads'], a['dropout'], H, a.get('hist_parts', 'user,hist,cand')
        ).to(dev)
        base.load_state_dict(torch.load(run / 'model.pt', map_location=dev, weights_only=True))
    else:
        base = S.load_widened(run, 'model.pt', F_in, a, H, dev, va, n2, split=mult != 1.0)
        if init_split:
            assert mult != 1.0
            base.load_state_dict(torch.load(init_split, map_location=dev, weights_only=True))
    if (
        widen
    ):  # F5: после загрузки x2pre — вход на все столбцы X; новые столбцы — нулевые веса (выход на старте не меняется)
        assert x2_mode == 'input' and S.Feeds.keep is not None and not a.get('group_drop'), (
            '--widen: только input, сеть с drop_prefix, без group_drop'
        )
        keep_arr = S.Feeds.keep
        S.Feeds.keep = None
        F_full = va.X.shape[1]
        newp = _widen(base, keep_arr, F_full, dev)
        print(
            json.dumps(
                {
                    'widen': True,
                    'F_full': int(F_full),
                    'keep': int(len(keep_arr)),
                    'new_cols': int(F_full - len(keep_arr)),
                }
            ),
            flush=True,
        )
    if x2_mode == 'input':
        net = base
        hp = {
            id(p)
            for m_ in (getattr(net, 'out', None), getattr(net, 'skip', None), getattr(net, 'cross_out', None))
            if m_ is not None
            for p in m_.parameters()
        }
        groups = [
            {'params': [p for p in net.parameters() if id(p) not in hp], 'lr': lr},
            {'params': [p for p in net.parameters() if id(p) in hp], 'lr': lr},
        ]
        groups = [g for g in S.opt_groups(net, groups, lr, mult) if g['params']]
        if llrd < 1:
            groups = _llrd(net, groups, lr, llrd, a['layers'])
    else:

        class HeadNet(torch.nn.Module):
            """логит = сеть(x [без X2 при head]) + голова(X2); последний слой головы с нулевым стартом → на старте логиты = сети"""

            def __init__(self):
                super().__init__()
                self.base = base
                self.head = torch.nn.Sequential(
                    torch.nn.Linear(n2, head_dim), torch.nn.GELU(), torch.nn.Linear(head_dim, 1)
                )
                torch.nn.init.zeros_(self.head[2].weight)
                torch.nn.init.zeros_(self.head[2].bias)

            def forward(self, x, c, mask, hb=None):
                x2 = x[..., at : at + n2]
                xb = torch.cat([x[..., :at], x[..., at + n2 :]], -1) if x2_mode == 'head' else x
                return self.base(xb, c, mask, hb) + self.head(x2).squeeze(-1)

        net = HeadNet().to(dev)
        xp = {id(p) for p in getattr(base, '_x2params', [])}
        groups = [
            {'params': [p for p in base.parameters() if id(p) not in xp], 'lr': lr},
            {'params': [p for p in base.parameters() if id(p) in xp], 'lr': lr * mult},
            {'params': list(net.head.parameters()), 'lr': head_lr},
        ]
        groups = [g for g in groups if g['params']]
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=1e-4)
    if arm:
        e, l_ = ('early50', 'late50') if arm == 'fwd50' else ('early70', 'late30')
        tr_idx = np.load(Path(feeds_dir) / f'feeds_{e}.npy').astype(np.int64)
        te_idx = np.load(Path(feeds_dir) / f'feeds_{l_}.npy').astype(np.int64)
        rng = np.random.default_rng(0 + 1000 * ft_seed)
    else:
        uf = np.unique(va.feed)
        fo_ = dict(zip(uf, np.random.default_rng(42).integers(0, 5, len(uf))))
        fo = np.array([fo_[x] for x in va.feed])
        tr_idx = np.flatnonzero(fo != fold) if fold >= 0 else np.arange(len(va.feed))
        te_idx = np.flatnonzero(fo == fold) if fold >= 0 else None
        rng = np.random.default_rng(fold + 1 + 1000 * ft_seed)
    if ft_seed:
        torch.manual_seed(12345 + fold + 1000 * ft_seed)
        torch.cuda.manual_seed_all(12345 + fold + 1000 * ft_seed)
    if mix_th > 0:

        class MixX2:
            """X2 val: по каждой ленте nat или th (маска строк задаётся на эпоху)"""

            def __init__(self, nat, th, mask):
                self.nat, self.th, self.mask, self.shape, self.dtype = nat, th, mask, nat.shape, nat.dtype

            def __getitem__(self, idx):
                i = np.asarray(idx)
                return np.where(self.mask[i][:, None], self.th[i], self.nat[i])

        x2n = np.load(Path(x2_nat) / 'val_X2.npy', mmap_mode='r')
        x2t = np.load(Path(x2_th) / 'val_X2.npy', mmap_mode='r')
        fr = np.repeat(np.arange(len(va.n)), va.n)
    for ep in range(epochs):
        if mix_th > 0:
            pick = np.random.default_rng(777 + 1000 * ft_seed + 31 * ep + (fold + 1) * 7).random(len(va.n)) < mix_th
            va.X2 = MixX2(x2n, x2t, pick[fr])
        loss = S.train_steps(
            net, va, budget, rng, opt, None, dev, feeds=tr_idx, loss_kind=a.get('loss', 'softmax'), ssl=None
        )
        print(json.dumps({'tag': tag, 'fold': fold, 'arm': arm, 'epoch': ep + 1, 'loss': round(loss, 4)}), flush=True)
    if te_idx is None:
        S.Feeds.x2_dir = x2_nat  # test — всегда естественный X2 (th-версии для test нет)
        te = S.Feeds('test', bool(H))
        te.X2 = np.load(Path(x2_nat) / 'test_X2.npy', mmap_mode='r')
        if H:
            te.E = S.load_emb_table('test', dev)
        (out / tag).mkdir(parents=True, exist_ok=True)
        np.save(out / tag / 'score_test.npy', S.predict(net, te, budget, dev))
        print('DONE test', flush=True)
        return
    rows = np.concatenate([np.arange(va.off[i], va.off[i + 1]) for i in te_idx])
    for suf, d in (('', x2_nat), ('th', x2_th)):
        if not d:
            continue
        va.X2 = np.load(Path(d) / 'val_X2.npy', mmap_mode='r')
        s = S.predict(net, va, budget, dev, feeds=te_idx)
        if arm:
            p = out / 'tw' / f'{tag}{suf}'
            p.mkdir(parents=True, exist_ok=True)
            np.save(p / f'{arm}_A.npy', np.stack([rows.astype(np.float64), s[rows]]))
        else:
            p = out / f'{tag}{suf}'
            p.mkdir(parents=True, exist_ok=True)
            np.save(p / f'oof_fold{fold}.npy', np.stack([rows.astype(np.float64), s[rows]]))
    print('DONE', tag, fold, arm, flush=True)


if __name__ == '__main__':
    main()
