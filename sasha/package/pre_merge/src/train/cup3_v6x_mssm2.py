"""cup3: трансформеры для ранжирования кандидатов ленты. Один файл: модель, обучение на train,
дообучение на val (ранний день -> проверка на позднем и наоборот), предсказания test.

Протокол (--stage all):
  1) pre: обучение на train, EMA весов -> pre.pt; предсказания без дообучения val_zs.npy, test_zs.npy
  2) ft:  дообучение на раннем дне val -> проверка на позднем (честное число); на позднем -> проверка на раннем;
          вместе это val_oof.npy; дообучение на всём val -> final.pt, test_ft.npy
"""

import argparse, os, sys, time, math, json
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import ndcg_feeds, val_split, emb_table, load
from data import Part, load_emb, make_batch, bucket_batches


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--stage', default='all')  # pre | ft | all
    p.add_argument('--arch', default='xdec')  # xdec | point | joint
    p.add_argument('--d', type=int, default=256)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--le', type=int, default=2)  # слоёв энкодера истории
    p.add_argument('--ld', type=int, default=3)  # слоёв декодера кандидатов
    p.add_argument('--ff', type=int, default=4)
    p.add_argument('--drop', type=float, default=0.1)
    p.add_argument('--hcap', type=int, default=256)
    p.add_argument('--loss', default='sm')  # sm | bce | lam | комбинации через +
    p.add_argument('--bias', type=int, default=1)  # смещение внимания по близости сырых эмбеддингов
    p.add_argument('--xfeat', type=int, default=1)  # явные признаки близости в токене кандидата
    p.add_argument('--epochs', type=float, default=2)
    p.add_argument('--bs', type=int, default=256)
    p.add_argument('--tok', type=int, default=0)  # бюджет токенов на батч (0 = без ограничения)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--wd', type=float, default=0.05)
    p.add_argument('--warm', type=int, default=1000)
    p.add_argument('--ema', type=float, default=0.999)
    p.add_argument('--train_lo', type=int, default=0)
    p.add_argument(
        '--day_min', type=int, default=0
    )  # учить только на лентах train с днём (ts // 86400) >= day_min (проверка «свежести»)
    p.add_argument('--train_feeds', type=int, default=0)  # 0 = все
    p.add_argument('--eval_every', type=int, default=2000)
    p.add_argument('--ft_epochs', type=int, default=4)
    p.add_argument('--ft_lr', type=float, default=1e-4)
    p.add_argument('--ft_bs', type=int, default=64)
    p.add_argument('--ft_drop', type=float, default=-1)
    p.add_argument('--ckpt', default='')
    p.add_argument('--dev', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--out', default='./runs')
    p.add_argument('--val_feeds', type=int, default=0)  # для отладки: меньше лент val
    p.add_argument('--no_test', type=int, default=0)
    p.add_argument(
        '--pop', type=int, default=0
    )  # межленточные признаки: 6 — счётчики, 14 — счётчики и совместная встречаемость
    p.add_argument('--mw', type=int, default=0)  # веса лент train под распределение длин лент test
    p.add_argument(
        '--pop_drop', type=float, default=0
    )  # аугментация: доля кандидатов, у которых межленточные признаки обнуляются
    p.add_argument(
        '--pop_split', type=str, default=''
    )  # v6 19.11: раздельное обнуление двух блоков счётчиков (показы+клики = кол. 0–1, истории = кол. 2–5) вместо --pop_drop. «b_both,b_show,b_hist,b_none,s_drop,h_drop»: у строк с обоими блоками — вероятности оставить оба / только показы / только историю / ничего; у строк только с показами — вероятность скрыть их; только с историей — скрыть её. Нужно --pop 6
    p.add_argument(
        '--pop_drop_n', type=int, default=0
    )  # v6h 20.11: --pop_drop обнуляет только первые N столбцов межленточных признаков (0 = все, как раньше). Для --pop 10: N=6 — счётчики товара гасятся, счётчики кластера остаются (на test они есть у всех)
    p.add_argument(
        '--aux_w', type=float, default=0.0
    )  # вспомогательная задача «порядок показа прода»: голова2 + попарная логистическая по pos (только train)
    p.add_argument(
        '--aux_kind', default='pair'
    )  # E4 16.11 (от v4): pair — попарная логистическая по pos (n9); list — кросс-энтропия с целью softmax(-pos/aux_tau)
    p.add_argument('--aux_tau', type=float, default=10.0)
    p.add_argument(
        '--cat_w', type=float, default=0.0
    )  # E1 16.11: вспом. задача «категория клика» по состоянию пользователя (токен пользователя после энкодера истории):
    p.add_argument(
        '--cat_oc', type=float, default=1.0
    )  #   CE по 54 категориям кликнутых + cat_oc·BCE «в ленте есть клик вне категорий истории»; только train (есть pos)
    p.add_argument('--pal', type=int, default=0)  # башня позиции: смещение от pos в train, на val/test отбрасывается
    p.add_argument('--pal_drop', type=float, default=0)  # доля лент train, обучаемых без башни позиции
    p.add_argument(
        '--cdrop', type=float, default=0
    )  # аугментация: доля отрицательных кандидатов, выбрасываемых из ленты (до)
    p.add_argument('--hdrop', type=float, default=0)  # аугментация: обрезка хвоста истории (доля, до)
    p.add_argument('--cbias', type=int, default=0)  # смещение самовнимания кандидатов по их взаимной близости
    p.add_argument('--tfeat', type=int, default=0)  # час суток и день недели в токене пользователя
    p.add_argument('--mem_frac', type=float, default=0)  # доля памяти карты на процесс (0 = без ограничения)
    p.add_argument(
        '--pl', default=''
    )  # псевдоразметка при дообучении: имя смеси-учителя (submissions/<имя>_val.npy, _test.npy)
    p.add_argument('--pl_T', type=float, default=2.0)  # множитель z-скоров учителя перед softmax
    p.add_argument('--pl_w', type=float, default=1.0)  # вес лент с мягкими метками
    p.add_argument(
        '--pl_val', type=int, default=1
    )  # добавлять ленты другого дня val с мягкими метками (при честной проверке)
    p.add_argument(
        '--hold', type=int, default=0
    )  # отложенные ленты train (с hold_lo) — точная оценка вариантов, в обучении не участвуют
    p.add_argument('--hold_lo', type=int, default=3000000)
    p.add_argument('--imlp', type=int, default=0)  # башня товара: MLP вместо линейной проекции эмбеддинга
    p.add_argument(
        '--had', type=int, default=0
    )  # поэлементные произведения эмбеддинга кандидата с пользователем и средними истории
    p.add_argument(
        '--lsim', type=int, default=0
    )  # K обучаемых проекций эмбеддинга (128 -> 32): близость кандидата к событию истории в каждой — в смещение внимания
    p.add_argument(
        '--lsf', type=int, default=0
    )  # сводки обучаемых близостей (максимум, среднее, с затуханием по давности) в признаках кандидата
    p.add_argument(
        '--emb_compact', type=int, default=0
    )  # таблица эмбеддингов только для товаров загруженных лент (экономит ~7 ГБ карты на коротких прогонах)
    p.add_argument(
        '--data_dev', default=''
    )  # где лежат данные: '' — на устройстве модели; cpu — в оперативке, на карту уходят только батчи (для карт 11–24 ГБ)
    p.add_argument(
        '--fp16', type=int, default=0
    )  # autocast float16 + GradScaler вместо bfloat16 (карты без bf16, напр. 2080 Ti)
    p.add_argument(
        '--dbg_fp16', type=int, default=0
    )  # 16.11: N>0 — N шагов отладки fp16 (масштаб, неконечные выходы модулей и градиенты), затем выход
    p.add_argument(
        '--no_amp', type=int, default=0
    )  # 16.11: 1 = без autocast, всё в fp32 (E4 в fp16 на 2080 Ti развалился: val 0,28)
    p.add_argument('--etsim', type=int, default=0)  # максимум близости к событиям истории каждого типа (10 типов)
    p.add_argument(
        '--ips', type=float, default=0
    )  # E2 16.11: веса кликов train 1/P(просмотр | pos) в степени ips (кривая CTR по позиции без последнего кандидата ленты), только train
    p.add_argument('--ips_cap', type=float, default=5.0)  # потолок веса до нормировки (среднее по кликам = 1)
    p.add_argument(
        '--tailw', type=float, default=1.0
    )  # v6 H6: вес «хвостового» клика train в softmax (последний клик ленты, после которого <= tailk кандидатов); 1 = как раньше, 0 = убрать
    p.add_argument('--tailk', type=int, default=2)
    p.add_argument(
        '--aux_clean', type=int, default=0
    )  # v6: цель головы порядка только по кандидатам выше последнего клика ленты (без хвоста, где лента кончается у клика)
    p.add_argument(
        '--aux_cat', type=float, default=0.0
    )  # v6 19.11: вес вспомогательной задачи «порядок прода ВНУТРИ категории» (отдельная голова3). По открытой статье Авито
    p.add_argument(
        '--aux_ctau', type=float, default=3.0
    )  #   ленту собирает блендер: категория выбирается случайно по интересам, внутри категории — порядок модели прода. Цель: softmax(-ранг в категории / aux_ctau)
    p.add_argument(
        '--mix_val', type=int, default=0
    )  # v6: подмешивать ленты val в обучение на train: 1 — ранняя половина (честная проверка на поздней), 2 — весь val (для test)
    p.add_argument('--mix_every', type=int, default=20)  #   один шаг по батчу val после каждых mix_every шагов train
    p.add_argument('--mix_bs', type=int, default=64)
    p.add_argument(
        '--ssl_w', type=float, default=0.0
    )  # v6: самообучение на историях — восстановление замаскированных событий (свой вариант): вес потери
    p.add_argument('--ssl_rate', type=float, default=0.15)  #   доля замаскированных событий истории
    p.add_argument(
        '--ssl_temp', type=float, default=0.07
    )  #   температура контрастной потери (отрицательные — другие замаскированные события батча)
    p.add_argument('--ssl_every', type=int, default=1)  #   потеря по историям батча train — каждые ssl_every шагов
    p.add_argument(
        '--ssl_vt', type=int, default=0
    )  #   каждые ssl_vt шагов — ещё и батч историй val/test (0 = не брать)
    p.add_argument('--ssl_bs', type=int, default=256)
    p.add_argument(
        '--ssl_pre', type=int, default=0
    )  # v6 19.11: отдельный этап самообучения на историях ДО обучения ранжированию (шагов; 0 = нет). Помещается в 11 ГБ: один проход энкодера
    p.add_argument('--ssl_pre_lr', type=float, default=5e-4)
    p.add_argument('--ssl_pre_tr', type=float, default=0.5)
    p.add_argument(
        '--pre_lr_mult', type=float, default=1.0
    )  # v6 19.11: множитель lr основного обучения для частей, обученных на этапе --ssl_pre (энкодер истории, проекции товара/пользователя, эмбеддинги типов и мест)  #   доля батчей из историй train (остальное val : test = 1 : 2)
    p.add_argument(
        '--ssl_cap', type=int, default=6000
    )  #   сколько замаскированных событий батча идёт в контрастную потерю (меньше — меньше памяти карты)
    p.add_argument(
        '--fssl_w', type=float, default=0.0
    )  # v6i 20.11 (карта H4): самообучение на кандидатах — у доли кандидатов лент val/test скрываются f1..f5, сеть восстанавливает их по выходу декодера; вес потери
    p.add_argument('--fssl_rate', type=float, default=0.3)  #   доля кандидатов ленты со скрытыми признаками
    p.add_argument(
        '--fssl_vt', type=int, default=8
    )  #   каждые fssl_vt шагов — батч лент val/test (val : test = 1 : 2); меток не использует
    p.add_argument('--fssl_bs', type=int, default=48)  #   лент в таком батче
    p.add_argument(
        '--x2', type=int, default=0
    )  # v6j 20.11: число столбцов признаков будущих показов товара (X2, recheck/main/p72_x2_prep.py: 37); вход кандидата, нулевой старт
    p.add_argument(
        '--x2_dir', default=os.environ.get('CUP3_X2', './data/x2_37')
    )  #   каталог: val_x2.npy, test_x2.npy, train_x2_d1113.npy, train_feeds_d1113.npy
    p.add_argument(
        '--x2_epochs', type=float, default=2
    )  #   этап --stage x2: готовая сеть (--ckpt pre.pt) доучивается на лентах train дней 11–13, где X2 посчитаны (прореженные, как плотность test)
    p.add_argument('--x2_lr', type=float, default=1e-4)  #   lr этапа (у новых параметров X2 — × x2_mult)
    p.add_argument('--x2_mult', type=float, default=3.0)
    p.add_argument(
        '--x2_zero', type=int, default=0
    )  #   контроль: то же доучивание с нулевыми X2 (отделяет сигнал будущего от «ещё эпохи на свежих днях»)
    p.add_argument('--x2_warm', type=int, default=300)
    p.add_argument(
        '--x2_all', type=int, default=0
    )  # v6k: этап x2 — доучивать на всех лентах train (нужен train_x2_all_i8.npy), а не только на днях 11–13
    p.add_argument(
        '--x2_drop', type=float, default=0.0
    )  # v6k: аугментация при обучении с нуля — доля лент батча, у которых X2 обнуляются целиком («признаков нет»)
    p.add_argument('--cf', type=int, default=0)  # gemini: v7 causal collaborative filtering + istat features (24 cols)
    p.add_argument('--cf_dir', default='./data/cf18')
    p.add_argument('--cf_drop', type=float, default=0.0)  # gemini: row-level dropout of CF features during training
    p.add_argument('--prand_path', default='')  # lever1: p_random_fixed.npy feed weights
    p.add_argument(
        '--plr', type=int, default=0
    )  # v6x: K learnable frequencies for PLR numerical embeddings (0 = standard MLP)
    p.add_argument('--plr_sigma', type=float, default=0.3)
    p.add_argument('--henc', default='tf')  # v6x: history encoder: 'tf' (Transformer) | 'gru' (fp32 BiGRU + residual)
    return p.parse_args()


class MHA(nn.Module):
    def __init__(s, d, nh, drop):
        super().__init__()
        s.nh, s.drop = nh, drop
        s.q, s.k, s.v, s.o = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)

    def forward(s, x, mem, am):
        B, Lq, D = x.shape
        Lm, nh = mem.shape[1], s.nh
        q = s.q(x).view(B, Lq, nh, D // nh).transpose(1, 2)
        k = s.k(mem).view(B, Lm, nh, D // nh).transpose(1, 2)
        v = s.v(mem).view(B, Lm, nh, D // nh).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=am.to(q.dtype), dropout_p=s.drop if s.training else 0.0)
        return s.o(y.transpose(1, 2).reshape(B, Lq, D))


class Block(nn.Module):
    def __init__(s, d, nh, ff, drop, cross, selfa):
        super().__init__()
        s.ca = MHA(d, nh, drop) if cross else None
        s.sa = MHA(d, nh, drop) if selfa else None
        s.n1 = nn.LayerNorm(d) if cross else None
        s.n2 = nn.LayerNorm(d) if selfa else None
        s.n3 = nn.LayerNorm(d)
        s.ff = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Dropout(drop), nn.Linear(ff * d, d))
        s.dp = nn.Dropout(drop)

    def forward(s, x, am_self, mem=None, am_cross=None):
        if s.ca is not None:
            x = x + s.dp(s.ca(s.n1(x), mem, am_cross))
        if s.sa is not None:
            h = s.n2(x)
            x = x + s.dp(s.sa(h, h, am_self))
        return x + s.dp(s.ff(s.n3(x)))


class DCNLayer(nn.Module):
    """Low-rank DCN-v2 explicit multiplicative feature-crossing layer."""

    def __init__(s, d, rank=80, drop=0.0):
        super().__init__()
        s.ln = nn.LayerNorm(d)
        s.v = nn.Linear(d, rank, bias=False)
        s.u = nn.Linear(rank, d)
        s.dp = nn.Dropout(drop)
        nn.init.zeros_(s.u.weight)
        nn.init.zeros_(s.u.bias)

    def forward(s, x, x0):
        return x + s.dp(x0 * s.u(F.gelu(s.v(s.ln(x)))))


class SetMixBlock(nn.Module):
    """Attention-free multi-scale feed + local-competitor + same-category SwiGLU context mixer."""

    def __init__(s, d, drop=0.0):
        super().__init__()
        s.ln = nn.LayerNorm(d)
        s.w_g = nn.Linear(5 * d, 2 * d)
        s.w_v = nn.Linear(5 * d, 2 * d)
        s.out = nn.Linear(2 * d, d)
        s.dp = nn.Dropout(drop)
        nn.init.zeros_(s.out.weight)
        nn.init.zeros_(s.out.bias)

    def forward(s, x, cm, w_sim, w_cat):
        h = s.ln(x)
        mf = cm.float()[..., None]
        cnt = mf.sum(1, keepdim=True).clamp(min=1.0)
        m_all = (h * mf).sum(1, keepdim=True) / cnt
        mx_all = h.masked_fill(~cm[..., None], -1e4).max(1, keepdim=True).values
        m_sim = torch.bmm(w_sim.to(h.dtype), h)
        m_cat = torch.bmm(w_cat.to(h.dtype), h)
        ctx = torch.cat([h, h - m_all, h - m_sim, h - m_cat, mx_all - h], -1)
        return x + s.dp(s.out(F.silu(s.w_g(ctx)) * s.w_v(ctx)))


class RankConvUNet1D(nn.Module):
    """Multi-scale 1D-Conv UNet operating on candidates sorted by preliminary rank (zero candidate self-attention)."""

    def __init__(s, d, drop=0.0):
        super().__init__()
        s.ln = nn.LayerNorm(d)
        s.enc1 = nn.Sequential(
            nn.Conv1d(d, d, 5, padding=2),
            nn.GroupNorm(8, d),
            nn.GELU(),
            nn.Conv1d(d, d, 5, padding=2),
            nn.GroupNorm(8, d),
            nn.GELU(),
        )
        s.down1 = nn.Conv1d(d, d, 3, stride=2, padding=1)
        s.enc2 = nn.Sequential(
            nn.Conv1d(d, d, 5, padding=2),
            nn.GroupNorm(8, d),
            nn.GELU(),
            nn.Conv1d(d, d, 5, padding=2),
            nn.GroupNorm(8, d),
            nn.GELU(),
        )
        s.down2 = nn.Conv1d(d, d, 3, stride=2, padding=1)
        s.mid = nn.Sequential(
            nn.Conv1d(d, d, 5, padding=2),
            nn.GroupNorm(8, d),
            nn.GELU(),
            nn.Conv1d(d, d, 5, padding=2),
            nn.GroupNorm(8, d),
            nn.GELU(),
        )
        s.dec2 = nn.Sequential(nn.Conv1d(2 * d, d, 5, padding=2), nn.GroupNorm(8, d), nn.GELU())
        s.dec1 = nn.Sequential(nn.Conv1d(2 * d, d, 5, padding=2), nn.GroupNorm(8, d), nn.GELU())
        s.out = nn.Linear(d, d)
        s.dp = nn.Dropout(drop)
        nn.init.zeros_(s.out.weight)
        nn.init.zeros_(s.out.bias)

    def forward(s, x, cm, order_scores):
        B, M, D = x.shape
        # Sort valid candidates descending by preliminary score; padded positions go to the end
        key = order_scores.detach().float().masked_fill(~cm, -1e9)
        idx = torch.argsort(key, dim=1, descending=True)
        inv = torch.argsort(idx, dim=1)
        xs = torch.gather(s.ln(x), 1, idx.unsqueeze(-1).expand(-1, -1, D))
        ms = torch.gather(cm, 1, idx)
        xs = xs * ms.unsqueeze(-1).to(xs.dtype)
        # Pad M to multiple of 4 (min 4)
        pad = (4 - (M % 4)) % 4
        if M + pad < 4:
            pad = 4 - M
        xt = xs.transpose(1, 2)  # (B, D, M)
        if pad > 0:
            xt = F.pad(xt, (0, pad))
        e1 = s.enc1(xt)
        e2 = s.enc2(s.down1(e1))
        m = s.mid(s.down2(e2))
        u2 = F.interpolate(m, size=e2.shape[-1], mode='nearest')
        d2 = s.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-1], mode='nearest')
        d1 = s.dec1(torch.cat([u1, e1], dim=1))
        if pad > 0:
            d1 = d1[:, :, :M]
        ys = d1.transpose(1, 2) * ms.unsqueeze(-1).to(d1.dtype)
        y = torch.gather(ys, 1, inv.unsqueeze(-1).expand(-1, -1, D))
        return x + s.dp(s.out(y))


def _pscan(a, b):
    """Exact parallel associative scan for h_t = a_t * h_{t-1} + b_t in O(log M) parallel GPU steps."""
    M = a.shape[1]
    shift = 1
    while shift < M:
        a_prev = a[:, :-shift]
        b_prev = b[:, :-shift]
        a_cur = a[:, shift:]
        b_cur = b[:, shift:]
        a = torch.cat([a[:, :shift], a_cur * a_prev], dim=1)
        b = torch.cat([b[:, :shift], a_cur * b_prev + b_cur], dim=1)
        shift <<= 1
    return b


class HyperMarketBlock(nn.Module):
    """Differentiable Sub-Market Hypergraph (K=12 latent sub-markets) with inter-market message passing."""

    def __init__(s, d, n_markets=12, drop=0.0):
        super().__init__()
        s.k = n_markets
        s.ln = nn.LayerNorm(d)
        s.assign = nn.Linear(d, n_markets)
        s.m_in = nn.Linear(d + 1, d)
        s.m_attn = nn.MultiheadAttention(d, num_heads=4, dropout=drop, batch_first=True)
        s.m_norm = nn.LayerNorm(d)
        s.out = nn.Sequential(nn.Linear(3 * d + 1, d), nn.GELU(), nn.Linear(d, d))
        s.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        s.dp = nn.Dropout(drop)
        nn.init.zeros_(s.out[2].weight)
        nn.init.zeros_(s.out[2].bias)

    def forward(s, x, cm):
        B, M, D = x.shape
        h = s.ln(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            hf = h.float()
            cm_f = cm.float().unsqueeze(-1)  # (B, M, 1)
            logits = s.assign(h).float().clamp(-20.0, 20.0)
            A = F.softmax(logits, dim=-1) * cm_f  # (B, M, K)
            nk = A.sum(dim=1, keepdim=True)  # (B, 1, K)
            mu_k = torch.bmm(A.transpose(1, 2), hf) / nk.transpose(1, 2).clamp(min=1e-4)  # (B, K, D)
            dens_k = torch.log1p(nk.transpose(1, 2))  # (B, K, 1)
            mk = s.m_in(torch.cat([mu_k, dens_k], -1).to(x.dtype))
            mk2, _ = s.m_attn(mk, mk, mk, need_weights=False)
            mk = s.m_norm(mk + mk2).float()
            mu_hat = torch.bmm(A, mk)  # (B, M, D)
            dens_i = torch.bmm(A, dens_k)  # (B, M, 1)
            feat = torch.cat([hf, hf - mu_hat, hf * mu_hat, dens_i], -1).to(x.dtype)
        x = x + s.dp(s.out(feat))
        out = x + s.dp(s.ff(x))
        return (out, A) if getattr(s, 'ret_a', False) else out


class BiSelectiveSSM(nn.Module):
    """Bidirectional Mamba-style Selective State-Space Scan along sorted candidates (O(M log M) parallel scan)."""

    def __init__(s, d, drop=0.0):
        super().__init__()
        s.ln = nn.LayerNorm(d)
        s.gate_f = nn.Linear(2 * d, d)
        s.in_f = nn.Linear(d, d)
        s.gate_b = nn.Linear(2 * d, d)
        s.in_b = nn.Linear(d, d)
        s.out = nn.Linear(2 * d, d)
        s.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        s.dp = nn.Dropout(drop)
        nn.init.constant_(s.gate_f.bias, 1.5)
        nn.init.constant_(s.gate_b.bias, 1.5)
        nn.init.zeros_(s.out.weight)
        nn.init.zeros_(s.out.bias)

    def forward(s, x, cm, sort_key):
        B, M, D = x.shape
        key = sort_key.detach().float().masked_fill(~cm, -1e9)
        idx = key.argsort(dim=1, descending=True)
        inv = idx.argsort(dim=1)
        hs = torch.gather(s.ln(x), 1, idx.unsqueeze(-1).expand(-1, -1, D))
        ms = torch.gather(cm, 1, idx)
        with torch.autocast(device_type=x.device.type, enabled=False):
            hf = hs.float()
            mf = ms.float().unsqueeze(-1)
            # Forward selective scan (top-to-bottom anchor & attention fatigue)
            df_f = torch.cat([torch.zeros_like(hf[:, :1]), hf[:, 1:] - hf[:, :-1]], dim=1)
            af = torch.sigmoid(s.gate_f(torch.cat([hf, df_f], -1).to(x.dtype)).float().clamp(-15.0, 15.0)) * mf
            bf = (1.0 - af) * s.in_f(hs).float() * mf
            yf = _pscan(af, bf) * mf
            # Backward selective scan (bottom-to-top opportunity cost)
            hr = torch.flip(hf, [1])
            mr = torch.flip(mf, [1])
            dr_b = torch.cat([torch.zeros_like(hr[:, :1]), hr[:, 1:] - hr[:, :-1]], dim=1)
            ab = torch.sigmoid(s.gate_b(torch.cat([hr, dr_b], -1).to(x.dtype)).float().clamp(-15.0, 15.0)) * mr
            bb = (1.0 - ab) * s.in_b(torch.flip(hs, [1])).float() * mr
            yb = torch.flip(_pscan(ab, bb) * mr, [1])
            ys = torch.cat([yf, yb], -1).to(x.dtype)
        y = torch.gather(ys, 1, inv.unsqueeze(-1).expand(-1, -1, 2 * D))
        x = x + s.dp(s.out(y))
        return x + s.dp(s.ff(x))


class NestedLogitChoice(nn.Module):
    """McFadden Nested-Logit Leave-One-Out Equilibrium: Global (3-temp) + Local Sub-Market LOO + Local Market Share."""

    def __init__(s, d, drop=0.0):
        super().__init__()
        s.ln = nn.LayerNorm(d)
        s.v = nn.Linear(d, d, bias=False)
        s.out = nn.Sequential(nn.Linear(5 * d + 1, d), nn.GELU(), nn.Linear(d, d))
        s.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        s.dp = nn.Dropout(drop)
        nn.init.zeros_(s.out[2].weight)
        nn.init.zeros_(s.out[2].bias)

    def forward(s, x, cm, pre_score, A):
        h = s.ln(x)
        v = s.v(h)
        with torch.autocast(device_type=x.device.type, enabled=False):
            hf = h.float()
            vf = v.float()
            sc = pre_score.float()
            Af = A.float()  # (B, M, K), already zeroed on padded items
            cmf = cm.float()
            loos = []
            for tau in (0.5, 1.0, 2.0):
                p = F.softmax((sc / tau).clamp(-30.0, 30.0).masked_fill(~cm, -1e4), dim=-1) * cmf
                tot = torch.bmm(p.unsqueeze(1), vf)  # (B, 1, D)
                loo = (tot - p.unsqueeze(-1) * vf) / (1.0 - p.unsqueeze(-1)).clamp(min=1e-4)
                loos.append(loo)
            # Local Nested-Logit LOO inside each of the K sub-markets
            sc_m = sc.masked_fill(~cm, -1e4)
            mx = sc_m.max(dim=1, keepdim=True).values
            w = torch.exp((sc_m - mx).clamp(-30.0, 0.0)) * cmf  # (B, M)
            Aw = Af * w.unsqueeze(-1)  # (B, M, K)
            Zk = Aw.sum(dim=1, keepdim=True)  # (B, 1, K)
            Vk = torch.bmm(Aw.transpose(1, 2), vf)  # (B, K, D)
            # Exact leave-one-out per (i, k), soft-aggregated by A_{ik}:
            # sum_k A_{ik} * (V_k - A_{ik} w_i v_i) / max(Z_k - A_{ik} w_i, 1e-4)
            denom = (Zk - Aw).clamp(min=1e-4)  # (B, M, K)
            coef = Af / denom  # (B, M, K)
            loo_loc = torch.bmm(coef, Vk) - (coef * Aw).sum(dim=-1, keepdim=True) * vf  # (B, M, D)
            share_loc = (Af * (Aw / Zk.clamp(min=1e-4))).sum(dim=-1, keepdim=True)  # (B, M, 1)
            feat = torch.cat([loos[0], hf - loos[1], hf * loos[2], hf - loo_loc, hf * loo_loc, share_loc], -1).to(
                x.dtype
            )
        x = x + s.dp(s.out(feat))
        return x + s.dp(s.ff(x))


class LeaveOneOutChoice(nn.Module):
    """Multi-temperature Plackett-Luce Leave-One-Out Competitive Equilibrium (compare vs top-1, top-3, top-10 rivals)."""

    def __init__(s, d, drop=0.0):
        super().__init__()
        s.ln = nn.LayerNorm(d)
        s.v = nn.Linear(d, d, bias=False)
        s.out = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, d))
        s.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        s.dp = nn.Dropout(drop)
        nn.init.zeros_(s.out[2].weight)
        nn.init.zeros_(s.out[2].bias)

    def forward(s, x, cm, pre_score):
        h = s.ln(x)
        v = s.v(h)
        with torch.autocast(device_type=x.device.type, enabled=False):
            hf = h.float()
            vf = v.float()
            sc = pre_score.float()
            loos = []
            for tau in (0.5, 1.0, 2.0):
                p = F.softmax((sc / tau).clamp(-30.0, 30.0).masked_fill(~cm, -1e4), dim=-1) * cm.float()
                tot = torch.bmm(p.unsqueeze(1), vf)  # (B, 1, D)
                loo = (tot - p.unsqueeze(-1) * vf) / (1.0 - p.unsqueeze(-1)).clamp(min=1e-4)
                loos.append(loo)
            feat = torch.cat([loos[0], hf - loos[1], hf * loos[2]], -1).to(x.dtype)
        x = x + s.dp(s.out(feat))
        return x + s.dp(s.ff(x))


class PLR(nn.Module):
    """Gorishniy et al. 2022 (PLR): x -> [sin, cos](2*pi*c*x), learnable c (n x K) -> per-feature linear -> ReLU + raw x."""

    def __init__(s, n, d, k=8, dout=8, sigma=0.3):
        super().__init__()
        s.c = nn.Parameter(torch.randn(n, k) * sigma)
        s.w = nn.Parameter(torch.randn(n, 2 * k, dout) * (2 * k) ** -0.5)
        s.b = nn.Parameter(torch.zeros(n, dout))
        s.out = nn.Sequential(nn.Linear(n * (dout + 1), d), nn.GELU(), nn.Linear(d, d))

    def forward(s, x):
        x = x.float()
        v = (2 * math.pi) * x[..., None] * s.c
        p = torch.cat([torch.sin(v), torch.cos(v)], -1)
        e = torch.relu(torch.einsum('...nk,nkd->...nd', p, s.w) + s.b)
        return s.out(torch.cat([e.to(x.dtype), x[..., None]], -1).flatten(-2))


class PAL(nn.Module):
    """Смещение логита от позиции показа (только train): ранг pos в ленте, расстояние до конца ленты, длина ленты."""

    def __init__(s, mode=1, d=64):
        super().__init__()
        s.mode = mode  # 1 — место от начала и расстояние до конца; 2 — только от начала; 3 — только до конца
        s.r, s.e = nn.Embedding(48, d), nn.Embedding(24, d)
        s.mlp = nn.Sequential(nn.Linear(2 * d + 5, d), nn.GELU(), nn.Linear(d, 1))

    def forward(s, pos, cm):
        big = pos.masked_fill(~cm, 10**6)
        r = (big[:, None, :] < big[:, :, None]).sum(-1)
        M = cm.sum(1, keepdim=True)
        e = (M - 1 - r).clamp(min=0)
        if s.mode == 2:
            e = torch.zeros_like(e)
            M = torch.ones_like(M) * 50
        if s.mode == 3:
            r = torch.zeros_like(r)
            M = torch.ones_like(M) * 50
            pos = torch.zeros_like(pos)
        rf, ef = r.float(), e.float()
        x = torch.stack(
            [
                rf / M if s.mode == 1 else torch.zeros_like(rf),
                torch.log1p(rf) / 5,
                torch.log1p(ef) / 5,
                (M.float().log() / 5).expand_as(rf),
                torch.log1p(pos.clamp(min=0, max=5000).float()) / 5,
            ],
            -1,
        )
        return s.mlp(torch.cat([s.r(r.clamp(max=47)), s.e(e.clamp(max=23)), x], -1)).squeeze(-1)


NEG = -1e4
SC = 11.3  # sqrt(128): единичная дисперсия координат нормированного эмбеддинга


def nrm_sv(x, fp16):
    # 16.11: в fp16 F.normalize нулевого вектора (нет эмбеддинга у пользователя или товара → sv(0) = 0) даёт производную 1/eps = 1e12:
    # в обратном ходе она переполняет fp16 при любом масштабе, а 0·inf = NaN в градиенте sv.weight → GradScaler падает до 6e-5, сеть не учится.
    # Нулевым векторам — нулевой выход (как у F.normalize) и нулевой градиент. Без fp16 — прежний F.normalize, рецепт bf16 побайтно тот же.
    if not fp16:
        return F.normalize(x, dim=-1)
    xf = x.float()
    n = xf.norm(dim=-1, keepdim=True)
    return xf * ((n > 1e-6).float() / n.clamp_min(1e-6))


def cand_feats(b, S, ok, xfeat, etsim=0, Sl=None, ex=None):
    """Числовые признаки кандидата: f1..f5 (сырые, центрированные по ленте, гармоники) и, при xfeat, сводки близости."""
    cm = b['cm']
    f = b['cf']
    cnt = cm.sum(1, keepdim=True).float()
    mu = (f * cm[..., None]).sum(1, keepdim=True) / cnt[..., None]
    sd = (((f - mu) ** 2 * cm[..., None]).sum(1, keepdim=True) / cnt[..., None]).sqrt().clamp(min=0.05)
    out = [f * 2 - 1, (f - mu) / sd]
    for k in (1.0, 2.0, 4.0):
        out += [torch.sin(2 * math.pi * k * f), torch.cos(2 * math.pi * k * f)]
    B, M = cm.shape
    out.append((cnt.log() / 3 - 1).expand(B, M)[..., None])
    out.append((~b['cok']).float()[..., None])
    if xfeat:
        H = S.shape[-1]
        okf = ok[:, None, :]
        hc = okf.sum(-1).float().clamp(min=1)
        Sm = S.masked_fill(~okf, -2.0)
        anyh = okf.any(-1).expand(B, M)
        smax = torch.where(anyh, Sm.max(-1).values, torch.zeros((), device=S.device))
        tk = Sm.topk(min(5, H), dim=-1).values
        tk = torch.where(tk > -1.5, tk, torch.zeros((), device=S.device)).sum(-1) / hc.clamp(max=5)
        smean = (S * okf).sum(-1) / hc
        w = torch.exp(-torch.arange(H, device=S.device).float() / 20.0)[None, None] * okf
        srw = (torch.relu(S) * w).sum(-1) / w.sum(-1).clamp(min=1e-6)
        un = F.normalize(b['ue'], dim=-1)
        su = (F.normalize(b['cx'], dim=-1) * un[:, None]).sum(-1)
        ceq = (b['ccat'][:, :, None] == b['hcat'][:, None, :]) & b['hm'][:, None, :]
        csh = ceq.sum(-1).float() / b['hm'].sum(-1).float().clamp(min=1)[:, None]
        xs = torch.stack([smax, tk, smean, srw, su, csh], -1)
        mu = (xs * cm[..., None]).sum(1, keepdim=True) / cnt[..., None]
        sd = (((xs - mu) ** 2 * cm[..., None]).sum(1, keepdim=True) / cnt[..., None]).sqrt().clamp(min=0.02)
        out += [xs * 3, (xs - mu) / sd]
    if Sl is not None:
        o4 = ok[:, None, :, None]
        hc4 = ok.sum(-1).float().clamp(min=1)[:, None, None]
        mx = Sl.masked_fill(~o4, -2.0).max(2).values
        mx = torch.where(mx > -1.5, mx, torch.zeros((), device=Sl.device, dtype=mx.dtype))
        w = torch.exp(-torch.arange(Sl.shape[2], device=Sl.device).float() / 20.0)[None, None, :, None] * o4
        xs = torch.cat(
            [mx, Sl.sum(2) / hc4, (torch.relu(Sl) * w).sum(2) / w.sum(2).clamp(min=1e-6)]
            + ([ex] if ex is not None else []),
            -1,
        ).float()
        mu = (xs * cm[..., None]).sum(1, keepdim=True) / cnt[..., None]
        sd = (
            (((xs - mu) ** 2 * cm[..., None]).sum(1, keepdim=True) / cnt[..., None]).clamp(min=4e-4).sqrt()
        )  # clamp до корня: у обучаемых близостей идёт градиент, sqrt'(0) = inf
        out += [xs * 3, (xs - mu) / sd]
    if etsim:
        mxs = []
        for t in range(1, 11):
            mt = (ok & (b['het'] == t))[:, None, :]
            mx = S.masked_fill(~mt, -2.0).max(-1).values
            mxs.append(torch.where(mx > -1.5, mx, torch.zeros((), device=S.device)))
        xs = torch.stack(mxs, -1)
        mu = (xs * cm[..., None]).sum(1, keepdim=True) / cnt[..., None]
        sd = (((xs - mu) ** 2 * cm[..., None]).sum(1, keepdim=True) / cnt[..., None]).sqrt().clamp(min=0.02)
        out += [xs * 3, (xs - mu) / sd]
    if 'pop' in b:
        xs = b['pop']
        mu = (xs * cm[..., None]).sum(1, keepdim=True) / cnt[..., None]
        sd = (((xs - mu) ** 2 * cm[..., None]).sum(1, keepdim=True) / cnt[..., None]).sqrt().clamp(min=0.1)
        out += [xs / 3 - 1, (xs - mu) / sd]
    return torch.cat(out, -1)


class Net(nn.Module):
    def __init__(s, a):
        super().__init__()
        d, s.a = a.d, a
        im = getattr(a, 'imlp', 0)
        if im == 1:
            s.item = nn.Sequential(nn.Linear(128, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        elif im == 2:  # глубже и шире
            s.item = nn.Sequential(
                nn.Linear(128, 4 * d), nn.GELU(), nn.Linear(4 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
            )
        elif im == 3:  # отдельные башни для кандидатов и истории
            s.item = nn.Sequential(nn.Linear(128, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
            s.item_h = nn.Sequential(nn.Linear(128, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        else:
            s.item = nn.Linear(128, d)
        s.user = nn.Sequential(nn.Linear(128, d), nn.GELU(), nn.Linear(d, d))
        s.hcat, s.ccat = nn.Embedding(54, d), nn.Embedding(54, d)
        s.et, s.es, s.pos = nn.Embedding(11, d), nn.Embedding(31, d), nn.Embedding(257, d)
        s.noemb = nn.Parameter(torch.zeros(2, d))
        if getattr(a, 'tfeat', 0):
            s.hour, s.wday = nn.Embedding(24, d), nn.Embedding(7, d)
        nf = (
            5
            + 5
            + 30
            + 2
            + (12 if a.xfeat else 0)
            + 2 * getattr(a, 'pop', 0)
            + (20 if getattr(a, 'etsim', 0) else 0)
            + 6 * getattr(a, 'lsim', 0) * {0: 0, 1: 1, 2: 2, 3: 2, 4: 3}[getattr(a, 'lsf', 0)]
        )
        if getattr(a, 'lsim', 0):
            s.sv = nn.Linear(128, 32 * a.lsim, bias=False)
        if getattr(a, 'had', 0):
            s.had = nn.Sequential(nn.Linear(128 * 3, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        s.cf = (
            PLR(nf, d, a.plr, 8, a.plr_sigma)
            if getattr(a, 'plr', 0)
            else nn.Sequential(nn.Linear(nf, d), nn.GELU(), nn.Linear(d, d))
        )
        s.in_h, s.in_c = nn.LayerNorm(d), nn.LayerNorm(d)
        if a.arch == 'joint':
            s.typ = nn.Parameter(torch.zeros(3, d))
            s.enc = nn.ModuleList([Block(d, a.heads, a.ff, a.drop, False, True) for _ in range(a.le + a.ld)])
            s.dec = nn.ModuleList()
            s.enc_norm = nn.LayerNorm(d)
        elif a.arch == 'setmix':
            s.enc = nn.ModuleList()
            s.dec = nn.ModuleList()
            s.enc_norm = nn.LayerNorm(d)
            s.h_mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
            s.ret_fuse = nn.Sequential(nn.LayerNorm(7 * d), nn.Linear(7 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
            s.dcn = nn.ModuleList([DCNLayer(d, rank=max(64, d // 4), drop=a.drop) for _ in range(3)])
            s.smix = nn.ModuleList([SetMixBlock(d, drop=a.drop) for _ in range(max(4, a.ld))])
        elif a.arch == 'cunet':
            s.enc = nn.ModuleList([Block(d, a.heads, a.ff, a.drop, False, True) for _ in range(a.le)])
            # Cross-attention ONLY to history (selfa=False -> ZERO candidate self-attention!)
            s.dec = nn.ModuleList([Block(d, a.heads, a.ff, a.drop, True, False) for _ in range(a.ld)])
            s.enc_norm = nn.LayerNorm(d)
            if a.bias:
                K = getattr(a, 'lsim', 0)
                s.bias = nn.ModuleList([nn.Linear(3 + K, a.heads) for _ in range(a.ld)])
                for m in s.bias:
                    nn.init.zeros_(m.weight)
                    nn.init.zeros_(m.bias)
            s.dcn = nn.ModuleList([DCNLayer(d, rank=max(64, d // 4), drop=a.drop) for _ in range(3)])
            s.pre_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
            s.unet1 = RankConvUNet1D(d, drop=a.drop)
            s.unet2 = RankConvUNet1D(d, drop=a.drop)
        elif a.arch == 'mssm':
            s.enc = nn.ModuleList([Block(d, a.heads, a.ff, a.drop, False, True) for _ in range(a.le)])
            s.dec = nn.ModuleList([Block(d, a.heads, a.ff, a.drop, True, False) for _ in range(a.ld)])
            s.enc_norm = nn.LayerNorm(d)
            if a.bias:
                K = getattr(a, 'lsim', 0)
                s.bias = nn.ModuleList([nn.Linear(3 + K, a.heads) for _ in range(a.ld)])
                for m in s.bias:
                    nn.init.zeros_(m.weight)
                    nn.init.zeros_(m.bias)
            s.hmkt = HyperMarketBlock(d, n_markets=12, drop=a.drop)
            s.ssm_f1 = BiSelectiveSSM(d, drop=a.drop)
            s.pre_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
            s.ssm_sc = BiSelectiveSSM(d, drop=a.drop)
            s.loo_choice = LeaveOneOutChoice(d, drop=a.drop)
        elif a.arch == 'mssm2':
            s.enc = nn.ModuleList([Block(d, a.heads, a.ff, a.drop, False, True) for _ in range(a.le)])
            s.dec = nn.ModuleList([Block(d, a.heads, a.ff, a.drop, True, False) for _ in range(a.ld)])
            s.enc_norm = nn.LayerNorm(d)
            if a.bias:
                K = getattr(a, 'lsim', 0)
                s.bias = nn.ModuleList([nn.Linear(3 + K, a.heads) for _ in range(a.ld)])
                for m in s.bias:
                    nn.init.zeros_(m.weight)
                    nn.init.zeros_(m.bias)
            s.dcn_stem = DCNLayer(d, rank=max(64, d // 4), drop=a.drop)
            s.hmkt = HyperMarketBlock(d, n_markets=12, drop=a.drop)
            s.hmkt.ret_a = True
            s.ssm_f1 = BiSelectiveSSM(d, drop=a.drop)
            s.val_axis = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
            s.ssm_val = BiSelectiveSSM(d, drop=a.drop)
            s.pre_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
            s.ssm_sc = BiSelectiveSSM(d, drop=a.drop)
            s.loo_choice = NestedLogitChoice(d, drop=a.drop)
        else:
            s.enc = nn.ModuleList([Block(d, a.heads, a.ff, a.drop, False, True) for _ in range(a.le)])
            s.dec = nn.ModuleList([Block(d, a.heads, a.ff, a.drop, True, a.arch != 'point') for _ in range(a.ld)])
            s.enc_norm = nn.LayerNorm(d)
            if getattr(a, 'henc', 'tf') == 'gru':
                s.enc = nn.ModuleList()
                s.gru = nn.GRU(d, d // 2, num_layers=max(1, a.le), batch_first=True, bidirectional=True)
                s.gproj = nn.Linear(d, d)
            if a.bias:
                K = getattr(a, 'lsim', 0)
                s.bias = nn.ModuleList([nn.Linear(3 + K, a.heads) for _ in range(a.ld)])
                for m in s.bias:
                    nn.init.zeros_(m.weight)
                    nn.init.zeros_(m.bias)
            if getattr(a, 'cbias', 0) and a.arch == 'xdec':
                if a.cbias == 3:
                    ce_dim = (
                        2
                        + getattr(a, 'lsim', 0)
                        + 10
                        + (2 if getattr(a, 'pop', 0) > 0 else 0)
                        + (1 if getattr(a, 'cf', 0) > 0 else 0)
                        + (1 if getattr(a, 'x2', 0) > 0 else 0)
                    )
                    s.cb = nn.ModuleList(
                        [nn.Sequential(nn.Linear(ce_dim, 32), nn.GELU(), nn.Linear(32, a.heads)) for _ in range(a.ld)]
                    )
                    for m in s.cb:
                        nn.init.zeros_(m[2].weight)
                        nn.init.zeros_(m[2].bias)
                    loc_d = (
                        5
                        + (min(getattr(a, 'pop', 0), 6))
                        + (3 if getattr(a, 'cf', 0) >= 19 else (1 if getattr(a, 'cf', 0) > 0 else 0))
                    )
                    s.loc_in = nn.Sequential(nn.Linear(2 * loc_d, d), nn.GELU(), nn.Linear(d, d))
                    nn.init.zeros_(s.loc_in[2].weight)
                    nn.init.zeros_(s.loc_in[2].bias)
                else:
                    s.cb = nn.ModuleList(
                        [nn.Linear(2 + (getattr(a, 'lsim', 0) if a.cbias == 2 else 0), a.heads) for _ in range(a.ld)]
                    )
                    for m in s.cb:
                        nn.init.zeros_(m.weight)
                        nn.init.zeros_(m.bias)
        s.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        if getattr(a, 'aux_w', 0) > 0:
            s.head2 = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        if getattr(a, 'ssl_w', 0) > 0 or getattr(a, 'ssl_pre', 0) > 0:
            s.mask_tok = nn.Parameter(torch.zeros(d))
            s.ssl_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 128))
        if getattr(a, 'aux_cat', 0) > 0:
            s.head3 = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        if getattr(a, 'fssl_w', 0) > 0:  # v6i: метка «признаки скрыты» и голова восстановления f1..f5
            s.fmask = nn.Parameter(torch.zeros(d))
            s.fhead = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 5))
        if (
            getattr(a, 'x2', 0) > 0
        ):  # v6j: признаки будущих показов — отдельная башня, последний слой с нуля (до доучивания сеть совпадает с исходной)
            s.x2in = (
                PLR(a.x2, d, a.plr, 8, a.plr_sigma)
                if getattr(a, 'plr', 0)
                else nn.Sequential(nn.Linear(a.x2, d), nn.GELU(), nn.Linear(d, d))
            )
        if getattr(a, 'cf', 0) > 0:  # gemini: v7 causal CF features tower
            s.cfin = (
                PLR(a.cf, d, a.plr, 8, a.plr_sigma)
                if getattr(a, 'plr', 0)
                else nn.Sequential(nn.Linear(a.cf, d), nn.GELU(), nn.Linear(d, d))
            )
        s.c_out = None
        s.aux3_out = None
        s.aux_out = None
        if getattr(a, 'cat_w', 0) > 0:  # E1: 54 логита категории клика + 1 логит «клик вне категорий истории»
            s.cathead = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 55))
        s.cat_out = None
        if getattr(a, 'pal', 0):
            s.pal = PAL(a.pal)
        for m in s.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
        if getattr(a, 'x2', 0) > 0:
            xl = s.x2in.out[2] if getattr(a, 'plr', 0) else s.x2in[2]
            nn.init.zeros_(xl.weight)
            nn.init.zeros_(xl.bias)

    def encode(s, mem, am_h, hm):
        if getattr(s.a, 'henc', 'tf') == 'gru':
            h = mem[:, 1:]
            L = hm.sum(1).clamp(min=1).cpu()
            with torch.autocast(device_type=h.device.type, enabled=False):
                pk = nn.utils.rnn.pack_padded_sequence(h.float(), L, batch_first=True, enforce_sorted=False)
                o, _ = s.gru(pk)
                o, _ = nn.utils.rnn.pad_packed_sequence(o, batch_first=True, total_length=h.shape[1])
            return s.enc_norm(torch.cat([mem[:, :1], h + s.gproj(o.to(h.dtype))], 1))
        for blk in s.enc:
            mem = blk(mem, am_h)
        return s.enc_norm(mem)

    def ssl_loss(s, b, rate, temp, cap=6000):
        """v6: самообучение на истории. Случайные события маскируются (эмбеддинг товара -> обучаемый вектор, категория убирается),
        энкодер истории восстанавливает эмбеддинг замаскированного товара; потеря — контрастная против остальных замаскированных событий батча."""
        a = s.a
        hm = b['hm']
        B, H = hm.shape
        hn, un = F.normalize(b['hx'], dim=-1), F.normalize(b['ue'], dim=-1)
        m = hm & b['hok'] & (torch.rand(B, H, device=hm.device) < rate)
        if int(m.sum()) < 16:
            return hn.sum() * 0.0
        pos = torch.arange(H, device=hm.device)
        it = (s.item_h if getattr(a, 'imlp', 0) == 3 else s.item)(hn * SC)
        it = torch.where(m[..., None], s.mask_tok.to(it.dtype)[None, None], it)
        h = (
            it
            + s.hcat(b['hcat']) * (~m)[..., None]
            + s.et(b['het'])
            + s.es(b['hes'])
            + s.pos(pos)[None]
            + (~b['hok']).float()[..., None] * s.noemb[0]
        )
        u = s.user(un * SC)
        if getattr(a, 'tfeat', 0):
            t = b['ts'] + 3 * 3600
            u = u + s.hour((t // 3600) % 24) + s.wday((t // 86400) % 7)
        h = s.in_h(h)
        mem = torch.cat([u[:, None], h], 1)
        mm = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=hm.device), hm], 1)
        am_h = torch.zeros(B, 1, 1, 1 + H, device=hm.device).masked_fill(~mm[:, None, None, :], float('-inf'))
        mem = s.encode(mem, am_h, hm)
        o = mem[:, 1:][m]
        tg = hn[m].float()
        if o.shape[0] > cap:
            sel = torch.randperm(o.shape[0], device=hm.device)[:cap]
            o, tg = o[sel], tg[sel]
        pr = F.normalize(s.ssl_head(o).float(), dim=-1)
        n = pr.shape[0]
        eye = torch.eye(n, dtype=torch.bool, device=hm.device)
        lg = (pr @ tg.T) / temp
        lg = lg.masked_fill(((tg @ tg.T) > 0.999) & ~eye, NEG)  # тот же товар в другом месте батча — не отрицательный
        return F.cross_entropy(lg, torch.arange(n, device=hm.device))

    def fssl_loss(s, b, rate):
        """v6i (карта H4): самообучение на кандидатах. У случайной доли кандидатов ленты признаки f1..f5 скрываются (значение 0,5 и обучаемая метка в токене),
        сеть восстанавливает их по выходу декодера (эмбеддинг товара, категория, счётчики, история, остальные кандидаты). Потеря — MSE по (f − 0,5) / 0,3."""
        cm = b['cm']
        f = b['cf'].float()
        m = cm & (torch.rand(cm.shape, device=cm.device) < rate)
        if int(m.sum()) < 16:
            return f.sum() * 0.0
        b2 = dict(b)
        b2['cf'] = torch.where(m[..., None], torch.full_like(b['cf'], 0.5), b['cf'])
        b2['fm'] = m
        s.forward(b2)
        pr = s.fhead(s.c_out[m]).float()
        s.c_out = None
        return F.mse_loss(pr, (f[m] - 0.5) / 0.3)

    def forward(s, b):
        a = s.a
        cm, hm = b['cm'], b['hm']
        B, M = cm.shape
        H = hm.shape[1]
        cn, hn, un = F.normalize(b['cx'], dim=-1), F.normalize(b['hx'], dim=-1), F.normalize(b['ue'], dim=-1)
        ok = hm & b['hok']
        S = cn @ hn.transpose(1, 2)
        pos = torch.arange(H, device=cm.device)
        h = (
            (s.item_h if getattr(a, 'imlp', 0) == 3 else s.item)(hn * SC)
            + s.hcat(b['hcat'])
            + s.et(b['het'])
            + s.es(b['hes'])
            + s.pos(pos)[None]
            + (~b['hok']).float()[..., None] * s.noemb[0]
        )
        u = s.user(un * SC)
        if getattr(a, 'tfeat', 0):
            t = b['ts'] + 3 * 3600
            u = u + s.hour((t // 3600) % 24) + s.wday((t // 86400) % 7)
        K = getattr(a, 'lsim', 0)
        Sl = None
        if K:
            f16 = getattr(a, 'fp16', 0)
            zc = nrm_sv(s.sv(cn).view(B, M, K, 32), f16)
            zh = nrm_sv(s.sv(hn).view(B, H, K, 32), f16)
            Sl = torch.einsum('bmkd,bhkd->bmhk', zc, zh) * ok[:, None, :, None]
        lf = getattr(a, 'lsf', 0)
        exs = []
        Scc = None
        if getattr(a, 'lsim', 0) and (lf in (2, 4) or getattr(a, 'cbias', 0) in (2, 3)):
            Scc = torch.einsum('bmkd,bnkd->bmnk', zc, zc)
        if K and lf in (2, 4):  # обучаемая близость к пользователю и к остальным кандидатам ленты (среднее, максимум)
            Su = (zc * nrm_sv(s.sv(un).view(B, 1, K, 32), getattr(a, 'fp16', 0))).sum(-1)
            okc = b['cok'][:, None, :, None] & ~torch.eye(M, dtype=torch.bool, device=cm.device)[None, :, :, None]
            ccmax = Scc.masked_fill(~okc, -2.0).max(2).values
            exs += [
                Su,
                (Scc * okc).sum(2) / okc.sum(2).float().clamp(min=1),
                torch.where(ccmax > -1.5, ccmax, torch.zeros((), device=cm.device, dtype=ccmax.dtype)),
            ]
        if (
            K and lf in (3, 4)
        ):  # ещё сводки по истории: среднее трёх лучших, максимум по 10 последним событиям, мягкое число близких событий
            o4 = ok[:, None, :, None]
            Sm = Sl.masked_fill(~o4, -2.0)
            zero = torch.zeros((), device=cm.device, dtype=Sl.dtype)
            t3 = Sm.topk(min(3, H), dim=2).values
            t3 = torch.where(t3 > -1.5, t3, zero).sum(2) / ok.sum(-1).float().clamp(min=1, max=3)[:, None, None]
            m10 = Sm[:, :, :10].max(2).values
            exs += [
                t3,
                torch.where(m10 > -1.5, m10, zero),
                torch.log1p((torch.sigmoid((Sl.float() - 0.5) * 8.0) * o4).sum(2)),
            ]
        ex = torch.cat([e.float() for e in exs], -1) if exs else None
        c = (
            s.item(cn * SC)
            + s.ccat(b['ccat'])
            + s.cf(cand_feats(b, S, ok, a.xfeat, getattr(a, 'etsim', 0), Sl if getattr(a, 'lsf', 0) else None, ex))
            + (~b['cok']).float()[..., None] * s.noemb[1]
        )
        if getattr(a, 'x2', 0) > 0 and 'x2' in b:
            c = c + s.x2in(b['x2'])
        if getattr(a, 'cf', 0) > 0 and 'cf_feat' in b:
            c = c + s.cfin(b['cf_feat'])
        cos_cc = None
        if getattr(a, 'cbias', 0) == 3 and a.arch == 'xdec':
            cos_cc = cn @ cn.transpose(1, 2)
            same_cc = (b['ccat'][:, :, None] == b['ccat'][:, None, :]) & cm[:, None, :]
            eye_m = torch.eye(M, dtype=torch.bool, device=cm.device)[None]
            ok_nb = cm[:, None, :] & ~eye_m
            w_sim = F.softmax(cos_cc.float().masked_fill(~ok_nb, -1e4) * 6.0, dim=-1) * ok_nb.float()
            w_sim = w_sim / w_sim.sum(-1, keepdim=True).clamp(min=1e-6)
            w_cat = (same_cc & ~eye_m).float()
            w_cat = w_cat / w_cat.sum(-1, keepdim=True).clamp(min=1.0)
            lf_parts = [b['cf'].float()]
            if getattr(a, 'pop', 0) > 0 and 'pop' in b:
                lf_parts.append(b['pop'][..., : min(a.pop, 6)].float())
            if getattr(a, 'cf', 0) > 0 and 'cf_feat' in b:
                cf_f = b['cf_feat'].float()
                lf_parts.append(cf_f[..., [0, 8, 18]] if a.cf >= 19 else cf_f[..., :1])
            lf_x = torch.cat(lf_parts, -1)
            d_sim = lf_x - torch.bmm(w_sim, lf_x)
            d_cat = lf_x - torch.bmm(w_cat, lf_x)
            c = c + s.loc_in(torch.cat([d_sim, d_cat], -1).to(c.dtype))
        if b.get('fm') is not None:  # v6i: у этих кандидатов f1..f5 скрыты
            c = c + b['fm'][..., None].to(c.dtype) * s.fmask.to(c.dtype)
        if getattr(a, 'had', 0):
            wa = ok.float()
            w8 = wa * (pos < 8).float()[None]
            ha = F.normalize((hn * wa[..., None]).sum(1), dim=-1)
            h8 = F.normalize((hn * w8[..., None]).sum(1), dim=-1)
            c = c + s.had(torch.cat([cn * un[:, None], cn * ha[:, None], cn * h8[:, None]], -1) * 128.0)
        h, c = s.in_h(h), s.in_c(c)
        um = torch.ones(B, 1, dtype=torch.bool, device=cm.device)
        if a.arch == 'joint':
            x = torch.cat([u[:, None] + s.typ[0], h + s.typ[1], c + s.typ[2]], 1)
            km = torch.cat([um, hm, cm], 1)
            am = torch.zeros(B, 1, 1, 1 + H + M, device=cm.device).masked_fill(~km[:, None, None, :], float('-inf'))
            for blk in s.enc:
                x = blk(x, am)
            c = x[:, 1 + H :]
        elif a.arch == 'setmix':
            h_rep = s.enc_norm(h + s.h_mlp(h))
            ok_h = hm[:, None, :]
            ceq = ((b['ccat'][:, :, None] == b['hcat'][:, None, :]) & ok_h).float()
            Sk = S.float() * ok[:, None, :].float()

            def kret(scores):
                w = F.softmax(scores.masked_fill(~ok_h, -1e4), dim=-1) * ok_h.float()
                w = w / w.sum(-1, keepdim=True).clamp(min=1e-6)
                return torch.bmm(w.to(h_rep.dtype), h_rep)

            r1 = kret(Sk * 4.0)
            r2 = kret(Sk * 12.0)
            r3 = kret((Sk + 0.5 * ceq) * 8.0)
            if Sl is not None and Sl.shape[-1] >= 2:
                r4 = kret(Sl[..., 0].float() * 6.0)
                r5 = kret(Sl[..., 1].float() * 6.0)
            else:
                r4 = kret(Sk * 2.0)
                r5 = kret(Sk * 20.0)
            w_rec = torch.exp(-pos.float() / 12.0)[None, :] * hm.float()
            w_rec = w_rec / w_rec.sum(-1, keepdim=True).clamp(min=1e-6)
            r6 = torch.bmm(w_rec[:, None, :].to(h_rep.dtype), h_rep).expand(B, M, -1)
            u_exp = u[:, None, :].expand(B, M, -1)
            c = c + s.ret_fuse(torch.cat([u_exp, r1, r2, r3, r4, r5, r6], -1))
            c0 = c
            for dl in s.dcn:
                c = dl(c, c0)
            cos_m = cn @ cn.transpose(1, 2)
            eye_m = torch.eye(M, dtype=torch.bool, device=cm.device)[None]
            ok_nb = cm[:, None, :] & ~eye_m
            w_sim = F.softmax(cos_m.float().masked_fill(~ok_nb, -1e4) * 6.0, dim=-1) * ok_nb.float()
            w_sim = w_sim / w_sim.sum(-1, keepdim=True).clamp(min=1e-6)
            same_cc = (b['ccat'][:, :, None] == b['ccat'][:, None, :]) & ok_nb
            w_cat = same_cc.float() / same_cc.float().sum(-1, keepdim=True).clamp(min=1.0)
            for sb in s.smix:
                c = sb(c, cm, w_sim, w_cat)
        elif a.arch == 'cunet':
            mem = torch.cat([u[:, None], h], 1)
            mm = torch.cat([um, hm], 1)
            am_h = torch.zeros(B, 1, 1, 1 + H, device=cm.device).masked_fill(~mm[:, None, None, :], float('-inf'))
            mem = s.encode(mem, am_h, hm)
            s.cat_out = s.cathead(mem[:, 0]) if (getattr(a, 'cat_w', 0) > 0 and s.training and 'pos' in b) else None
            if a.bias:
                ceq = ((b['ccat'][:, :, None] == b['hcat'][:, None, :]) & hm[:, None, :]).float()
                Sk = S * ok[:, None, :]
                bf = torch.stack([Sk, ceq, Sk * ceq], -1)
                if Sl is not None:
                    bf = torch.cat([bf, Sl], -1)
            for i, blk in enumerate(s.dec):
                if a.bias:
                    bi = F.pad(s.bias[i](bf).permute(0, 3, 1, 2), (1, 0)) * 4.0
                    amx = am_h + bi
                else:
                    amx = am_h
                c = blk(c, None, mem, amx)
            c0 = c
            for dl in s.dcn:
                c = dl(c, c0)
            c = s.unet1(c, cm, b['cf'][..., 0])
            c = s.unet2(c, cm, s.pre_head(c).squeeze(-1))
        elif a.arch == 'mssm':
            mem = torch.cat([u[:, None], h], 1)
            mm = torch.cat([um, hm], 1)
            am_h = torch.zeros(B, 1, 1, 1 + H, device=cm.device).masked_fill(~mm[:, None, None, :], float('-inf'))
            mem = s.encode(mem, am_h, hm)
            s.cat_out = s.cathead(mem[:, 0]) if (getattr(a, 'cat_w', 0) > 0 and s.training and 'pos' in b) else None
            if a.bias:
                ceq = ((b['ccat'][:, :, None] == b['hcat'][:, None, :]) & hm[:, None, :]).float()
                Sk = S * ok[:, None, :]
                bf = torch.stack([Sk, ceq, Sk * ceq], -1)
                if Sl is not None:
                    bf = torch.cat([bf, Sl], -1)
            for i, blk in enumerate(s.dec):
                amx = (am_h + F.pad(s.bias[i](bf).permute(0, 3, 1, 2), (1, 0)) * 4.0) if a.bias else am_h
                c = blk(c, None, mem, amx)
            c = s.hmkt(c, cm)
            c = s.ssm_f1(c, cm, b['cf'][..., 0])
            pre_sc = s.pre_head(c).squeeze(-1)
            c = s.ssm_sc(c, cm, pre_sc)
            c = s.loo_choice(c, cm, pre_sc)
        elif a.arch == 'mssm2':
            mem = torch.cat([u[:, None], h], 1)
            mm = torch.cat([um, hm], 1)
            am_h = torch.zeros(B, 1, 1, 1 + H, device=cm.device).masked_fill(~mm[:, None, None, :], float('-inf'))
            mem = s.encode(mem, am_h, hm)
            s.cat_out = s.cathead(mem[:, 0]) if (getattr(a, 'cat_w', 0) > 0 and s.training and 'pos' in b) else None
            if a.bias:
                ceq = ((b['ccat'][:, :, None] == b['hcat'][:, None, :]) & hm[:, None, :]).float()
                Sk = S * ok[:, None, :]
                bf = torch.stack([Sk, ceq, Sk * ceq], -1)
                if Sl is not None:
                    bf = torch.cat([bf, Sl], -1)
            for i, blk in enumerate(s.dec):
                amx = (am_h + F.pad(s.bias[i](bf).permute(0, 3, 1, 2), (1, 0)) * 4.0) if a.bias else am_h
                c = blk(c, None, mem, amx)
            c = s.dcn_stem(c, c)
            c, A_mkt = s.hmkt(c, cm)
            c = s.ssm_f1(c, cm, b['cf'][..., 0])
            c = s.ssm_val(c, cm, s.val_axis(c).squeeze(-1))
            pre_sc = s.pre_head(c).squeeze(-1)
            c = s.ssm_sc(c, cm, pre_sc)
            c = s.loo_choice(c, cm, pre_sc, A_mkt)
        else:
            mem = torch.cat([u[:, None], h], 1)
            mm = torch.cat([um, hm], 1)
            am_h = torch.zeros(B, 1, 1, 1 + H, device=cm.device).masked_fill(~mm[:, None, None, :], float('-inf'))
            mem = s.encode(mem, am_h, hm)
            s.cat_out = s.cathead(mem[:, 0]) if (getattr(a, 'cat_w', 0) > 0 and s.training and 'pos' in b) else None
            am_c = torch.zeros(B, 1, 1, M, device=cm.device).masked_fill(~cm[:, None, None, :], float('-inf'))
            if a.bias:
                ceq = ((b['ccat'][:, :, None] == b['hcat'][:, None, :]) & hm[:, None, :]).float()
                Sk = S * ok[:, None, :]
                bf = torch.stack([Sk, ceq, Sk * ceq], -1)  # B,M,H,3
                if Sl is not None:
                    bf = torch.cat([bf, Sl], -1)
            cb = getattr(a, 'cbias', 0) and a.arch == 'xdec'
            if cb:
                cc_sim = cos_cc if cos_cc is not None else (cn @ cn.transpose(1, 2))
                cf2 = torch.stack([cc_sim, (b['ccat'][:, :, None] == b['ccat'][:, None, :]).float()], -1)  # B,M,M,2
                if a.cbias in (2, 3) and Scc is not None:
                    cf2 = torch.cat([cf2, Scc.to(cf2.dtype)], -1)
                if a.cbias == 3:
                    f5 = b['cf'].to(cf2.dtype)
                    df5 = f5[:, :, None, :] - f5[:, None, :, :]
                    e_parts = [cf2, torch.tanh(df5), torch.exp(-df5.abs() * 4.0)]
                    if getattr(a, 'pop', 0) > 0 and 'pop' in b:
                        p2 = b['pop'][..., :2].to(cf2.dtype)
                        e_parts.append(torch.tanh((p2[:, :, None, :] - p2[:, None, :, :]) * 0.5))
                    if getattr(a, 'cf', 0) > 0 and 'cf_feat' in b:
                        c0 = b['cf_feat'][..., :1].to(cf2.dtype)
                        e_parts.append(torch.tanh((c0[:, :, None, :] - c0[:, None, :, :]) * 0.5))
                    if getattr(a, 'x2', 0) > 0 and 'x2' in b:
                        x0 = b['x2'][..., -1:].to(cf2.dtype)
                        e_parts.append(torch.tanh(x0[:, :, None, :] - x0[:, None, :, :]))
                    cf2 = torch.cat(e_parts, -1)
            for i, blk in enumerate(s.dec):
                amc = am_c + s.cb[i](cf2).permute(0, 3, 1, 2) * 4.0 if cb else am_c
                if a.bias:
                    bi = s.bias[i](bf).permute(0, 3, 1, 2)  # B,nh,M,H
                    bi = F.pad(bi, (1, 0)) * 4.0  # столбец токена пользователя
                    amx = am_h + bi
                else:
                    amx = am_h
                c = blk(c, amc, mem, amx)
        sc = s.head(c).squeeze(-1)
        s.c_out = c if b.get('fm') is not None else None
        s.aux_out = s.head2(c).squeeze(-1) if (getattr(a, 'aux_w', 0) > 0 and s.training and 'pos' in b) else None
        s.aux3_out = s.head3(c).squeeze(-1) if (getattr(a, 'aux_cat', 0) > 0 and s.training and 'pos' in b) else None
        if getattr(a, 'pal', 0) and s.training and 'pos' in b:
            pb = s.pal(b['pos'], b.get('pal_cm', cm))
            if a.pal_drop > 0:
                pb = pb * (torch.rand(B, 1, device=cm.device) >= a.pal_drop).float()
            sc = sc + pb
        return sc


def aux_rank_loss(s, pos, cm):
    """Порядок показа прода: для пар кандидатов ленты «показан раньше (меньше pos) -> скор выше» логистическая потеря;
    среднее по парам внутри ленты, затем по лентам с хотя бы одной парой."""
    s = s.float()
    ok = cm & (pos >= 0)
    pair = ok[:, :, None] & ok[:, None, :] & (pos[:, :, None] < pos[:, None, :])
    l = F.softplus(-(s[:, :, None] - s[:, None, :])) * pair
    npair = pair.sum((1, 2))
    has = npair > 0
    return (l.sum((1, 2))[has] / npair[has]).mean() if has.any() else s.sum() * 0.0


def aux_list_loss(s, pos, cm, tau):
    """Порядок показа прода, listwise (E4 16.11, от v4): цель softmax(-pos/tau) по кандидатам ленты с известной позицией,
    кросс-энтропия с log_softmax скора головы2; среднее по лентам с хотя бы двумя такими кандидатами."""
    s = s.float()
    ok = cm & (pos >= 0)
    has = ok.sum(1) > 1
    if not has.any():
        return s.sum() * 0.0
    t = F.softmax((-pos.float() / tau).masked_fill(~ok, NEG), 1)
    ls = F.log_softmax(s.masked_fill(~ok, NEG), 1)
    return (-(t * ls).masked_fill(~ok, 0.0).sum(1))[has].mean()


def aux_cat_loss(s, pos, cm, cat, tau):
    """v6 19.11: порядок прода внутри категории. Для каждой группы кандидатов одной категории (>= 2 в ленте) — кросс-энтропия
    log_softmax скора по группе с целью softmax(-ранг внутри группы / tau); среднее по группам ленты, затем по лентам."""
    s = s.float()
    ok = cm & (pos >= 0)
    same = (
        (cat[:, :, None] == cat[:, None, :]) & ok[:, :, None] & ok[:, None, :]
    )  # B,M,M: [i, j] — j той же категории, что i
    r = (same & (pos[:, None, :] < pos[:, :, None])).sum(-1).float()  # сколько своих стоит выше
    n = same.sum(-1)
    lse = torch.logsumexp(s[:, None, :].expand(-1, s.shape[1], -1).masked_fill(~same, NEG), -1)
    tw = torch.exp(-r / tau) * ok
    t = tw / (same.float() * tw[:, None, :]).sum(-1).clamp(min=1e-9)
    use = ok & (n > 1)
    l = -(t * (s - lse)) * use
    ng = (use.float() / n.clamp(min=1).float()).sum(1)
    has = ng > 0
    return (l.sum(1)[has] / ng[has]).mean() if has.any() else s.sum() * 0.0


def cat_aux_loss(lo, y, cm, ccat, hcat, hm, oc_w):
    """E1 16.11: «категория клика» по состоянию пользователя. lo — (B,55): 54 логита категорий + логит «клик вне категорий истории».
    CE с целью = доли кликов ленты по категориям; BCE — есть ли в ленте клик по кандидату, чьей категории нет в (обрезанной) истории.
    Среднее по лентам train с хотя бы одним кликом."""
    lo = lo.float()
    clk = (y > 0) & cm
    has = clk.any(1)
    if not has.any():
        return lo.sum() * 0.0
    t = torch.zeros(lo.shape[0], 54, device=lo.device).scatter_add_(1, ccat, clk.float())
    t = t / t.sum(1, keepdim=True).clamp(min=1.0)
    ce = -(t * F.log_softmax(lo[:, :54], 1)).sum(1)
    inh = ((ccat[:, :, None] == hcat[:, None, :]) & hm[:, None, :]).any(2)
    oc = (clk & ~inh).any(1).float()
    bce = F.binary_cross_entropy_with_logits(lo[:, 54], oc, reduction='none')
    return (ce + oc_w * bce)[has].mean()


def loss_fn(score, y, cm, kind, w=None, pw=None):
    sc = score.float().masked_fill(~cm, NEG)
    tot = 0.0
    wm = (lambda v: (v * w).sum() / w.sum()) if w is not None else (lambda v: v.mean())
    for k in kind.split('+'):
        if k == 'sm':  # для каждого положительного: softmax против всех отрицательных ленты
            neg = torch.logsumexp(sc.masked_fill(y > 0, NEG), dim=1, keepdim=True)
            l = (torch.logaddexp(sc, neg) - sc) * y
            if (
                pw is not None
            ):  # E2: вес каждого клика (нормировка по числу кликов, не по сумме весов — иначе одиночный клик теряет вес)
                l = l * pw
            tot = tot + wm(l.sum(1) / y.sum(1).clamp(min=1))
        elif k == 'bce':
            l = F.binary_cross_entropy_with_logits(sc, y, reduction='none') * cm
            tot = tot + l.sum() / cm.sum() * 20
        elif k == 'approx':  # гладкая аппроксимация NDCG: ранг = 1 + сумма сигмоид разностей
            d = sc[:, None, :] - sc[:, :, None]
            r = 0.5 + (torch.sigmoid(d) * cm[:, None, :]).sum(-1)
            dcg = (y / torch.log2(1.0 + r)).sum(1)
            npos = y.sum(1).long().clamp(min=1)
            ideal = torch.cumsum(1.0 / torch.log2(torch.arange(sc.shape[1], device=sc.device).float() + 2.0), 0)[
                npos - 1
            ]
            tot = tot + wm(1.0 - dcg / ideal) * 8
        elif k == 'lam':  # попарная логистическая с весом |dNDCG|
            with torch.no_grad():
                rk = sc.argsort(1, descending=True).argsort(1).float()
                disc = 1.0 / torch.log2(rk + 2.0)
                npos = y.sum(1).long().clamp(min=1)
                ideal = torch.cumsum(1.0 / torch.log2(torch.arange(sc.shape[1], device=sc.device).float() + 2.0), 0)[
                    npos - 1
                ]
                dw = (disc[:, :, None] - disc[:, None, :]).abs() / ideal[:, None, None]
                pair = (y[:, :, None] > 0) & (y[:, None, :] == 0) & cm[:, None, :]
            l = F.softplus(-(sc[:, :, None] - sc[:, None, :])) * dw * pair
            tot = tot + wm(l.sum((1, 2))) * 0.5
    return tot


class EMA:
    def __init__(s, model, decay):
        s.p = [p for p in model.parameters()]
        s.e = [p.detach().clone() for p in s.p]
        s.decay, s.n = decay, 0

    @torch.no_grad()
    def update(s):
        s.n += 1
        d = min(s.decay, (1 + s.n) / (10 + s.n))
        torch._foreach_mul_(s.e, d)
        torch._foreach_add_(s.e, s.p, alpha=1 - d)

    @torch.no_grad()
    def swap(s):
        for p, e in zip(s.p, s.e):
            t = p.detach().clone()
            p.copy_(e)
            e.copy_(t)


def amp(a):
    return torch.autocast(
        'cuda',
        dtype=torch.float16 if getattr(a, 'fp16', 0) else torch.bfloat16,
        enabled=a.dev.startswith('cuda') and not getattr(a, 'no_amp', 0),
    )


def attach_x2(Pt, name, a, dd, ca=0, tmax=None):
    """v6k: признаки будущих показов товара для части данных (recheck/main/p72_x2_prep.py, p76_x2_prep_all.py).
    train: train_x2_all_i8.npy — все строки train в порядке cup3 (ca — номер первой строки части) или, если файла нет, train_x2_d1113.npy (ленты дней 11–13);
    val / test: <часть>_x2_i8.npy или <часть>_x2.npy. int8 хранит z-скоры с шагом 1/25. Возвращает наибольшее закодированное «время до конца данных» в train."""
    X2D = a.x2_dir
    fa = f'{X2D}/train_x2_all_i8.npy'
    if name == 'train' and os.path.exists(fa):
        x = np.load(fa, mmap_mode='r')[ca : ca + Pt.nc]
        assert len(x) == Pt.nc and x.shape[1] == a.x2, (x.shape, Pt.nc)
        off = Pt.c_off.cpu().clone()
        tm = float(np.asarray(x[::997, 0]).max())
        x = torch.from_numpy(np.ascontiguousarray(x))
    elif name == 'train':
        assert ca == 0 and Pt.n == len(load('train')['feed_id']), 'train_x2_d1113.npy подходит только для полного train'
        trx = np.load(f'{X2D}/train_x2_d1113.npy', mmap_mode='r')
        tfe = np.load(f'{X2D}/train_feeds_d1113.npy')
        cl = Pt.c_len.cpu()[tfe]
        off = torch.full((Pt.n,), -1, dtype=torch.long)
        off[tfe] = torch.cumsum(cl, 0) - cl
        assert int(cl.sum()) == len(trx), (int(cl.sum()), len(trx))
        tm = float(np.asarray(trx[::997, 0]).max())
        x = torch.from_numpy(np.ascontiguousarray(trx))
    else:
        fi = f'{X2D}/{name}_x2_i8.npy'
        xn = np.load(fi if os.path.exists(fi) else f'{X2D}/{name}_x2.npy')
        assert len(xn) == Pt.nc and xn.shape[1] == a.x2, (xn.shape, Pt.nc)
        if (
            tmax is not None
        ):  # время до конца данных: на val / test может быть больше, чем встречалось в train — обрезаем по train
            xn[:, 0] = np.minimum(xn[:, 0], np.asarray(tmax, xn.dtype))
        x = torch.from_numpy(xn)
        off = Pt.c_off.cpu().clone()
        tm = None
    Pt.x2_scale = (1.0 / 25.0) if x.dtype == torch.int8 else 1.0
    Pt.c_x2 = x.to(dd)
    Pt.x2_off = off.to(dd)
    return tm


def attach_cf(Pt, name, a, dd, ca=0):
    """gemini: attach v7 causal CF features (float16) aligned to cup3 row order."""
    p = f'{a.cf_dir}/{name}_cf.npy'
    x = np.load(p, mmap_mode='r')[ca : ca + Pt.nc, : a.cf] if name == 'train' else np.load(p)[:, : a.cf]
    assert len(x) == Pt.nc and x.shape[1] == a.cf, (p, x.shape, Pt.nc, a.cf)
    Pt.c_cf = torch.from_numpy(np.ascontiguousarray(x)).to(dd)


def train_x2_tmax(a):
    """наибольшее закодированное «время до конца данных» в train — в единицах хранения файла val / test (int8: ×25)"""
    fa = f'{a.x2_dir}/train_x2_all_i8.npy'
    if os.path.exists(fa):
        return float(np.asarray(np.load(fa, mmap_mode='r')[::9973, 0]).max()), True
    fd = f'{a.x2_dir}/train_x2_d1113.npy'
    if os.path.exists(fd):
        return float(np.asarray(np.load(fd, mmap_mode='r')[::997, 0]).max()), False
    return 48.0, True


def batch_on(P, E, idx, a, **kw):
    """Батч на устройстве модели; если данные лежат в оперативке (--data_dev cpu), собирается там и переносится на карту."""
    b = make_batch(P, E, idx.to(P.dev), a.hcap, **kw)
    if (
        getattr(P, 'c_x2', None) is not None
    ):  # v6j: строки X2 ленты идут подряд с P.x2_off; у лент без X2 смещение −1 (нули)
        xo = P.x2_off[idx.to(P.dev)]
        ar = torch.arange(b['cm'].shape[1], device=P.dev)
        xp = torch.where(b['cm'] & (xo[:, None] >= 0), xo[:, None] + ar[None], 0)
        b['x2'] = P.c_x2[xp].float() * getattr(P, 'x2_scale', 1.0) * (b['cm'] & (xo[:, None] >= 0))[..., None]
        if getattr(a, 'x2_zero', 0):
            b['x2'] = torch.zeros_like(b['x2'])
    if getattr(P, 'c_cf', None) is not None:
        b['cf_feat'] = P.c_cf[b['cp']].float() * b['cm'][..., None]
    if getattr(P, 'prand', None) is not None:
        b['w_ord'] = (1.0 - P.prand[idx.to(P.dev)].float()).clamp(0.0, 1.0)
    if str(P.dev) != str(a.dev):
        b = {k: v.to(a.dev, non_blocking=True) for k, v in b.items()}
    return b


@torch.no_grad()
def predict(model, P, E, a, feeds=None):
    model.eval()
    out = np.zeros(P.nc, np.float32)
    feeds = torch.arange(P.n) if feeds is None else feeds
    for idx in bucket_batches(P, feeds, a.bs, False, tok_budget=a.tok or 120000):
        b = batch_on(P, E, idx, a)
        with amp(a):
            sc = model(b)
            if P.c_pop2 is not None:  # два набора межленточных признаков (половины A и B) — усредняем
                sc = 0.5 * (sc.float() + model(batch_on(P, E, idx, a, pop_alt=True)).float())
        out[b['cp'][b['cm']].cpu().numpy()] = sc.float()[b['cm']].cpu().numpy()
    model.train()
    return out


def evaluate(score, P, mask=None):
    nd = ndcg_feeds(score, P.y_np(), P.off_np())
    return float(nd.mean() if mask is None else nd[mask].mean())


PRE_MODS = (
    'item.',
    'item_h.',
    'user.',
    'hcat.',
    'et.',
    'es.',
    'pos.',
    'in_h.',
    'enc.',
    'enc_norm.',
    'mask_tok',
    'ssl_head.',
)


def make_opt(model, lr, wd, pre_mult=1.0):
    gs = []
    for pre in (False, True) if pre_mult != 1.0 else (None,):
        sel = lambda n: pre is None or (n.startswith(PRE_MODS) == pre)
        dec = [
            p
            for n, p in model.named_parameters()
            if sel(n) and p.ndim >= 2 and 'bias.' not in n and not n.startswith('x2in.')
        ]
        nod = [
            p
            for n, p in model.named_parameters()
            if sel(n) and not (p.ndim >= 2 and 'bias.' not in n) and not n.startswith('x2in.')
        ]
        m = pre_mult if pre else 1.0
        gs += [{'params': dec, 'weight_decay': wd, 'lr_mult': m}, {'params': nod, 'weight_decay': 0.0, 'lr_mult': m}]
    gs += [
        {
            'params': [p for n, p in model.named_parameters() if n.startswith('x2in.')],
            'weight_decay': wd,
            'lr_mult': X2MULT.get('m', 1.0),
        }
    ]  # v6j
    return torch.optim.AdamW([g for g in gs if g['params']], lr=lr, betas=(0.9, 0.98))


MW = {}
X2MULT = {}
IPS = {}
MIXS = {}


def compact_emb(parts, dev):
    """Таблица эмбеддингов только для товаров, встречающихся в загруженных частях; индексы в частях переписываются (кусками, чтобы не держать лишнего на карте)."""
    parts = [p for p in parts if p is not None]
    ids = torch.unique(torch.cat([torch.unique(getattr(p, k)) for p in parts for k in ('c_eidx', 'h_eidx')]))
    ids = ids[ids >= 0]
    for p in parts:
        for k in ('c_eidx', 'h_eidx'):
            v = getattr(p, k)
            for i in range(0, len(v), 16_000_000):
                seg = v[i : i + 16_000_000]
                v[i : i + 16_000_000] = torch.where(
                    seg >= 0, torch.searchsorted(ids, seg.clamp(min=0)).to(v.dtype), seg
                )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return torch.from_numpy(np.ascontiguousarray(emb_table()[ids.cpu().numpy()])).to(dev)


def znorm_t(s, off, ln):
    """z-нормировка скоров внутри ленты (numpy): off — начала лент, ln — длины."""
    mu = np.add.reduceat(s, off) / ln
    d = s - np.repeat(mu, ln)
    return d / np.repeat(np.maximum(np.sqrt(np.add.reduceat(d * d, off) / ln), 1e-6), ln)


def concat_parts(V, T, soft_v, soft_t):
    """val и test как одна часть данных: у лент val есть настоящие метки, у всех кандидатов — мягкая метка учителя (c_soft)."""
    from types import SimpleNamespace

    cat = lambda k: None if getattr(V, k) is None else torch.cat([getattr(V, k), getattr(T, k)])
    P = SimpleNamespace(name='val+test', dev=V.dev, n=V.n + T.n, nc=V.nc + T.nc, nh=V.nh + T.nh)
    for k in (
        'c_len',
        'h_len',
        'ts',
        'uemb',
        'c_eidx',
        'c_cat',
        'c_f',
        'h_eidx',
        'h_cat',
        'h_et',
        'h_es',
        'c_pop',
        'c_pop2',
    ):
        setattr(P, k, cat(k))
    P.c_item = P.h_item = P.c_pos = None
    P.c_y = torch.cat([V.c_y, torch.zeros(T.nc, dtype=V.c_y.dtype, device=V.dev)])
    P.c_off = torch.cumsum(P.c_len, 0) - P.c_len
    P.h_off = torch.cumsum(P.h_len, 0) - P.h_len
    P.c_soft = torch.from_numpy(np.concatenate([soft_v, soft_t]).astype(np.float32)).to(V.dev)
    P.f_true = torch.zeros(P.n, dtype=torch.bool, device=V.dev)
    return P


def ssl_pretrain(model, parts, E, a, log):
    """v6 19.11: отдельный этап самообучения — только потеря восстановления замаскированных событий истории (Net.ssl_loss), по историям train / val / test."""
    opt = make_opt(model, a.ssl_pre_lr, a.wd)
    scaler = torch.amp.GradScaler('cuda', enabled=bool(getattr(a, 'fp16', 0)) and a.dev.startswith('cuda'))
    gen = torch.Generator().manual_seed(a.seed + 1000)
    n = a.ssl_pre
    warm = min(1000, n // 10)
    sched = lambda i: min(1.0, (i + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1.0, i / n)))
    t0 = time.time()
    run = 0.0
    nr = 0
    model.train()
    for i in range(n):
        for g in opt.param_groups:
            g['lr'] = a.ssl_pre_lr * sched(i)
        r = torch.rand(1, generator=gen).item()
        Ps = (
            parts[0]
            if (r < a.ssl_pre_tr or len(parts) == 1)
            else (parts[1] if (len(parts) == 2 or r < a.ssl_pre_tr + (1 - a.ssl_pre_tr) / 3) else parts[2])
        )
        b = batch_on(Ps, E, torch.randint(0, Ps.n, (a.ssl_bs,), generator=gen), a)
        with amp(a):
            ls = model.ssl_loss(b, a.ssl_rate, a.ssl_temp, a.ssl_cap)
        opt.zero_grad(set_to_none=True)
        scaler.scale(ls).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if i % 10 == 0:
            run += ls.item()
            nr += 1
        if (i + 1) % 500 == 0 or i + 1 == n:
            el = time.time() - t0
            log(
                f'  ssl_pre step {i + 1}/{n} ssl {run / max(nr, 1):.4f} lr {a.ssl_pre_lr * sched(i):.2e} {el:.0f}s eta {el / (i + 1) * (n - i - 1) / 60:.1f}m'
            )
            run = 0.0
            nr = 0
    del opt
    return model


POPSPLIT = {'n': 0, 'before': None, 'after': None}


def pop_split_mask(x, cm, a, step, log):
    """v6 19.11: раздельное обнуление блоков счётчиков, чтобы доли состояний «нет ничего / только показы / только история / оба»
    в обучении совпали с целевыми (по умолчанию — private). Первые 200 батчей — сверка долей по реальным батчам, в лог."""
    assert x.shape[-1] == 6, '--pop_split только для --pop 6'
    bb, bs, bh, bn, sd, hd = [float(v) for v in a.pop_split.split(',')]
    assert abs(bb + bs + bh + bn - 1) < 1e-6
    S = x[..., 0] > 0
    H = x[..., 2] > 0
    both = S & H
    r = torch.rand(cm.shape, device=x.device)
    keep_s = (both & (r < bb + bs)) | (S & ~H & (r >= sd))
    keep_h = (both & ((r < bb) | ((r >= bb + bs) & (r < bb + bs + bh)))) | (H & ~S & (r >= hd))
    out = torch.cat([x[..., :2] * keep_s[..., None].to(x.dtype), x[..., 2:] * keep_h[..., None].to(x.dtype)], -1)
    if POPSPLIT['n'] < 200:

        def st(s_, h_):
            m = cm.float()
            n = m.sum()
            return (
                torch.stack(
                    [((~s_ & ~h_) * m).sum(), ((s_ & ~h_) * m).sum(), ((~s_ & h_) * m).sum(), ((s_ & h_) * m).sum()]
                )
                / n
            )

        s0, s1 = st(S, H), st(keep_s & S, keep_h & H)
        POPSPLIT['before'] = s0 if POPSPLIT['before'] is None else POPSPLIT['before'] + s0
        POPSPLIT['after'] = s1 if POPSPLIT['after'] is None else POPSPLIT['after'] + s1
        POPSPLIT['n'] += 1
        if POPSPLIT['n'] == 200:
            f = lambda v: ' / '.join(f'{float(t) / 200:.4f}' for t in v)
            log(
                f'  pop_split {a.pop_split}: доли «ничего / только показы / только история / оба» в 200 батчах: до {f(POPSPLIT["before"])}; после {f(POPSPLIT["after"])}'
            )
    return out


def train_loop(
    model,
    P,
    E,
    feeds,
    a,
    epochs,
    lr,
    bs,
    warm,
    log,
    ema=None,
    evalf=None,
    eval_every=0,
    seed=0,
    ckpt_fn=None,
    aug=False,
    mix=None,
    sslp=None,
):
    opt = make_opt(model, lr, a.wd, getattr(a, 'pre_lr_mult', 1.0) if (aug and getattr(a, 'ssl_pre', 0) > 0) else 1.0)
    if len(opt.param_groups) > 2:
        log('множители lr групп:', [(g['lr_mult'], sum(p.numel() for p in g['params'])) for g in opt.param_groups])
    scaler = torch.amp.GradScaler('cuda', enabled=bool(getattr(a, 'fp16', 0)) and a.dev.startswith('cuda'))
    gen = torch.Generator().manual_seed(seed)
    n_ep = math.ceil(epochs)
    batches = []
    for ep in range(n_ep):
        bl = bucket_batches(P, feeds, bs, True, gen, tok_budget=a.tok or None)
        if ep + 1 > epochs:
            bl = bl[: int(len(bl) * (epochs - ep))]
        batches += bl
    total = len(batches)
    sched = lambda i: min(1.0, (i + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1.0, i / total)))
    t0 = time.time()
    run = 0.0
    nrun = 0
    arun = 0.0
    narun = 0
    crun = 0.0
    ncrun = 0
    srun = 0.0
    nsrun = 0
    frun = 0.0
    nfrun = 0
    model.train()
    DBG = getattr(a, 'dbg_fp16', 0)
    bad = []
    if DBG:

        def _hk(nm):
            def h(m, inp, out):
                o = out[0] if isinstance(out, (tuple, list)) else out
                if torch.is_tensor(o) and o.is_floating_point() and not torch.isfinite(o).all():
                    bad.append(
                        f'{nm}:{o.dtype}:absmax_in={max((float(x.detach().float().abs().max()) for x in inp if torch.is_tensor(x) and x.is_floating_point() and x.numel()), default=-1):.3g}'
                    )

            return h

        bb = []

        def _bk(nm):
            def h(m, gin, gout):
                fo = all(torch.isfinite(g).all() for g in gout if g is not None)
                fi = all(torch.isfinite(g).all() for g in gin if g is not None)
                if fo and not fi:
                    bb.append(
                        f'{nm}:{type(m).__name__}:gout_absmax={max((float(g.float().abs().max()) for g in gout if g is not None), default=-1):.3g}'
                    )

            return h

        for nm, m in model.named_modules():
            m.register_forward_hook(_hk(nm or 'model'))
            if nm and len(list(m.children())) == 0:
                m.register_full_backward_hook(_bk(nm))
    for i, idx in enumerate(batches):
        for g in opt.param_groups:
            g['lr'] = lr * sched(i) * g.get('lr_mult', 1.0)
        b = batch_on(P, E, idx, a, pop_alt=(i % 2 == 1))
        if getattr(a, 'pal', 0):
            b['pal_cm'] = b['cm']  # ранги позиции считаются по исходной ленте, до прореживания
        tpw = None
        if (
            aug and getattr(a, 'tailw', 1.0) != 1.0 and 'pos' in b
        ):  # v6 H6: до прореживания — место от конца считается по исходной ленте
            big = b['pos'].masked_fill(~b['cm'], -1)
            e = (big[:, None, :] > big[:, :, None]).sum(-1)  # сколько кандидатов ленты стоит ниже по pos
            ec = e.masked_fill(b['y'] <= 0, 10**6)
            tail = (b['y'] > 0) & (e == ec.min(1, keepdim=True).values) & (e <= a.tailk)
            tpw = torch.where(tail, torch.full_like(b['y'], a.tailw), torch.ones_like(b['y']))
            if i % 2000 == 0:
                log(
                    f'  tail: доля кликов батча с весом {a.tailw}: {float(tail.sum() / (b["y"] > 0).sum().clamp(min=1)):.3f}'
                )
        if aug and getattr(a, 'pop_split', '') and 'pop' in b:
            b['pop'] = pop_split_mask(b['pop'], b['cm'], a, i, log)
        elif aug and getattr(a, 'pop_drop', 0) > 0 and 'pop' in b:
            pk = (torch.rand(b['cm'].shape, device=a.dev) > a.pop_drop).float()[..., None]
            kn = getattr(a, 'pop_drop_n', 0)
            # v6h 20.11: при --pop_drop_n K обнуляются только первые K столбцов (счётчики самого товара); остальные столбцы (напр. счётчики кластера, покрытие 100 % на test) не трогаются
            b['pop'] = (
                b['pop'] * pk
                if (kn <= 0 or kn >= b['pop'].shape[-1])
                else torch.cat([b['pop'][..., :kn] * pk, b['pop'][..., kn:]], -1)
            )
        if aug and getattr(a, 'x2_drop', 0) > 0 and 'x2' in b:  # v6k: часть лент учится без признаков будущих показов
            b['x2'] = b['x2'] * (torch.rand(len(idx), 1, 1, device=a.dev) >= a.x2_drop).float()
        if aug and getattr(a, 'cf_drop', 0) > 0 and 'cf_feat' in b:
            b['cf_feat'] = b['cf_feat'] * (torch.rand(b['cm'].shape, device=a.dev) >= a.cf_drop).float()[..., None]
        if aug and a.cdrop > 0:
            pr = torch.rand(len(idx), 1, device=a.dev) * a.cdrop
            b['cm'] = b['cm'] & ((torch.rand(b['cm'].shape, device=a.dev) > pr) | (b['y'] > 0))
        if aug and a.hdrop > 0:
            keep = (b['hl'].float() * (1 - torch.rand(len(idx), device=a.dev) * a.hdrop)).ceil()
            b['hm'] = b['hm'] & (torch.arange(b['hm'].shape[1], device=a.dev)[None] < keep[:, None])
        with amp(a):
            sc = model(b)
        if DBG:
            gi = {}
            if sc.requires_grad:
                sc.register_hook(
                    lambda g: gi.__setitem__(
                        'sc', (str(g.dtype), bool(torch.isfinite(g).all()), float(g.float().abs().max()))
                    )
                )
            if getattr(model, 'aux_out', None) is not None and model.aux_out.requires_grad:
                model.aux_out.register_hook(
                    lambda g: gi.__setitem__(
                        'aux', (str(g.dtype), bool(torch.isfinite(g).all()), float(g.float().abs().max()))
                    )
                )
        if (
            'soft' in b
        ):  # дообучение с псевдоразметкой: ленты с настоящими метками — обычная функция потерь, остальные — к распределению учителя
            tru = b['tru']
            ps = ~tru
            nt, npz = int(tru.sum()), int(ps.sum())
            loss = 0.0
            if nt:
                loss = loss + loss_fn(sc[tru], b['y'][tru], b['cm'][tru], a.loss) * nt
            if npz:
                tt = (b['soft'][ps] * a.pl_T).masked_fill(~b['cm'][ps], NEG)
                ss = sc[ps].float().masked_fill(~b['cm'][ps], NEG)
                pt_ = F.softmax(tt, 1)
                loss = loss + a.pl_w * (pt_ * (F.log_softmax(tt, 1) - F.log_softmax(ss, 1))).sum(1).mean() * npz
            loss = loss / (nt + npz)
        else:
            loss = loss_fn(
                sc,
                b['y'],
                b['cm'],
                a.loss,
                MW['w'][torch.bucketize(b['cl'], MW['e'], right=True)] if (aug and 'w' in MW) else None,
                (lambda ip: tpw if ip is None else (ip if tpw is None else ip * tpw))(
                    IPS['w'][torch.bucketize(b['pos'], IPS['e'], right=True)]
                    if (aug and 'w' in IPS and 'pos' in b)
                    else None
                ),
            )
        if getattr(a, 'aux_w', 0) > 0 and getattr(model, 'aux_out', None) is not None:
            acm = b['cm']
            if getattr(a, 'aux_clean', 0):
                lc = b['pos'].masked_fill(b['y'] <= 0, -1).max(1, keepdim=True).values  # pos последнего клика ленты
                acm = acm & (b['pos'] < lc)
            if 'w_ord' in b:
                acm_ord = acm & (b['w_ord'][:, None] > 0.5)
                la = (
                    aux_list_loss(model.aux_out, b['pos'], acm_ord, a.aux_tau)
                    if getattr(a, 'aux_kind', 'pair') == 'list'
                    else aux_rank_loss(model.aux_out, b['pos'], acm_ord)
                )
            else:
                la = (
                    aux_list_loss(model.aux_out, b['pos'], acm, a.aux_tau)
                    if getattr(a, 'aux_kind', 'pair') == 'list'
                    else aux_rank_loss(model.aux_out, b['pos'], acm)
                )
            loss = loss + a.aux_w * la
            if i % 10 == 0:
                arun += la.item()
                narun += 1
        if getattr(a, 'aux_cat', 0) > 0 and getattr(model, 'aux3_out', None) is not None:
            l3 = aux_cat_loss(
                model.aux3_out,
                b['pos'],
                (b['cm'] & (b['w_ord'][:, None] > 0.5)) if 'w_ord' in b else b['cm'],
                b['ccat'],
                a.aux_ctau,
            )
            loss = loss + a.aux_cat * l3
            if i % 10 == 0:
                crun += l3.item()
                ncrun += 1
        if getattr(a, 'cat_w', 0) > 0 and getattr(model, 'cat_out', None) is not None:
            lc = cat_aux_loss(model.cat_out, b['y'], b['cm'], b['ccat'], b['hcat'], b['hm'], a.cat_oc)
            loss = loss + a.cat_w * lc
            if i % 10 == 0:
                crun += lc.item()
                ncrun += 1
        if (
            aug and getattr(a, 'ssl_w', 0) > 0 and i % a.ssl_every == 0
        ):  # v6: самообучение на историях (только при обучении на train)
            with amp(a):
                ls = model.ssl_loss(b, a.ssl_rate, a.ssl_temp, a.ssl_cap)
                if sslp and a.ssl_vt and i % a.ssl_vt == 0:
                    Ps = (
                        sslp[0] if (len(sslp) == 1 or torch.rand(1, generator=gen).item() < 0.34) else sslp[1]
                    )  # val : test = 1 : 2, как их размеры
                    ls = 0.5 * (
                        ls
                        + model.ssl_loss(
                            batch_on(Ps, E, torch.randint(0, Ps.n, (a.ssl_bs,), generator=gen), a),
                            a.ssl_rate,
                            a.ssl_temp,
                            a.ssl_cap,
                        )
                    )
            loss = loss + a.ssl_w * ls
            if i % 10 == 0:
                srun += ls.item()
                nsrun += 1
        if (
            aug and getattr(a, 'fssl_w', 0) > 0 and sslp and a.fssl_vt and i % a.fssl_vt == 0
        ):  # v6i: самообучение на кандидатах лент val/test (без меток)
            Pf = sslp[0] if (len(sslp) == 1 or torch.rand(1, generator=gen).item() < 0.34) else sslp[1]
            with amp(a):
                lfs = model.fssl_loss(
                    batch_on(
                        Pf,
                        E,
                        torch.randint(0, Pf.n, (a.fssl_bs,), generator=gen),
                        a,
                        pop_alt=bool(torch.rand(1, generator=gen).item() < 0.5),
                    ),
                    a.fssl_rate,
                )
            loss = loss + a.fssl_w * lfs
            frun += lfs.item()
            nfrun += 1
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if DBG:
            ng = [n for n, p_ in model.named_parameters() if p_.grad is not None and not torch.isfinite(p_.grad).all()]
            log(
                f'DBG {i} scale {scaler.get_scale():.3g} loss {float(loss):.4f} sc_fin {bool(torch.isfinite(sc).all())} sc_absmax {float(sc.detach().float().abs().max()):.3g} '
                f'bad_mod {len(bad)} {bad[:3]} bad_grad {len(ng)} {ng[:3]} bwd_src {bb[:4]} gi {gi}'
                + (f' cat {float(lc):.4f}' if getattr(model, 'cat_out', None) is not None else '')
            )
            bad.clear()
            bb.clear()
            if i + 1 >= DBG:
                sys.exit(0)
        scaler.step(opt)
        scaler.update()
        if ema is not None:
            ema.update()
        if (
            mix is not None and (i + 1) % a.mix_every == 0
        ):  # v6: шаг по батчу val (метки без смещения показа, состав лент как в test)
            Vm, vf = mix
            if 'perm' not in MIXS or MIXS['at'] + a.mix_bs > len(vf):
                MIXS['perm'] = vf[torch.randperm(len(vf), generator=gen)]
                MIXS['at'] = 0
                MIXS['ep'] = MIXS.get('ep', 0) + 1
            vi = MIXS['perm'][MIXS['at'] : MIXS['at'] + a.mix_bs]
            MIXS['at'] += a.mix_bs
            vb = batch_on(Vm, E, vi, a)
            with amp(a):
                scv = model(vb)
            lv = loss_fn(scv, vb['y'], vb['cm'], 'sm')
            opt.zero_grad(set_to_none=True)
            scaler.scale(lv).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                ema.update()
            if (i + 1) % 4000 == 0:
                log(f'  mix val: проход {MIXS["ep"]}, потеря {lv.item():.4f}')
        run += loss.item() if i % 10 == 0 else 0.0
        nrun += i % 10 == 0
        if (i + 1) % 200 == 0 or i + 1 == total:
            el = time.time() - t0
            pk_gb = f' pk={torch.cuda.max_memory_allocated() / 1e9:.1f}G' if a.dev.startswith('cuda') else ''
            log(
                f'  step {i + 1}/{total} loss {run / max(nrun, 1):.4f}'
                + (f' aux {arun / max(narun, 1):.4f}' if narun else '')
                + (f' cat {crun / max(ncrun, 1):.4f}' if ncrun else '')
                + (f' ssl {srun / max(nsrun, 1):.4f}' if nsrun else '')
                + (f' fssl {frun / max(nfrun, 1):.4f}' if nfrun else '')
                + f' lr {lr * sched(i):.2e}{pk_gb} {el:.0f}s eta {el / (i + 1) * (total - i - 1) / 60:.1f}m'
            )
            run = 0.0
            nrun = 0
            arun = 0.0
            narun = 0
            crun = 0.0
            ncrun = 0
            srun = 0.0
            nsrun = 0
            frun = 0.0
            nfrun = 0
        if evalf is not None and eval_every and ((i + 1) % eval_every == 0) and i + 1 < total:
            evalf(i + 1)
            if ckpt_fn is not None:
                ckpt_fn()
    return model


def main():
    a = get_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(a.threads)
    if a.dev.startswith('cuda'):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if a.mem_frac > 0:
            torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    out = f'{a.out}/{a.name}'
    os.makedirs(out, exist_ok=True)
    lf = open(f'{out}/log.txt', 'a')

    def log(*x):
        s = ' '.join(str(v) for v in x)
        print(s, flush=True)
        lf.write(s + '\n')
        lf.flush()

    assert a.henc in ('tf', 'gru') and (a.henc == 'tf' or a.arch == 'xdec'), (a.henc, a.arch)
    log('ARGS', ' '.join(sys.argv[1:]))
    json.dump(vars(a), open(f'{out}/args.json', 'w'), indent=1)
    cuda = a.dev.startswith('cuda')
    t0 = time.time()
    dd = a.data_dev or a.dev
    E = None if a.emb_compact else load_emb(dd, in_ram=cuda and dd != 'cpu')
    V = Part('val', dd, 0, a.val_feeds or None, items=False, pop=a.pop)
    T = None if a.no_test else Part('test', dd, items=False, pop=a.pop)
    late = val_split(V.ts.cpu().numpy())
    log(f'data val {V.n} (late {late.sum()}) test {T.n if T else 0} {time.time() - t0:.0f}s')
    if a.x2 > 0 and a.stage != 'x2':  # v6k: обучение с нуля с признаками будущих показов
        tmx, full = train_x2_tmax(a)
        xi8 = os.path.exists(f'{a.x2_dir}/val_x2_i8.npy')
        tmv = tmx if (full == xi8) else (tmx * 25.0 if xi8 else tmx / 25.0)
        attach_x2(V, 'val', a, dd, tmax=tmv)
        if T is not None:
            attach_x2(T, 'test', a, dd, tmax=tmv)
        log(
            f'X2: столбцов {a.x2}, каталог {a.x2_dir}, полный файл train: {full}, доля лент без X2 при обучении {a.x2_drop}'
        )
    if a.cf > 0:
        attach_cf(V, 'val', a, dd)
        if T is not None:
            attach_cf(T, 'test', a, dd)
        log(f'CF: cols {a.cf}, dir {a.cf_dir}, cf_drop {a.cf_drop}')
    model = Net(a).to(a.dev)
    log('params', sum(p.numel() for p in model.parameters()) / 1e6, 'M')
    metrics = {}
    pre_path = a.ckpt or f'{out}/pre.pt'
    if a.stage == 'x2':  # v6j: доучивание готовой сети с признаками будущих показов на днях train, где они посчитаны
        assert a.ckpt and a.x2 > 0, 'для --stage x2 нужны --ckpt и --x2'
        tmx, full = train_x2_tmax(a)
        xi8 = os.path.exists(f'{a.x2_dir}/val_x2_i8.npy')
        tmv = (
            tmx if (full == xi8) else (tmx * 25.0 if xi8 else tmx / 25.0)
        )  # единицы файла val / test могут отличаться от train (int8 против float16)
        attach_x2(V, 'val', a, dd, tmax=tmv)
        if T is not None:
            attach_x2(T, 'test', a, dd, tmax=tmv)
        tfe = (
            np.arange(len(load('train')['feed_id']))
            if (a.x2_all and full)
            else (
                np.load(f'{a.x2_dir}/train_feeds_d1113.npy')
                if os.path.exists(f'{a.x2_dir}/train_feeds_d1113.npy')
                else np.flatnonzero(np.asarray(load('train')['ts']) >= 1789592448)
            )
        )
        state = torch.load(a.ckpt, map_location=a.dev)
        # Gemini v2: exact zero-init column expansion for pop 6->14 and cf 18->24
        if 'cf.0.weight' in state and state['cf.0.weight'].shape != model.cf[0].weight.shape:
            w_old = state['cf.0.weight']
            w_new = torch.zeros_like(model.cf[0].weight)
            nf_old, nf_new = w_old.shape[1], w_new.shape[1]
            assert nf_new - nf_old == 16 and a.pop == 14, (nf_old, nf_new, a.pop)
            nf_base = nf_old - 12
            w_new[:, :nf_base] = w_old[:, :nf_base]
            w_new[:, nf_base : nf_base + 6] = w_old[:, nf_base : nf_base + 6]
            w_new[:, nf_base + 14 : nf_base + 20] = w_old[:, nf_base + 6 : nf_base + 12]
            state['cf.0.weight'] = w_new
            log(f'expanded cf.0.weight {tuple(w_old.shape)} -> {tuple(w_new.shape)} (pop 6->14 zero-init)')
        if 'x2in.0.weight' in state and state['x2in.0.weight'].shape != model.x2in[0].weight.shape:
            w_old = state['x2in.0.weight']
            w_new = torch.zeros_like(model.x2in[0].weight)
            assert w_new.shape[1] > w_old.shape[1], (w_old.shape, w_new.shape)
            w_new[:, : w_old.shape[1]] = w_old
            state['x2in.0.weight'] = w_new
            log(f'expanded x2in.0.weight {tuple(w_old.shape)} -> {tuple(w_new.shape)} (x2+fnew10 zero-init)')
        if 'cfin.0.weight' in state and state['cfin.0.weight'].shape != model.cfin[0].weight.shape:
            w_old = state['cfin.0.weight']
            w_new = torch.zeros_like(model.cfin[0].weight)
            assert w_new.shape[1] > w_old.shape[1], (w_old.shape, w_new.shape)
            w_new[:, : w_old.shape[1]] = w_old
            state['cfin.0.weight'] = w_new
            log(f'expanded cfin.0.weight {tuple(w_old.shape)} -> {tuple(w_new.shape)} (cf+istat zero-init)')
        mk = model.load_state_dict(state, strict=False)
        log(
            'загружено',
            a.ckpt,
            '| новых параметров:',
            list(mk.missing_keys),
            '| лишних в файле:',
            len(mk.unexpected_keys),
        )
        assert all(k.startswith(('x2in.', 'cfin.')) for k in mk.missing_keys), mk.missing_keys
        s0 = predict(model, V, E, a)
        log(
            f'до доучивания (zero-init check, должно совпасть с исходной сетью): zs val all {evaluate(s0, V):.5f} late {evaluate(s0, V, late):.5f}'
        )
        P = Part('train', dd, 0, None, half=cuda, items=False, pop=a.pop)
        attach_x2(P, 'train', a, dd)
        if a.prand_path and os.path.exists(a.prand_path):
            P.prand = torch.from_numpy(np.load(a.prand_path).astype(np.float32)).to(dd)
            log(f'Loaded p_random_fixed: mean={float(P.prand.mean()):.4f}')
        if a.cf > 0:
            attach_cf(P, 'train', a, dd)
        log(
            f'train: лент для доучивания {len(tfe)} из {P.n}, столбцов X2 {a.x2}, полный файл признаков: {full}; контроль с нулевыми X2: {bool(a.x2_zero)} {time.time() - t0:.0f}s'
        )
        X2MULT['m'] = a.x2_mult
        ema = EMA(model, a.ema)

        def evalf(step):
            ema.swap()
            sv = predict(model, V, E, a)
            ema.swap()
            log(
                f'EVAL step {step} zs val all {evaluate(sv, V):.4f} late {evaluate(sv, V, late):.4f} early {evaluate(sv, V, ~late):.4f} [{(time.time() - t0) / 60:.1f}m]'
            )

        train_loop(
            model,
            P,
            E,
            torch.from_numpy(tfe),
            a,
            a.x2_epochs,
            a.x2_lr,
            a.bs,
            a.x2_warm,
            log,
            ema,
            evalf,
            a.eval_every,
            a.seed,
            None,
            aug=True,
        )
        ema.swap()
        torch.save(model.state_dict(), f'{out}/pre.pt')
        del P
        s = predict(model, V, E, a)
        np.save(f'{out}/val_zs.npy', s)
        metrics.update(
            zs_all=evaluate(s, V),
            zs_late=evaluate(s, V, late),
            zs_early=evaluate(s, V, ~late),
            base_all=evaluate(s0, V),
            base_late=evaluate(s0, V, late),
        )
        cov = (V.c_x2[:, -1] > 0).cpu().numpy()
        log(
            'ZS',
            json.dumps(metrics),
            f'| покрытых строк val {cov.mean():.4f}; корр. с исходной сетью: все {np.corrcoef(s, s0)[0, 1]:.4f}, покрытые {np.corrcoef(s[cov], s0[cov])[0, 1]:.4f}',
        )
        if T is not None:
            np.save(f'{out}/test_zs.npy', predict(model, T, E, a))
        json.dump(metrics, open(f'{out}/metrics.json', 'w'), indent=1)
        log('DONE', json.dumps(metrics), f'{(time.time() - t0) / 60:.1f}m')
        return

    if a.stage in ('pre', 'all') and not os.path.exists(f'{out}/pre.pt'):
        hi = a.train_lo + a.train_feeds if a.train_feeds else None
        P = Part('train', dd, a.train_lo, hi, half=cuda, items=False, pop=a.pop)
        Hd = Part('train', dd, a.hold_lo, a.hold_lo + a.hold, half=cuda, items=False, pop=a.pop) if a.hold else None
        assert Hd is None or hi is None or hi <= a.hold_lo or a.train_lo >= a.hold_lo + a.hold, (
            'отложенные ленты пересекаются с обучением'
        )
        assert not (a.hold and hi is None), (
            'с --hold нужен --train_feeds (обучение не должно заходить в отложенные ленты)'
        )
        if a.x2 > 0:
            c_all = load('train')['c_off']
            attach_x2(P, 'train', a, dd, ca=int(c_all[a.train_lo]))
            if Hd is not None:
                attach_x2(Hd, 'train', a, dd, ca=int(c_all[a.hold_lo]))
        if a.cf > 0:
            c_all = load('train')['c_off']
            attach_cf(P, 'train', a, dd, ca=int(c_all[a.train_lo]))
            if Hd is not None:
                attach_cf(Hd, 'train', a, dd, ca=int(c_all[a.hold_lo]))
        if a.prand_path and os.path.exists(a.prand_path):
            P.prand = torch.from_numpy(np.load(a.prand_path)[a.train_lo : a.train_lo + P.n].astype(np.float32)).to(dd)
            log(f'Loaded p_random_fixed (pre): mean={float(P.prand.mean()):.4f} len={len(P.prand)}')
        if a.emb_compact:
            E = compact_emb([V, T, P, Hd], dd)
            log('компактная таблица эмбеддингов', tuple(E.shape))
        vram_str = f' | cuda_alloc={torch.cuda.memory_allocated() / 1e9:.2f}GB' if cuda else ''
        log(f'train feeds {P.n} cands {P.nc} hist {P.nh} {time.time() - t0:.0f}s{vram_str}')
        if getattr(a, 'ssl_pre', 0) > 0:
            log(
                f'самообучение до ранжирования: {a.ssl_pre} шагов, батч {a.ssl_bs}, lr {a.ssl_pre_lr}, доля train {a.ssl_pre_tr}'
            )
            ssl_pretrain(model, [x for x in (P, V, T) if x is not None], E, a, log)
            torch.save(model.state_dict(), f'{out}/sslpre.pt')
            if cuda:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        if a.mw and T is not None:
            e = torch.tensor([8, 12, 20, 31, 32, 50, 80, 120, 180, 250], device=dd)
            ft_ = torch.bincount(torch.bucketize(T.c_len, e, right=True), minlength=11).float() / T.n
            fr_ = torch.bincount(torch.bucketize(P.c_len, e, right=True), minlength=11).float() / P.n
            MW['e'] = e.to(a.dev)
            MW['w'] = (ft_ / fr_).clamp(0.25, 4.0).to(a.dev)
            log('веса лент по длине:', [round(float(x), 2) for x in MW['w']])
        if getattr(a, 'ips', 0) > 0:
            assert P.c_pos is not None, 'для --ips нужен c_pos в train'
            e = torch.tensor([1, 2, 3, 5, 8, 13, 20, 30, 50, 80, 130, 200, 300])
            nf = min(P.n, 600000)
            m = int(P.c_len[:nf].sum())  # кривая по первым 600 тыс. лент (экономия памяти пода; кривая устойчива)
            pos = P.c_pos[:m].cpu().long()
            y = P.c_y[:m].cpu().long()
            fid = torch.repeat_interleave(torch.arange(nf), P.c_len[:nf].cpu())
            last = torch.zeros(nf, dtype=torch.long).scatter_reduce_(0, fid, pos, 'amax', include_self=False)
            keep = pos < last[fid]  # без последнего по pos кандидата ленты (лента train обрезана у последнего клика)
            bk = torch.bucketize(pos, e, right=True)
            cnt = torch.bincount(bk[keep], minlength=len(e) + 1).double()
            clk = torch.bincount(bk[keep], weights=y[keep].double(), minlength=len(e) + 1)
            ctr = clk / cnt.clamp(min=1)
            ref = ctr[cnt > 0][0]  # CTR первой непустой корзины (pos может начинаться с 0 или 1)
            w = ((ref / ctr.clamp(min=1e-6)) ** a.ips).clamp(1.0, a.ips_cap)
            npos = torch.bincount(bk, weights=y.double(), minlength=len(e) + 1)
            w = w / ((w * npos).sum() / npos.sum())  # среднее по всем кликам train = 1
            IPS['e'] = e.to(a.dev)
            IPS['w'] = w.float().to(a.dev)
            log('IPS: CTR по позиции', [round(float(x), 4) for x in ctr], 'клики', [int(x) for x in npos])
            log('IPS: веса кликов', [round(float(x), 3) for x in IPS['w']])
            del pos, y, fid, last, keep, bk
        ema = EMA(model, a.ema)

        def evalf(step):
            ema.swap()
            s = predict(model, V, E, a)
            torch.save(model.state_dict(), f'{out}/pre_tmp.pt')
            np.save(f'{out}/val_tmp.npy', s)
            ema.swap()
            log(
                f'EVAL step {step} zs val all {evaluate(s, V):.4f} late {evaluate(s, V, late):.4f} early {evaluate(s, V, ~late):.4f} [{(time.time() - t0) / 60:.1f}m]'
                + (f' | hold {evaluate(predict(model, Hd, E, a), Hd):.4f}' if Hd is not None else '')
            )
            gd = os.environ.get('GDRIVE_BACKUP_DIR', '')
            if gd:
                import subprocess

                subprocess.Popen(
                    ['rclone', '--config', '/content/rclone.conf', 'copy', f'{out}/pre_tmp.pt', gd],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                subprocess.Popen(
                    ['rclone', '--config', '/content/rclone.conf', 'copy', f'{out}/val_tmp.npy', gd],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

        def ckpt_fn():
            ema.swap()
            torch.save(model.state_dict(), f'{out}/pre_tmp.pt')
            ema.swap()

        feeds_tr = torch.arange(P.n)
        if a.day_min:
            dtr = P.ts.cpu().numpy() // 86400
            feeds_tr = torch.from_numpy(np.flatnonzero(dtr >= a.day_min))
            log(f'свежие ленты: день >= {a.day_min}: {len(feeds_tr)} из {P.n}')
        mix = None
        if getattr(a, 'mix_val', 0):
            vf = torch.arange(V.n)[torch.from_numpy(~late)] if a.mix_val == 1 else torch.arange(V.n)
            mix = (V, vf)
            log(
                f'подмешивание val: лент {len(vf)} ({"ранняя половина" if a.mix_val == 1 else "весь val"}), шаг каждые {a.mix_every}, батч {a.mix_bs}'
            )
        train_loop(
            model,
            P,
            E,
            feeds_tr,
            a,
            a.epochs,
            a.lr,
            a.bs,
            a.warm,
            log,
            ema,
            evalf,
            a.eval_every,
            a.seed,
            ckpt_fn,
            aug=True,
            mix=mix,
            sslp=[x for x in (V, T) if x is not None]
            if (getattr(a, 'ssl_vt', 0) or getattr(a, 'fssl_w', 0) > 0)
            else None,
        )
        ema.swap()
        torch.save(model.state_dict(), f'{out}/pre.pt')
        if Hd is not None:
            sh = predict(model, Hd, E, a)
            np.save(f'{out}/hold.npy', sh)
            metrics['hold'] = evaluate(sh, Hd)
            log(f'HOLD {metrics["hold"]:.4f} (лент {Hd.n}, с {a.hold_lo})')
        del P, ema, Hd
        if cuda:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        pre_path = f'{out}/pre.pt'
    state = torch.load(pre_path, map_location=a.dev)
    model.load_state_dict(state)
    s = predict(model, V, E, a)
    np.save(f'{out}/val_zs.npy', s)
    metrics.update(zs_all=evaluate(s, V), zs_late=evaluate(s, V, late), zs_early=evaluate(s, V, ~late))
    log('ZS', json.dumps(metrics))
    if T is not None:
        np.save(f'{out}/test_zs.npy', predict(model, T, E, a))

    if a.stage in ('ft', 'all'):
        if a.ft_drop >= 0:
            for m in model.modules():
                if isinstance(m, nn.Dropout):
                    m.p = a.ft_drop
                if isinstance(m, MHA):
                    m.drop = a.ft_drop
        feeds_all = torch.arange(V.n)
        fl, fe = feeds_all[torch.from_numpy(late)], feeds_all[torch.from_numpy(~late)]
        oof = np.zeros(V.nc, np.float32)
        VT = None
        if a.pl:
            S_ = os.path.expanduser('./cup3/submissions')
            sv = znorm_t(np.load(f'{S_}/{a.pl}_val.npy').astype(np.float64), V.c_off_np, V.c_len_np)
            st_ = znorm_t(np.load(f'{S_}/{a.pl}_test.npy').astype(np.float64), T.c_off_np, T.c_len_np)
            VT = concat_parts(V, T, sv, st_)
            t_feeds = torch.arange(V.n, V.n + T.n)
            log(f'псевдоразметка: учитель {a.pl}, T={a.pl_T}, вес {a.pl_w}, лент test {T.n}')
        for nm, tr, te, msk in (('early->late', fe, fl, late), ('late->early', fl, fe, ~late)):
            model.load_state_dict(state)
            curve = []

            def evalf(step, te=te, msk=msk, curve=curve):
                curve.append((step, round(evaluate(predict(model, V, E, a, te), V, msk), 4)))

            if VT is not None:
                VT.f_true[:] = False
                VT.f_true[tr.to(V.dev)] = True
                trx = torch.cat([tr, te, t_feeds]) if a.pl_val else torch.cat([tr, t_feeds])
                train_loop(
                    model,
                    VT,
                    E,
                    trx,
                    a,
                    a.ft_epochs,
                    a.ft_lr,
                    a.ft_bs,
                    20,
                    lambda *x: None,
                    None,
                    evalf,
                    math.ceil(len(trx) / a.ft_bs),
                    a.seed,
                )
            else:
                steps_ep = math.ceil(len(tr) / a.ft_bs)
                train_loop(
                    model,
                    V,
                    E,
                    tr,
                    a,
                    a.ft_epochs,
                    a.ft_lr,
                    a.ft_bs,
                    20,
                    lambda *x: None,
                    None,
                    evalf,
                    steps_ep,
                    a.seed,
                )
            sc = predict(model, V, E, a, te)
            m = evaluate(sc, V, msk)
            cmask = np.repeat(msk, V.c_len_np)
            oof[cmask] = sc[cmask]
            metrics['ft_' + nm] = m
            log(f'FT {nm}: {m:.4f}  (zs {evaluate(s, V, msk):.4f})  по эпохам {curve}')
        np.save(f'{out}/val_oof.npy', oof)
        metrics['oof_all'] = evaluate(oof, V)
        model.load_state_dict(state)
        if VT is not None:
            VT.f_true[:] = False
            VT.f_true[: V.n] = True
            train_loop(
                model,
                VT,
                E,
                torch.cat([feeds_all, t_feeds]),
                a,
                a.ft_epochs,
                a.ft_lr,
                a.ft_bs,
                20,
                lambda *x: None,
                None,
                None,
                0,
                a.seed,
            )
        else:
            train_loop(
                model, V, E, feeds_all, a, a.ft_epochs, a.ft_lr, a.ft_bs, 20, lambda *x: None, None, None, 0, a.seed
            )
        torch.save(model.state_dict(), f'{out}/final.pt')
        if T is not None:
            np.save(f'{out}/test_ft.npy', predict(model, T, E, a))
    json.dump(metrics, open(f'{out}/metrics.json', 'w'), indent=1)
    log('DONE', json.dumps(metrics), f'{(time.time() - t0) / 60:.1f}m')


if __name__ == '__main__':
    main()
