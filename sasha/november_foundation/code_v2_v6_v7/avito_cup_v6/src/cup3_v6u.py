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
    p.add_argument('--out', default=os.path.expanduser('./cup3/runs'))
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
        '--x2_dir', default=os.environ.get('CUP3_X2', './tmp/v6_x2')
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
    # v6t 24.11: прореживание входа X2 при обучении под плотность test (в test покрытых строк в 0,6–0,8 раза меньше, чем в train при том же
    # времени до конца, в val — в 0,4–0,5; out/p144_x2_density_1124.out). Каждой ленте батча — доля ρ ~ U(lo, hi) сохранённых «чужих» показов.
    p.add_argument('--x2_thin', default='')  #   «lo,hi», напр. 0.45,1.0; пусто — без прореживания
    p.add_argument(
        '--x2_thin_eval', type=float, default=0.0
    )  # ρ для второй оценки отложенных лент (HOLD_THIN) с фиксированным зерном; 0 — нет
    p.add_argument(
        '--eval_hold_only', type=int, default=0
    )  # 1: pre.pt уже в каталоге — только оценки отложенных лент (плотная и прореженная), без обучения
    # v6u 24.11: «уплотнение» входа X2 на выводе — обратное прореживанию: счётчики окон ÷ ρ, разрывы до показов × ρ (покрытие не меняется).
    # Готовая сеть, учившаяся на плотном train, получает на val / test вход, похожий по масштабу на train. ρ — плотность части относительно train.
    p.add_argument('--x2_dense_val', type=float, default=0.0)  #   ρ для val (0 — без уплотнения); p145: val ≈ 0,3
    p.add_argument('--x2_dense_test', type=float, default=0.0)  #   ρ для test; p145: test ≈ 0,55
    p.add_argument(
        '--x2_dense_eval', default=''
    )  #   пары «ρ_прореж:ρ_уплотн» через запятую для оценки отложенных лент в --eval_hold_only (0 — без шага)
    p.add_argument(
        '--infer_only', type=int, default=0
    )  #   1: веса из --ckpt, только val_zs.npy / test_zs.npy, без обучения
    p.add_argument(
        '--dense_list_val', default=''
    )  #   с --infer_only: ещё val_zs_d{ρ}.npy для каждого ρ из списка через запятую
    p.add_argument('--dense_list_test', default='')  #   с --infer_only: ещё test_zs_d{ρ}.npy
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
        s.cf = nn.Sequential(nn.Linear(nf, d), nn.GELU(), nn.Linear(d, d))
        s.in_h, s.in_c = nn.LayerNorm(d), nn.LayerNorm(d)
        if a.arch == 'joint':
            s.typ = nn.Parameter(torch.zeros(3, d))
            s.enc = nn.ModuleList([Block(d, a.heads, a.ff, a.drop, False, True) for _ in range(a.le + a.ld)])
            s.dec = nn.ModuleList()
        else:
            s.enc = nn.ModuleList([Block(d, a.heads, a.ff, a.drop, False, True) for _ in range(a.le)])
            s.dec = nn.ModuleList([Block(d, a.heads, a.ff, a.drop, True, a.arch != 'point') for _ in range(a.ld)])
            s.enc_norm = nn.LayerNorm(d)
            if a.bias:
                K = getattr(a, 'lsim', 0)
                s.bias = nn.ModuleList([nn.Linear(3 + K, a.heads) for _ in range(a.ld)])
                for m in s.bias:
                    nn.init.zeros_(m.weight)
                    nn.init.zeros_(m.bias)
            if getattr(a, 'cbias', 0) and a.arch == 'xdec':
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
            s.x2in = nn.Sequential(nn.Linear(a.x2, d), nn.GELU(), nn.Linear(d, d))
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
            nn.init.zeros_(s.x2in[2].weight)
            nn.init.zeros_(s.x2in[2].bias)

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
        for blk in s.enc:
            mem = blk(mem, am_h)
        mem = s.enc_norm(mem)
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
        if K and (lf in (2, 4) or getattr(a, 'cbias', 0) == 2):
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
        else:
            mem = torch.cat([u[:, None], h], 1)
            mm = torch.cat([um, hm], 1)
            am_h = torch.zeros(B, 1, 1, 1 + H, device=cm.device).masked_fill(~mm[:, None, None, :], float('-inf'))
            for blk in s.enc:
                mem = blk(mem, am_h)
            mem = s.enc_norm(mem)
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
                cf2 = torch.stack(
                    [cn @ cn.transpose(1, 2), (b['ccat'][:, :, None] == b['ccat'][:, None, :]).float()], -1
                )  # B,M,M,2
                if a.cbias == 2 and Scc is not None:
                    cf2 = torch.cat([cf2, Scc.to(cf2.dtype)], -1)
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


def train_x2_tmax(a):
    """наибольшее закодированное «время до конца данных» в train — в единицах хранения файла val / test (int8: ×25)"""
    fa = f'{a.x2_dir}/train_x2_all_i8.npy'
    if os.path.exists(fa):
        return float(np.asarray(np.load(fa, mmap_mode='r')[::9973, 0]).max()), True
    return float(np.asarray(np.load(f'{a.x2_dir}/train_x2_d1113.npy', mmap_mode='r')[::997, 0]).max()), False


X2COLS = [
    'tte_h',
    'b1_lgap',
    'b1_df1',
    'b1_df2',
    'b1_df3',
    'b1_df4',
    'b1_df5',
    'b1_hour',
    'b1_cross_msk',
    'b1_cross_utc',
    'b2_lgap',
    'b2_df5',
    'l1d_df1',
    'l1d_df2',
    'l1d_df3',
    'l1d_df4',
    'l1d_df5',
    'l4d_df1',
    'l4d_df2',
    'l4d_df3',
    'l4d_df4',
    'l4d_df5',
    'n_0_30m',
    'n_30m_6h',
    'n_6h_1d',
    'n_1d_4d',
    'n_past1d',
    'n_fut',
    'prev_df5',
    'prev_lgap',
    'corr',
    'nan_b1_lgap',
    'nan_b2_lgap',
    'nan_l1d_df1',
    'nan_l4d_df1',
    'nan_prev_lgap',
    'covered',
]
XC = {c: i for i, c in enumerate(X2COLS)}
# среднее и sd стандартизации (avito_cup_v6/x2/stats.json, по val): 30 признаков + corr; флаги (31–36) хранятся как 0/1
X2MU = [
    43.430519104003906,
    10.531922340393066,
    0.0038880035281181335,
    0.0026504278648644686,
    0.0028417224530130625,
    0.014838017523288727,
    0.0043555055744946,
    12.265868186950684,
    0.39235982298851013,
    0.4466870129108429,
    11.16470718383789,
    0.0028128745034337044,
    0.0030747069977223873,
    0.004395442549139261,
    0.0031707254238426685,
    0.007973618805408478,
    -0.0008357732440344989,
    0.00759162288159132,
    0.0030117628630250692,
    0.0031383372843265533,
    0.02993021160364151,
    0.011189408600330353,
    0.0049489871598780155,
    0.028884075582027435,
    0.021427594125270844,
    0.040190111845731735,
    0.05760899931192398,
    0.08866439014673233,
    0.0054711285047233105,
    10.229320526123047,
    -0.2979327142238617,
]
X2SD = [
    27.1013240814209,
    1.4042733907699585,
    0.342865526676178,
    0.32114681601524353,
    0.33071377873420715,
    0.027235975489020348,
    0.07914264500141144,
    5.46998929977417,
    0.48827609419822693,
    0.4971495270729065,
    1.1670407056808472,
    0.0769161581993103,
    0.33994460105895996,
    0.324205219745636,
    0.33191487193107605,
    0.013151491992175579,
    0.0710517093539238,
    0.3463848829269409,
    0.3180868327617645,
    0.329427570104599,
    0.04049300774931908,
    0.09093893319368362,
    0.05939596891403198,
    0.14971217513084412,
    0.13215820491313934,
    0.19029845297336578,
    0.21805711090564728,
    0.2786702513694763,
    0.0774196982383728,
    1.6292717456817627,
    0.30313944816589355,
]


@torch.no_grad()
def x2_thin(x, cm, rho, gen=None):
    """v6t: прореживание входа X2 «как при меньшей плотности чужих лент» (приближение к пересчёту признаков по пулу с долей ρ).
    x — (B, L, 37) в единицах сети (z-скоры, флаги 0/1); cm — маска кандидатов; rho — (B, 1) доля сохранённых показов у ленты.
    Счётчики окон — биномиальное прореживание (насыщенные кодировкой ±5 считаются как floor(предел) + 2); covered = n_fut' > 0;
    первый показ ≥ 30 мин: пропал — признаки и флаг «нет»; выпал только он — на его место второй (разрыв и Δf5); второй — «нет», если осталось < 2;
    последний показ в (30 мин; 1 сут] и (1; 4 сут] — «нет», если окно опустело; прошлый показ — «нет», если опустели прошлые сутки
    (если прошлый был раньше суток — сохраняется с вероятностью ρ); corr у строк, потерявших покрытие, — медиана corr непокрытых строк батча."""
    if X2MU and len(X2MU) != 31:
        raise ValueError('X2MU')
    dev = x.device
    mu = torch.tensor(X2MU, device=dev)
    sd = torch.tensor(X2SD, device=dev)
    x = x.float()
    y = x.clone()
    R = lambda: torch.rand(x.shape[:2], device=dev, generator=gen)
    p = rho.to(dev).float().reshape(-1, 1).expand(x.shape[:2])

    def cnt(c):
        i = XC[c]
        z = x[..., i]
        cap = math.floor(math.expm1(5.0 * X2SD[i] + X2MU[i])) + 2
        return torch.where(
            z >= 4.96, torch.full_like(z, float(cap)), torch.round(torch.expm1(z * sd[i] + mu[i]).clamp(min=0))
        )

    def binom(n):
        k = torch.zeros_like(n)
        for j in range(int(n.max().item()) if n.numel() else 0):
            k = k + ((R() < p) & (n > j)).float()
        return k

    def enc(c, v):
        i = XC[c]
        return ((torch.log1p(v) - mu[i]) / sd[i]).clamp(-5.0, 5.0)

    def fl(c):
        return x[..., XC[c]] > 0.5

    def kill(cols, flag, m):
        for c in cols:
            y[..., XC[c]] = torch.where(m, torch.zeros_like(y[..., XC[c]]), y[..., XC[c]])
        y[..., XC[flag]] = torch.where(m, torch.ones_like(y[..., XC[flag]]), y[..., XC[flag]])

    W = ['n_0_30m', 'n_30m_6h', 'n_6h_1d', 'n_1d_4d']
    n = {c: cnt(c) for c in W + ['n_past1d', 'n_fut']}
    k = {c: binom(n[c]) for c in W + ['n_past1d']}
    k['n_fut'] = sum(k[c] for c in W) + binom((n['n_fut'] - sum(n[c] for c in W)).clamp(min=0))
    has_b1 = ~fl('nan_b1_lgap')
    has_b2 = ~fl('nan_b2_lgap')
    a30 = n['n_30m_6h'] + n['n_6h_1d'] + n['n_1d_4d']
    a30k = k['n_30m_6h'] + k['n_6h_1d'] + k['n_1d_4d']
    ex = has_b1 & (a30 < 0.5)
    a30 = a30 + ex.float()
    a30k = a30k + (ex & (R() < p)).float()  # флаг говорит «показ был», счётчики его потеряли кодировкой
    ex2 = has_b2 & (a30 < 1.5)
    a30 = a30 + ex2.float()
    a30k = a30k + (ex2 & (R() < p)).float()
    kf = k['n_fut'] + ((a30k - (k['n_30m_6h'] + k['n_6h_1d'] + k['n_1d_4d'])).clamp(min=0))
    kf = torch.maximum(
        torch.minimum(kf, n['n_fut']), ((a30k + k['n_0_30m']) > 0.5).float()
    )  # прореживание не прибавляет показов; остался хоть один — покрыта
    for c in W + ['n_past1d']:
        y[..., XC[c]] = enc(c, k[c])
    y[..., XC['n_fut']] = enc('n_fut', kf)
    cov0 = fl('covered')
    cov1 = kf > 0.5
    y[..., XC['covered']] = cov1.float()
    # первый показ не раньше 30 мин
    lose1 = has_b1 & (a30k < 0.5)
    pk = (p / (1 - (1 - p) ** a30.clamp(min=1))).clamp(max=1.0)
    sh = has_b1 & ~lose1 & has_b2 & (R() >= pk)  # первый выпал, есть замена — второй
    y[..., XC['b1_lgap']] = torch.where(
        sh,
        ((x[..., XC['b2_lgap']] * sd[XC['b2_lgap']] + mu[XC['b2_lgap']]) - mu[XC['b1_lgap']]) / sd[XC['b1_lgap']],
        y[..., XC['b1_lgap']],
    )
    y[..., XC['b1_df5']] = torch.where(
        sh,
        ((x[..., XC['b2_df5']] * sd[XC['b2_df5']] + mu[XC['b2_df5']]) - mu[XC['b1_df5']]) / sd[XC['b1_df5']],
        y[..., XC['b1_df5']],
    )
    kill(
        ['b1_lgap', 'b1_df1', 'b1_df2', 'b1_df3', 'b1_df4', 'b1_df5', 'b1_hour', 'b1_cross_msk', 'b1_cross_utc'],
        'nan_b1_lgap',
        lose1,
    )
    lose2 = has_b2 & (a30k < 1.5)
    y[..., XC['b2_lgap']] = torch.where(
        sh & ~lose2, y[..., XC['b2_lgap']] + torch.log(1.0 / p) / sd[XC['b2_lgap']], y[..., XC['b2_lgap']]
    )
    kill(['b2_lgap', 'b2_df5'], 'nan_b2_lgap', lose2)
    kill(
        ['l1d_df1', 'l1d_df2', 'l1d_df3', 'l1d_df4', 'l1d_df5'],
        'nan_l1d_df1',
        ~fl('nan_l1d_df1') & ((k['n_30m_6h'] + k['n_6h_1d']) < 0.5) & ((n['n_30m_6h'] + n['n_6h_1d']) > 0.5),
    )
    kill(
        ['l4d_df1', 'l4d_df2', 'l4d_df3', 'l4d_df4', 'l4d_df5'],
        'nan_l4d_df1',
        ~fl('nan_l4d_df1') & (k['n_1d_4d'] < 0.5) & (n['n_1d_4d'] > 0.5),
    )
    hp = ~fl('nan_prev_lgap')
    kill(
        ['prev_df5', 'prev_lgap'], 'nan_prev_lgap', hp & torch.where(n['n_past1d'] > 0.5, k['n_past1d'] < 0.5, R() >= p)
    )
    cu = x[..., XC['corr']][cm & ~cov0]
    if cu.numel():
        y[..., XC['corr']] = torch.where(cov0 & ~cov1, cu.median().expand_as(y[..., XC['corr']]), y[..., XC['corr']])
    return torch.where(cm[..., None], y, x)


@torch.no_grad()
def x2_dense(x, ok, rho):
    """v6u: уплотнение входа X2 на выводе (обратное x2_thin в среднем): счётчики окон, прошлых суток и n_fut ÷ ρ; разрывы до первого, второго
    и прошлого показа × ρ (лог-разрыв + log ρ; первый и второй — не меньше 30 мин); остальное (Δf, час, corr, флаги, покрытие) без изменений.
    ok — маска строк, у которых X2 есть."""
    dev = x.device
    mu = torch.tensor(X2MU, device=dev)
    sd = torch.tensor(X2SD, device=dev)
    x = x.float()
    y = x.clone()
    r = float(rho)
    for c in ['n_0_30m', 'n_30m_6h', 'n_6h_1d', 'n_1d_4d', 'n_past1d', 'n_fut']:
        i = XC[c]
        z = x[..., i]
        cap = math.floor(math.expm1(5.0 * X2SD[i] + X2MU[i])) + 2
        v = torch.where(
            z >= 4.96, torch.full_like(z, float(cap)), torch.round(torch.expm1(z * sd[i] + mu[i]).clamp(min=0))
        )
        y[..., i] = ((torch.log1p(v / r) - mu[i]) / sd[i]).clamp(-5.0, 5.0)
    for c, fl, lo in (
        ('b1_lgap', 'nan_b1_lgap', math.log(1800.0)),
        ('b2_lgap', 'nan_b2_lgap', math.log(1800.0)),
        ('prev_lgap', 'nan_prev_lgap', 0.0),
    ):
        i = XC[c]
        raw = x[..., i] * sd[i] + mu[i]
        nw = torch.clamp(raw + math.log(r), min=lo)
        nw = torch.where(raw < lo, raw, nw)  # уже ниже порога — не трогаем
        y[..., i] = torch.where(x[..., XC[fl]] > 0.5, x[..., i], ((nw - mu[i]) / sd[i]).clamp(-5.0, 5.0))
    return torch.where(ok[..., None], y, x)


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
        if getattr(
            P, 'thin_rho', 0
        ):  # v6t: оценка на прореженном входе (HOLD_THIN), зерно — от номеров лент батча, чтобы прогоны совпадали
            g = torch.Generator(device=P.dev)
            g.manual_seed(int(idx.sum().item()) * 7919 + 17)
            b['x2'] = x2_thin(b['x2'], b['cm'], torch.full((len(idx), 1), float(P.thin_rho)), gen=g)
        if getattr(P, 'dense_rho', 0):  # v6u: уплотнение на выводе
            b['x2'] = x2_dense(b['x2'], b['cm'] & (xo[:, None] >= 0), P.dense_rho)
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
        if aug and getattr(a, 'x2_thin', '') and 'x2' in b:  # v6t: прореживание входа X2 под плотность test, ρ на ленту
            lo, hi = (float(v) for v in a.x2_thin.split(','))
            rho = lo + (hi - lo) * torch.rand(len(idx), 1, device=a.dev)
            x0 = b['x2']
            b['x2'] = x2_thin(x0, b['cm'], rho).to(x0.dtype)
            if i % 2000 == 0:
                cmk = b['cm']
                c0 = float(x0[..., XC['covered']][cmk].float().mean())
                c1 = float(b['x2'][..., XC['covered']][cmk].float().mean())
                log(f'  x2_thin: ρ {lo}…{hi}, покрытых строк батча {c0:.3f} → {c1:.3f}')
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
            l3 = aux_cat_loss(model.aux3_out, b['pos'], b['cm'], b['ccat'], a.aux_ctau)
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
            log(
                f'  step {i + 1}/{total} loss {run / max(nrun, 1):.4f}'
                + (f' aux {arun / max(narun, 1):.4f}' if narun else '')
                + (f' cat {crun / max(ncrun, 1):.4f}' if ncrun else '')
                + (f' ssl {srun / max(nsrun, 1):.4f}' if nsrun else '')
                + (f' fssl {frun / max(nfrun, 1):.4f}' if nfrun else '')
                + f' lr {lr * sched(i):.2e} {el:.0f}s eta {el / (i + 1) * (total - i - 1) / 60:.1f}m'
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
        V.dense_rho = getattr(a, 'x2_dense_val', 0.0)
        if T is not None:
            T.dense_rho = getattr(a, 'x2_dense_test', 0.0)
        log(f'v6u: уплотнение X2 на выводе: val ρ {V.dense_rho}, test ρ {T.dense_rho if T is not None else "-"}')
        log(
            f'X2: столбцов {a.x2}, каталог {a.x2_dir}, полный файл train: {full}, доля лент без X2 при обучении {a.x2_drop}'
        )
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
            else np.load(f'{a.x2_dir}/train_feeds_d1113.npy')
        )
        state = torch.load(a.ckpt, map_location=a.dev)
        mk = model.load_state_dict(state, strict=False)
        log(
            'загружено',
            a.ckpt,
            '| новых параметров:',
            list(mk.missing_keys),
            '| лишних в файле:',
            len(mk.unexpected_keys),
        )
        assert all(k.startswith('x2in.') for k in mk.missing_keys), mk.missing_keys
        s0 = predict(model, V, E, a)
        log(
            f'до доучивания (X2 с нуля, должно совпасть с исходной сетью): zs val all {evaluate(s0, V):.5f} late {evaluate(s0, V, late):.5f}'
        )
        P = Part('train', dd, 0, None, half=cuda, items=False, pop=a.pop)
        attach_x2(P, 'train', a, dd)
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

    if (
        a.stage == 'thinft'
    ):  # v6u 24.11: доучивание готовой плотной сети с прореживанием X2 (--x2_thin) на лентах train до отложенных; оценки до и после
        assert a.ckpt and a.x2 > 0 and a.hold and a.train_feeds and a.train_lo + a.train_feeds <= a.hold_lo, (
            'thinft: нужны --ckpt, --x2, --hold, --train_feeds до --hold_lo'
        )
        mk = model.load_state_dict(torch.load(a.ckpt, map_location=a.dev), strict=False)
        assert not mk.missing_keys and all(k.startswith(('mask_tok', 'ssl_head.')) for k in mk.unexpected_keys), mk
        c_all = load('train')['c_off']
        P = Part('train', dd, a.train_lo, a.train_lo + a.train_feeds, half=cuda, items=False, pop=a.pop)
        attach_x2(P, 'train', a, dd, ca=int(c_all[a.train_lo]))
        Hd = Part('train', dd, a.hold_lo, a.hold_lo + a.hold, half=cuda, items=False, pop=a.pop)
        attach_x2(Hd, 'train', a, dd, ca=int(c_all[a.hold_lo]))

        def hold_all(tag):
            r = {f'{tag}hold': evaluate(predict(model, Hd, E, a), Hd)}
            for rr in (0.55, 0.35):
                Hd.thin_rho = rr
                r[f'{tag}hold_thin_{rr:.2f}'] = evaluate(predict(model, Hd, E, a), Hd)
                Hd.thin_rho = 0
            log(tag, json.dumps(r))
            return r

        metrics.update(hold_all('base_'))
        ema = EMA(model, a.ema)
        log(f'thinft: {a.x2_epochs} эпохи, lr {a.x2_lr}, warm {a.x2_warm}, прореживание «{a.x2_thin}», лент {P.n}')
        train_loop(
            model,
            P,
            E,
            torch.arange(P.n),
            a,
            a.x2_epochs,
            a.x2_lr,
            a.bs,
            a.x2_warm,
            log,
            ema,
            None,
            0,
            a.seed,
            None,
            aug=True,
            sslp=[x for x in (V, T) if x is not None]
            if (getattr(a, 'ssl_vt', 0) or getattr(a, 'fssl_w', 0) > 0)
            else None,
        )
        ema.swap()
        torch.save(model.state_dict(), f'{out}/pre.pt')
        metrics.update(hold_all(''))
        s = predict(model, V, E, a)
        np.save(f'{out}/val_zs.npy', s)
        metrics.update(zs_all=evaluate(s, V), zs_late=evaluate(s, V, late))
        if T is not None:
            np.save(f'{out}/test_zs.npy', predict(model, T, E, a))
        json.dump(metrics, open(f'{out}/metrics.json', 'w'), indent=1)
        log('THINFT_DONE', json.dumps(metrics), f'{(time.time() - t0) / 60:.1f}m')
        return

    if (
        a.stage in ('pre', 'all')
        and not os.path.exists(f'{out}/pre.pt')
        and not getattr(a, 'eval_hold_only', 0)
        and not getattr(a, 'infer_only', 0)
    ):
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
        if a.emb_compact:
            E = compact_emb([V, T, P, Hd], dd)
            log('компактная таблица эмбеддингов', tuple(E.shape))
        log(f'train feeds {P.n} cands {P.nc} hist {P.nh} {time.time() - t0:.0f}s')
        if getattr(a, 'ssl_pre', 0) > 0:
            log(
                f'самообучение до ранжирования: {a.ssl_pre} шагов, батч {a.ssl_bs}, lr {a.ssl_pre_lr}, доля train {a.ssl_pre_tr}'
            )
            ssl_pretrain(model, [x for x in (P, V, T) if x is not None], E, a, log)
            torch.save(model.state_dict(), f'{out}/sslpre.pt')
            if cuda:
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
            ema.swap()
            log(
                f'EVAL step {step} zs val all {evaluate(s, V):.4f} late {evaluate(s, V, late):.4f} early {evaluate(s, V, ~late):.4f} [{(time.time() - t0) / 60:.1f}m]'
                + (f' | hold {evaluate(predict(model, Hd, E, a), Hd):.4f}' if Hd is not None else '')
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
            if (
                a.x2_thin_eval > 0 and a.x2 > 0
            ):  # v6t: те же отложенные ленты при прореженном входе X2 (ρ фиксирована, зерно от лент)
                Hd.thin_rho = a.x2_thin_eval
                st = predict(model, Hd, E, a)
                Hd.thin_rho = 0
                np.save(f'{out}/hold_thin.npy', st)
                metrics['hold_thin'] = evaluate(st, Hd)
                metrics['hold_thin_rho'] = a.x2_thin_eval
                log(f'HOLD_THIN {metrics["hold_thin"]:.4f} (ρ {a.x2_thin_eval})')
        del P, ema, Hd
        if cuda:
            torch.cuda.empty_cache()
        pre_path = f'{out}/pre.pt'
    elif getattr(
        a, 'eval_hold_only', 0
    ):  # v6t: готовая сеть (pre.pt в каталоге) — оценки отложенных лент: плотный вход и прореженный (ρ = --x2_thin_eval)
        mk = model.load_state_dict(torch.load(pre_path, map_location=a.dev), strict=False)
        assert not mk.missing_keys and all(k.startswith(('mask_tok', 'ssl_head.')) for k in mk.unexpected_keys), mk
        c_all = load('train')['c_off']
        Hd = Part('train', dd, a.hold_lo, a.hold_lo + a.hold, half=cuda, items=False, pop=a.pop)
        attach_x2(Hd, 'train', a, dd, ca=int(c_all[a.hold_lo]))
        sh = predict(model, Hd, E, a)
        metrics['hold'] = evaluate(sh, Hd)
        np.save(f'{out}/hold_eval.npy', sh)
        for r in sorted({a.x2_thin_eval or 0.55, 0.35}):
            Hd.thin_rho = r
            st = predict(model, Hd, E, a)
            Hd.thin_rho = 0
            metrics[f'hold_thin_{r:.2f}'] = evaluate(st, Hd)
            np.save(f'{out}/hold_thin_{r:.2f}.npy', st)
        for pr in [q for q in a.x2_dense_eval.split(',') if q]:  # v6u: прореживание ρt, затем уплотнение ρd
            rt, rd = (float(v) for v in pr.split(':'))
            Hd.thin_rho = rt
            Hd.dense_rho = rd
            st = predict(model, Hd, E, a)
            Hd.thin_rho = 0
            Hd.dense_rho = 0
            metrics[f'hold_t{rt:.2f}_d{rd:.2f}'] = evaluate(st, Hd)
            log(f'HOLD thin {rt} dense {rd}: {metrics[f"hold_t{rt:.2f}_d{rd:.2f}"]:.5f}')
        json.dump(metrics, open(f'{out}/metrics_eval.json', 'w'), indent=1)
        log('EVAL_HOLD_DONE', json.dumps(metrics), f'{(time.time() - t0) / 60:.1f}m')
        return
    state = torch.load(pre_path, map_location=a.dev)
    mk = model.load_state_dict(state, strict=False)
    assert not mk.missing_keys and all(k.startswith(('mask_tok', 'ssl_head.')) for k in mk.unexpected_keys), mk
    s = predict(model, V, E, a)
    np.save(f'{out}/val_zs.npy', s)
    metrics.update(zs_all=evaluate(s, V), zs_late=evaluate(s, V, late), zs_early=evaluate(s, V, ~late))
    log('ZS', json.dumps(metrics))
    if T is not None:
        np.save(f'{out}/test_zs.npy', predict(model, T, E, a))
    if getattr(a, 'infer_only', 0):
        for r in [float(q) for q in a.dense_list_val.split(',') if q]:
            V.dense_rho = r
            sv = predict(model, V, E, a)
            np.save(f'{out}/val_zs_d{r:.2f}.npy', sv)
            metrics[f'zs_all_d{r:.2f}'] = evaluate(sv, V)
            metrics[f'zs_late_d{r:.2f}'] = evaluate(sv, V, late)
        V.dense_rho = getattr(a, 'x2_dense_val', 0.0)
        for r in [float(q) for q in a.dense_list_test.split(',') if q] if T is not None else []:
            T.dense_rho = r
            np.save(f'{out}/test_zs_d{r:.2f}.npy', predict(model, T, E, a))
        json.dump(metrics, open(f'{out}/metrics.json', 'w'), indent=1)
        log('INFER_DONE', json.dumps(metrics), f'{(time.time() - t0) / 60:.1f}m')
        return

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
