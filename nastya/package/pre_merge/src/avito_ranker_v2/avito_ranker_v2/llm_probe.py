from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from . import blend
from . import common as C
from .infer import frame
from .llm import AVIBE, AVIBE_REV, LLMRanker, load_ranker, local_path, lora_modules
from .llm_train import pick, precision, store_for


NEEDS = {
    'новорождённый': [
        'Коляска Cybex Priam 2 в 1',
        'Автолюлька Maxi-Cosi Pebble',
        'Кроватка с маятником и матрасом',
        'Радионяня Philips Avent',
        'Пеленальный комод',
        'Молокоотсос Medela электрический',
    ],
    'ремонт квартиры': [
        'Перфоратор Bosch GBH 2-26',
        'Ламинат 33 класс, остатки 20 м²',
        'Шпаклёвка Knauf Ротбанд 30 кг',
        'Плиточный клей Ceresit CM 11',
        'Лазерный уровень ADA',
        'Грунтовка глубокого проникновения 10 л',
    ],
    'дача': [
        'Мотоблок Нева МБ-2',
        'Теплица из поликарбоната 3×6',
        'Бензокоса Stihl FS 55',
        'Саженцы колоновидной яблони',
        'Бочка пластиковая 200 л',
        'Газонокосилка аккумуляторная Makita',
    ],
    'рыбалка': [
        'Спиннинг Shimano 2,4 м',
        'Эхолот Deeper Pro',
        'Лодка ПВХ Фрегат 330',
        'Зимняя палатка-куб',
        'Катушка Daiwa Ninja',
        'Ледобур Тонар 130 мм',
    ],
    'игровой компьютер': [
        'Видеокарта RTX 3070',
        'Процессор Ryzen 7 5800X',
        'Монитор 27 дюймов 165 Гц',
        'Механическая клавиатура Keychron',
        'Блок питания 750 Вт Gold',
        'Кресло DXRacer',
    ],
    'собака': [
        'Щенки лабрадора, документы РКФ',
        'Вольер металлический 2×2 м',
        'Сухой корм Royal Canin 15 кг',
        'Шлейка и рулетка',
        'Лежанка для крупной породы',
        'Услуги кинолога, дрессировка',
    ],
    'кошка': [
        'Котёнок британский, приучен к лотку',
        'Когтеточка-домик',
        'Наполнитель древесный 30 л',
        'Переноска для животных',
        'Корм Purina Pro Plan',
        'Автопоилка-фонтан',
    ],
    'свадьба': [
        'Свадебное платье, размер 44',
        'Фотограф на торжество',
        'Аренда лимузина',
        'Ведущий и диджей на банкет',
        'Обручальные кольца, золото 585',
        'Арка из живых цветов',
    ],
    'переезд в съёмную квартиру': [
        'Сдаю 1-комн. квартиру у метро',
        'Грузоперевозки, газель с грузчиками',
        'Картонные коробки, 20 шт.',
        'Холодильник Атлант б/у',
        'Стиральная машина LG 6 кг',
        'Диван-кровать раскладной',
    ],
    'уход за машиной': [
        'Зимние шины Nokian R16',
        'Аккумулятор Varta 60 Ач',
        'Видеорегистратор с радар-детектором',
        'Моторное масло Mobil 5W-30, 4 л',
        'Чехлы на сиденья, экокожа',
        'Пусковое устройство бустер',
    ],
    'старые жигули': [
        'ВАЗ 2114, 2010 г., на ходу',
        'Стартер на ВАЗ-2110',
        'Генератор Лада Приора',
        'Тюнинг-фары на 2114',
        'Глушитель 2109',
        'Подшипник ступицы, классика',
    ],
    'школьник': [
        'Школьная форма для мальчика, рост 134',
        'Ранец ортопедический',
        'Учебники 5 класс, комплект',
        'Парта растущая',
        'Кеды для физкультуры, 35 р.',
        'Репетитор по математике',
    ],
    'фитнес дома': [
        'Гантели разборные 2×20 кг',
        'Беговая дорожка Torneo',
        'Коврик для йоги',
        'Скакалка скоростная',
        'Протеин сывороточный 2 кг',
        'Фитнес-браслет Xiaomi Mi Band',
    ],
    'велосипед': [
        'Горный велосипед Stels 27,5',
        'Шлем Giro',
        'Велокомпьютер беспроводной',
        'Насос с манометром',
        'Замок-трос с кодом',
        'Покрышки Schwalbe 29',
    ],
    'горные лыжи': [
        'Лыжи Atomic с креплениями',
        'Ботинки горнолыжные 26,5',
        'Маска Oakley',
        'Сноуборд Burton 156',
        'Термобельё мужское',
        'Шлем для сноуборда',
    ],
    'новая кухня': [
        'Кухонный гарнитур 2,4 м',
        'Варочная панель индукционная',
        'Духовой шкаф Bosch',
        'Вытяжка наклонная 60 см',
        'Мойка из нержавейки',
        'Посудомоечная машина узкая 45 см',
    ],
    'фотограф': [
        'Фотоаппарат Canon EOS 6D',
        'Объектив 50 мм f/1.8',
        'Штатив Manfrotto',
        'Вспышка Godox',
        'Карта памяти SD 128 ГБ',
        'Фотофон и стойка',
    ],
    'гитарист': [
        'Электрогитара Fender Stratocaster',
        'Комбоусилитель Marshall',
        'Педаль эффектов Boss DS-1',
        'Струны Ernie Ball 10-46',
        'Кейс жёсткий',
        'Уроки игры, первое занятие бесплатно',
    ],
    'аквариум': [
        'Аквариум 100 л с тумбой',
        'Внешний фильтр Eheim',
        'Терморегулятор 100 Вт',
        'Живые растения, анубиас',
        'Рыбки гуппи',
        'Грунт кварцевый 10 кг',
    ],
    'стройка дома': [
        'Газобетонные блоки D500',
        'Металлочерепица, остатки',
        'Арматура 12 мм',
        'Бетономешалка 160 л',
        'Утеплитель Rockwool',
        'Брус 150×150, 6 м',
    ],
    'ванная комната': [
        'Ванна акриловая 170 см',
        'Унитаз-компакт Cersanit',
        'Смеситель Grohe',
        'Полотенцесушитель электрический',
        'Душевая кабина',
        'Водонагреватель Ariston 80 л',
    ],
    'новый смартфон': [
        'iPhone 13 128 ГБ',
        'Чехол для iPhone 13',
        'Защитное стекло',
        'Наушники AirPods Pro',
        'Зарядка 20 Вт',
        'Замена экрана, ремонт телефонов',
    ],
    'работа на ноутбуке': [
        'Ноутбук Lenovo ThinkPad',
        'Мышь Logitech беспроводная',
        'Сумка 15,6 дюйма',
        'Подставка с охлаждением',
        'МФУ лазерное HP',
        'Офисное кресло',
    ],
    'поход': [
        'Палатка трёхместная',
        'Спальник до −10',
        'Рюкзак 70 л',
        'Горелка газовая',
        'Треккинговые палки',
        'Котелок туристический',
    ],
    'мотоцикл': [
        'Honda CB400, 2005 г.',
        'Шлем-интеграл',
        'Кожаная куртка с защитой',
        'Перчатки кожаные с косточками',
        'Цепь и звёзды',
        'Мотоботы',
    ],
    'куры': [
        'Куры-несушки, молодки',
        'Инкубатор на 63 яйца',
        'Комбикорм ПК-1, 40 кг',
        'Курятник утеплённый',
        'Поилка ниппельная',
        'Цыплята бройлеры',
    ],
    'мастер маникюра': [
        'Лампа UV/LED 48 Вт',
        'Набор гель-лаков',
        'Аппарат для аппаратного педикюра',
        'Маникюрный стол',
        'Вытяжка настольная',
        'Курсы ногтевого сервиса',
    ],
    'игровая приставка': [
        'PlayStation 5',
        'Геймпад DualSense',
        'Диск Spider-Man 2',
        'Зарядная станция для геймпадов',
        'Телевизор 4K 55 дюймов',
        'Подписка PS Plus',
    ],
    'пчеловодство': [
        'Ульи с пчелосемьями',
        'Медогонка 4-рамочная',
        'Дымарь',
        'Рамки Дадан',
        'Костюм с лицевой сеткой',
        'Вощина',
    ],
    'отопление дома': [
        'Газовый котёл Baxi',
        'Радиаторы биметалл',
        'Дымоход сэндвич',
        'Циркуляционный насос Grundfos',
        'Расширительный бак 24 л',
        'Монтаж отопления под ключ',
    ],
}
T1_CTX = (
    '<|im_start|>user\nПользователь Авито недавно смотрел объявления:\n{hist}\nКакое объявление он откроет следующим?<|im_end|>\n'
    '<|im_start|>assistant\n'
)
T1_NEUTRAL = '<|im_start|>user\nНазови какое-нибудь объявление с Авито.<|im_end|>\n<|im_start|>assistant\n'
STOP = {'для', 'под', 'без', 'или', 'это', 'шт', 'кг', 'мм', 'см'}


def stems(t: str) -> set:
    return {w[:5] for w in re.findall(r'[a-zа-я0-9]+', t.lower().replace('ё', 'е')) if len(w) >= 3 and w not in STOP}


def t1_questions(seed: int = 0, per_need: int = 6, n_hist: int = 4, n_neg: int = 4) -> list[dict]:
    rng = np.random.default_rng(seed)
    names = list(NEEDS)
    qs = []
    for name in names:
        titles = NEEDS[name]
        for _ in range(per_need):
            p = rng.permutation(len(titles))
            others = rng.choice([n for n in names if n != name], n_neg, replace=False)
            cands = [titles[p[n_hist]]] + [NEEDS[o][int(rng.integers(len(NEEDS[o])))] for o in others]
            order = rng.permutation(len(cands))
            qs.append(
                dict(
                    need=name,
                    history=[titles[i] for i in p[:n_hist]],
                    cands=[cands[i] for i in order],
                    answer=int(np.nonzero(order == 0)[0][0]),
                )
            )
    return qs


def lexical_expected(q: dict) -> float:
    """accuracy of «most shared word stems with the history», exact expectation over ties"""
    hs = set().union(*(stems(h) for h in q['history']))
    sc = [len(stems(c) & hs) for c in q['cands']]
    win = [i for i, s in enumerate(sc) if s == max(sc)]
    return float(q['answer'] in win) / len(win)


@torch.no_grad()
def continuation_logprob(lm, encode, contexts: list[str], conts: list[str], device, batch: int = 16) -> np.ndarray:
    """sum of log p(continuation tokens | context) per pair (right padding + attention mask)"""
    seqs, spans = [], []
    for c, x in zip(contexts, conts):
        ci, xi = list(encode(c)), list(encode(x))
        assert ci and xi
        seqs.append(ci + xi)
        spans.append((len(ci), len(ci) + len(xi)))
    out = np.zeros(len(seqs))
    order = np.argsort([len(s) for s in seqs], kind='stable')
    for k in range(0, len(seqs), batch):
        idx = order[k : k + batch]
        L = max(len(seqs[i]) for i in idx)
        ids = torch.zeros(len(idx), L, dtype=torch.long)
        att = torch.zeros(len(idx), L, dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, : len(seqs[i])] = torch.tensor(seqs[i])
            att[r, : len(seqs[i])] = 1
        ids, att = ids.to(device), att.to(device)
        logits = lm(input_ids=ids, attention_mask=att).logits
        lp = torch.log_softmax(logits[:, :-1].float(), -1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        for r, i in enumerate(idx):
            a, b = spans[i]
            out[i] = float(lp[r, a - 1 : b - 1].sum())
    return out


def t1_run(lm, encode, qs: list[dict], device, batch: int = 16, log=print) -> dict:
    titles = sorted({c for q in qs for c in q['cands']})
    neutral = dict(zip(titles, continuation_logprob(lm, encode, [T1_NEUTRAL] * len(titles), titles, device, batch)))
    ctx = [T1_CTX.format(hist='\n'.join(f'- {h}' for h in q['history'])) for q in qs]
    pairs = [(i, c) for i, q in enumerate(qs) for c in q['cands']]
    cond = continuation_logprob(lm, encode, [ctx[i] for i, _ in pairs], [c for _, c in pairs], device, batch)
    hit_pmi, hit_cond, k = [], [], 0
    for q in qs:
        n = len(q['cands'])
        lc = cond[k : k + n]
        k += n
        pmi = lc - np.array([neutral[c] for c in q['cands']])
        hit_pmi.append(int(np.argmax(pmi)) == q['answer'])
        hit_cond.append(int(np.argmax(lc)) == q['answer'])
    lex = [lexical_expected(q) for q in qs]
    n = len(qs)
    acc = lambda h: float(np.mean(h))
    se = lambda p: float(np.sqrt(max(p * (1 - p), 1e-12) / n))
    res = {
        'questions': n,
        'chance': 1 / len(qs[0]['cands']),
        'acc_pmi': round(acc(hit_pmi), 4),
        'se_pmi': round(se(acc(hit_pmi)), 4),
        'acc_cond': round(acc(hit_cond), 4),
        'acc_lexical': round(acc(lex), 4),
    }
    per = {}
    for q, h in zip(qs, hit_pmi):
        per.setdefault(q['need'], []).append(h)
    res['per_need_pmi'] = {k: round(float(np.mean(v)), 2) for k, v in per.items()}

    res['aptitude'] = bool(res['acc_pmi'] >= 0.5 and res['acc_pmi'] >= res['acc_lexical'] + 0.10)
    log(
        f'T1: {n} questions, accuracy@1 PMI {res["acc_pmi"]:.3f} ± {res["se_pmi"]:.3f}, conditional only {res["acc_cond"]:.3f}, '
        f'word overlap {res["acc_lexical"]:.3f}, chance {res["chance"]:.2f} -> aptitude {"YES" if res["aptitude"] else "NO"}'
    )
    worst = sorted(res['per_need_pmi'].items(), key=lambda x: x[1])[:5]
    log(f'T1: weakest needs {worst}')
    return res


def t1_main(argv) -> dict:
    ap = argparse.ArgumentParser(prog='avito-ranker-v2 llm-probe t1')
    ap.add_argument('--per_need', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--base', default=AVIBE)
    ap.add_argument('--revision', default=AVIBE_REV)
    a = ap.parse_args(argv)
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f}s] {m}', flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = pick(a.device)
    path = local_path(a.base, a.revision)
    tok = AutoTokenizer.from_pretrained(path)
    lm = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation='sdpa').to(dev).eval()
    log(f'{a.base}@{a.revision[:10]} with its LM head on {dev}')
    qs = t1_questions(a.seed, a.per_need)
    res = t1_run(lm, lambda t: tok(t, add_special_tokens=False)['input_ids'], qs, dev, a.batch, log)
    C.art('result_llm_t1.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def lm_head_weight(src: str = AVIBE, revision: str = AVIBE_REV) -> torch.Tensor:
    from safetensors import safe_open

    path = Path(local_path(src, revision))
    cfg = json.loads((path / 'config.json').read_text())
    key = 'model.embed_tokens.weight' if cfg.get('tie_word_embeddings') else 'lm_head.weight'
    idx = path / 'model.safetensors.index.json'
    fn = json.loads(idx.read_text())['weight_map'][key] if idx.exists() else 'model.safetensors'
    with safe_open(str(path / fn), framework='pt') as f:
        return f.get_tensor(key)


def nmi(a: np.ndarray, b: np.ndarray) -> float:
    """normalised mutual information 2 I(a; b) / (H(a) + H(b))"""
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    joint = np.bincount(ai * (bi.max() + 1) + bi).astype(np.float64)
    joint = joint[joint > 0] / len(a)
    pa = np.bincount(ai) / len(a)
    pb = np.bincount(bi) / len(b)
    H = lambda p: float(-(p[p > 0] * np.log(p[p > 0])).sum())
    mi = H(pa) + H(pb) - float(-(joint * np.log(joint)).sum())
    return 2 * mi / (H(pa) + H(pb)) if H(pa) + H(pb) > 0 else 0.0


WORD = re.compile(r'[A-Za-zА-Яа-яЁё]{3,}')


@torch.no_grad()
def lens_tokens(model: LLMRanker, b: dict, W: torch.Tensor, layers: list[int], top: int = 5, rows: int = 512) -> dict:
    n_layers = len(model.backbone.layers)
    E, allow, pos_ids, bc, jc, cpos, _ = model.assemble(b)
    cap = {}
    hooks = [
        model.backbone.layers[d - 1].register_forward_hook(
            lambda m, a, o, d=d: cap.__setitem__(d, (o[0] if isinstance(o, tuple) else o)[bc, cpos])
        )
        for d in layers
        if d < n_layers
    ]
    try:
        hs = model.hidden(E, allow, pos_ids)
    finally:
        for h in hooks:
            h.remove()
    out = {}
    for d in layers:
        x = hs[bc, cpos] if d >= n_layers else model.backbone.norm(cap[d])
        ids = []
        for k in range(0, len(x), rows):
            logits = x[k : k + rows].to(W.dtype) @ W.T
            ids.append(logits.float().topk(top, -1).indices.cpu())
        out[d] = torch.cat(ids).numpy()
    return out


def t2_run(
    model: LLMRanker,
    va,
    W: torch.Tensor,
    decode,
    layers: list[int],
    feeds: np.ndarray,
    budget: int,
    dev,
    log=print,
    perms: int = 100,
) -> dict:
    from .infer import ordered_map
    from .llm_train import feed_tokens, token_batches
    from .model import to_device

    model.eval()
    tok = feed_tokens(model, va)
    feeds = feeds[np.argsort(tok[feeds], kind='stable')]
    bl = token_batches(tok, feeds, budget, max_batch=256)
    res = {}
    for variant in ('lora', 'base'):
        saved = {}
        if variant == 'base':
            for n, m in lora_modules(model).items():
                saved[n] = m.rank
                m.rank = 0
        tops, cats = {d: [] for d in layers}, []
        for bi, nb in zip(bl, ordered_map(va.batch_np, bl, 2)):
            got = lens_tokens(model, to_device(nb, dev), W, layers)
            for d in layers:
                tops[d].append(got[d])
            cats.append(nb['c_cat'][nb['c_valid']])
        for n, m in lora_modules(model).items():
            if n in saved:
                m.rank = saved[n]
        cat = np.concatenate(cats)
        rng = np.random.default_rng(0)
        for d in layers:
            t = np.concatenate(tops[d])
            t1 = t[:, 0]
            words = {i: decode(int(i)) for i in np.unique(t1)}
            wordlike = float(np.mean([bool(WORD.search(words[i])) for i in t1]))
            v = nmi(t1, cat)
            null = [nmi(t1, rng.permutation(cat)) for _ in range(perms)]
            p99 = float(np.quantile(null, 0.99))
            top_cats = pl.DataFrame({'c': cat}).group_by('c').len().sort('len', descending=True)['c'].to_list()[:12]
            per_cat = {}
            for c in top_cats:
                ids, cnt = np.unique(t1[cat == c], return_counts=True)
                o = np.argsort(-cnt)[:8]
                per_cat[int(c)] = [(words[int(ids[i])], round(float(cnt[i]) / int((cat == c).sum()), 3)) for i in o]
            key = f'{variant}_L{d}'
            res[key] = {
                'rows': int(len(t1)),
                'wordlike_top1': round(wordlike, 3),
                'distinct_top1': int(len(words)),
                'nmi_category': round(v, 4),
                'nmi_null_p99': round(p99, 4),
                'top_words_by_category': per_cat,
            }

            res[key]['quantitative_bridge'] = bool(wordlike >= 0.5 and v >= 0.2 and v > p99)
            log(
                f'T2 {key}: rows {len(t1)}, word-like top-1 {wordlike:.3f}, distinct {len(words)}, NMI(top-1, category) {v:.4f} '
                f'(null p99 {p99:.4f}) -> {"bridge?" if res[key]["quantitative_bridge"] else "no bridge"}'
            )
            for c in top_cats[:6]:
                log(f'      category {c}: {per_cat[int(c)]}')
    return res


def t2_main(argv) -> dict:
    ap = argparse.ArgumentParser(prog='avito-ranker-v2 llm-probe t2')
    ap.add_argument('tag')
    ap.add_argument('--feeds', type=int, default=400)
    ap.add_argument('--layers', default='9,18,27,36')
    ap.add_argument('--budget', type=int, default=4096)
    ap.add_argument('--device', default='auto')
    a = ap.parse_args(argv)
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f}s] {m}', flush=True)
    dev = pick(a.device)
    model, cfg = load_ranker(C.ART / f'llm_{a.tag}.pt', dev)
    va = store_for('val', cfg)
    if cfg['tiny']:
        g = torch.Generator().manual_seed(0)
        W = torch.randn(96, model.D, generator=g).to(dev)
        decode = lambda i: f'tok{i}'
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(local_path(cfg['base'], cfg['revision']))
        W = lm_head_weight(cfg['base'], cfg['revision']).to(dev, model.bb_dtype)
        decode = lambda i: tok.decode([i]).strip()
    layers = [min(int(x), len(model.backbone.layers)) for x in a.layers.split(',')]
    feeds = np.sort(np.random.default_rng(1).choice(va.n, min(a.feeds, va.n), replace=False))
    log(f'llm_{a.tag}.pt: {len(feeds)} val feeds, layers {layers}, LM head {tuple(W.shape)}, {precision(model)}')
    res = t2_run(model, va, W, decode, layers, feeds, a.budget, dev, log)
    C.art(f'result_llm_{a.tag}_t2.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def _hist_rows(va) -> np.ndarray:
    """store rows of the history events each feed uses (newest first, at most lmax)"""
    return (
        np.concatenate([np.arange(va.h_off[f], va.h_off[f] + va.L[f]) for f in range(va.n)])
        if va.n
        else np.zeros(0, np.int64)
    )


def item_table(va) -> tuple:
    hr = _hist_rows(va)
    ce, cc = va.c_eidx.astype(np.int64), va.c_cat.astype(np.int64)
    he, hc = va.h_eidx[hr].astype(np.int64), va.h_cat[hr].astype(np.int64)
    code = lambda e, c: np.where(e >= 0, e * 64 + c, -1)
    allc = np.concatenate([code(ce, cc), code(he, hc)])
    uniq = np.unique(allc[allc >= 0])
    look = lambda x: np.where(x >= 0, np.searchsorted(uniq, np.maximum(x, 0)), -1)
    return uniq // 64, uniq % 64, look(code(ce, cc)), look(code(he, hc)), hr


@torch.no_grad()
def pca_space(
    model: LLMRanker,
    emb: np.ndarray,
    cat: np.ndarray,
    typ: int,
    src: int,
    dim: int,
    sample: int,
    chunk: int,
    proj_only: bool,
    log,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    dev = model.head.weight.device
    N = len(emb)
    has = np.ones(N, bool)
    si = np.sort(np.random.default_rng(seed).choice(N, min(sample, N), replace=False))
    X = model.item_states(emb[si], has[si], cat[si], typ, src, chunk, proj_only)
    mu = X.mean(0, keepdim=True)
    q = min(dim, X.shape[0] - 1, X.shape[1])
    _, S, V = torch.pca_lowrank(X - mu, q=q, center=False, niter=4)
    kept = float((S**2).sum() / ((X - mu) ** 2).sum())
    V = V[:, :q]
    out = np.zeros((N, q), np.float32)
    step = chunk * 16
    for k in range(0, N, step):
        Y = (
            model.item_states(emb[k : k + step], has[k : k + step], cat[k : k + step], typ, src, chunk, proj_only) - mu
        ) @ V
        out[k : k + step] = (Y / Y.norm(dim=-1, keepdim=True).clamp_min(1e-6)).cpu().numpy()
        if k == 0 or (k // step) % 20 == 0:
            log(f'   {"proj" if proj_only else "llm"} space: {min(k + step, N)}/{N} items')
    return out, kept


def hist_max_sim(va, V: np.ndarray, ck: np.ndarray, hk: np.ndarray) -> np.ndarray:
    S = np.full(len(ck), -2.0, np.float32)
    hstart = np.concatenate([[0], np.cumsum(va.L)])
    for f in range(va.n):
        c0, c1 = va.c_off[f], va.c_off[f + 1]
        h = hk[hstart[f] : hstart[f + 1]]
        h = h[h >= 0]
        c = ck[c0:c1]
        ok = c >= 0
        if not len(h) or not ok.any():
            continue
        S[c0:c1][ok] = (V[c[ok]] @ V[h].T).max(1)
    return S


def within_auc(va, s: np.ndarray) -> float:
    """mean over feeds with clicks and non-clicks of the within-feed AUC (ties = 1/2)"""
    out = []
    for f in range(va.n):
        c0, c1 = va.c_off[f], va.c_off[f + 1]
        t, x = va.tgt[c0:c1] > 0, s[c0:c1]
        if t.any() and (~t).any():
            r = pl.Series(x).rank('average').to_numpy()
            n1 = int(t.sum())
            n0 = len(t) - n1
            out.append((r[t].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return float(np.mean(out))


def t3_run(model: LLMRanker, va, tag: str, dim: int, sample: int, chunk: int, log=print) -> dict:
    eidx, icat, ck, hk, hr = item_table(va)
    typ = int(np.bincount(va.h_typ[hr]).argmax()) if len(hr) else 0
    src = int(np.bincount(va.h_src[hr]).argmax()) if len(hr) else 0
    emb = np.asarray(va.emb[eidx], np.float32)
    log(
        f'T3: {len(eidx)} unique items (embedding x category) in val candidates and histories; item token = history event type {typ}, '
        f'source {src}, newest bucket, empty profile; {precision(model)}'
    )
    spaces = {'raw': emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-6)}
    kept = {}
    for name, proj_only in (('proj', True), ('llm', False)):
        spaces[name], kept[name] = pca_space(model, emb, icat, typ, src, dim, sample, chunk, proj_only, log)
        log(f'T3 {name}: PCA {spaces[name].shape[1]} components keep {kept[name]:.3f} of the variance (sample)')
    feats = {k: hist_max_sim(va, V, ck, hk) for k, V in spaces.items()}
    res = {'items': int(len(eidx)), 'pca_kept': kept}
    fe = np.repeat(va.feed_id, va.M).astype(np.int64)
    rk = {
        k: pl.DataFrame({'f': fe, 's': v}).select(pl.col('s').rank().over('f'))['s'].to_numpy()
        for k, v in feats.items()
    }
    for k in ('proj', 'llm'):
        res[f'rank_corr_raw_{k}'] = round(float(np.corrcoef(rk['raw'], rk[k])[0, 1]), 4)
    for k, v in feats.items():
        name = f't3{k}_{tag}'
        frame(va, v).write_parquet(C.art(f'v2_{name}_val.parquet'))
        auc = within_auc(va, v)
        log(f'T3 {k}: within-feed AUC of «max cosine to the history» {auc:.4f}; A17 against the key:')
        out = blend.main([name])
        res[k] = {'auc': round(auc, 4), 'A->B': out['A->B'], 'B->A': out['B->A'], 'frontier': out['frontier']}
    g = lambda k, d: res[k][d][1]
    dirs = ('A->B', 'B->A')
    res['channel_A_alive'] = bool(all(g('llm', d) >= 0.0003 and g('llm', d) >= g('raw', d) + 0.0002 for d in dirs))
    res['llm_layers_add'] = bool(res['channel_A_alive'] and all(g('llm', d) >= g('proj', d) + 0.0002 for d in dirs))
    log(
        f'T3: rank correlation raw~proj {res["rank_corr_raw_proj"]}, raw~llm {res["rank_corr_raw_llm"]}; '
        + '; '.join(f'{k} A->B {g(k, "A->B"):+.5f} B->A {g(k, "B->A"):+.5f}' for k in ('raw', 'proj', 'llm'))
        + f' -> channel A (LLM item vectors as a student input) {"ALIVE" if res["channel_A_alive"] else "closed"}, '
        f'knowledge of the LLM layers beyond the projector {"YES" if res["llm_layers_add"] else "no"}'
    )
    return res


def t3_main(argv) -> dict:
    ap = argparse.ArgumentParser(prog='avito-ranker-v2 llm-probe t3')
    ap.add_argument('tag')
    ap.add_argument('--dim', type=int, default=256)
    ap.add_argument('--sample', type=int, default=50000, help='items of the PCA fit')
    ap.add_argument('--chunk', type=int, default=2048, help='items per packed sequence')
    ap.add_argument('--bf16', action='store_true', help='bf16 inference instead of float32 (upcast on a small GPU)')
    ap.add_argument('--device', default='auto')
    a = ap.parse_args(argv)
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f}s] {m}', flush=True)
    dev = pick(a.device)
    model, cfg = load_ranker(C.ART / f'llm_{a.tag}.pt', dev)
    model.eval()
    if not a.bf16:
        model.set_fp32(True)
    va = store_for('val', cfg)
    res = t3_run(model, va, a.tag, a.dim, a.sample, a.chunk, log)
    C.art(f'result_llm_{a.tag}_t3.json').write_text(json.dumps(res, indent=1))
    return res


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    fns = {'t1': t1_main, 't2': t2_main, 't3': t3_main}
    if not argv or argv[0] not in fns:
        print(__doc__)
        raise SystemExit(f'usage: avito-ranker-v2 llm-probe {{{",".join(fns)}}} ...')
    return fns[argv[0]](argv[1:])


if __name__ == '__main__':
    main()
