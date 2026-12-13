"""settf_h19 (06.11 ночь) = settf_h18 + TabM v2 и сеть «только эмбеддинги»:
  fit --no-attn --tabm K --hist --hist-parts sims,rec,num16   TabM с явными сходствами кандидата с историей/пользователем (sims, rec — как
        в трансформере, но без токенов, DIN и внимания) и PLE числовых столбцов (num16: кусочно-линейные эмбеддинги, 16 бинов × 4) на входе;
        z = [X, sims, PLE, cat16] → K адаптеров ±1 → MLP `layers` × d (первый слой — einsum по головам без тензора [B,W,K,F]) → K голов.
        Лосс — mix по каждой голове, среднее; предсказание — среднее голов. С --hist в бюджет батча токены истории не идут (их нет).
  fit --no-x              ноль инженерных столбцов X (сеть «только эмбеддинги»: кандидат, пользователь, история токенами + DIN + sims,
        категория, типы/источники событий); finetune/tw берут no_x из args.json.

settf_h18 (05.11 ночь) = settf_h16 + fit --tabm K (с --no-attn, без истории): TabM-mini (Gorishniy et al. 2024).
Вход z = [X (+маски), эмбеддинг категории 16] → K копий z ⊙ r_k (адаптеры r_k ∈ R^F, старт случайные ±1) → общий MLP 2 × d (GELU, dropout)
→ K отдельных голов. Обучение (fit и ft): лосс mix по ленте для каждой головы, среднее по K (головы — как K «копий» ленты);
предсказание и OOF/тест — среднее логитов голов. finetune / tw_ft18.py берут tabm из args.json.
LambdaRank по K копиям ленты считается кусками (по 1/K строк) с checkpoint — память пар W×W как у одной головы.

settf_h16 (05.11 вечер) = settf_h15 + семейство «поточечный listwise MLP» (как LightGBM, но сеть): fit --no-attn — без self-attention
по ленте и без истории (запуск без --hist): h = inp(x) + cat(c) → `layers` поточечных residual FFN-блоков (слой трансформера без внимания:
LN → Linear(d, 2d) → GELU → Dropout → Linear(2d, d)) → out(h) + skip(x); лосс — тот же mix по ленте (softmax + LambdaRank).
--d по умолчанию 256 при --no-attn (иначе 128). finetune / predict / tw_ft16.py берут no_attn из args.json. settf_h15.py не трогается.

settf_h15 (05.11, ночь H100) = r3_settf_h12 + флаги плана report/PLAN_1105_next.md §3.2 (по умолчанию выключены — старые прогоны воспроизводятся):
  fit --x2-dir DIR        Н1: дописать к признакам кандидата DIR/{split}_X2.npy (cup/make_x2s.py; int8 делится на 32, float16 — как есть)
  fit --hist-drop p       Н2: в обучении на train для доли p лент выключить путь истории (маска токенов истории = False, выход DIN = 0;
                          явные сходства sims/rec не трогаются — ровно режим nohist); отдельный numpy-rng, потоки батчей/dropout не меняются
  fit/finetune --nohist-infer   режим без истории для всех лент (finetune: и дообучение, и предсказание) — второй член из той же сети
  fit --save-epochs 4,5,6 Н5: EMA-веса после эпох → model_e<k>.pt (finetune --ckpt model_e4.pt)
  fit --fw-path P         Н3: веса лент train из P (npy, длина = train_feed) — входят в ОБА слагаемых mix (softmax и LambdaRank);
                          старый --feed-weights (SETTF_DIR/train_fw.npy) теперь тоже взвешивает обе части
  fit --init-from RUN     тёплый старт (было); для Н3 — 1 эпоха продолжения с весами W / U / S
  --drop-prefix / --keep-cols / --hist-parts — ракурсы Н4 (было)
При --hist-drop > 0 fit печатает NDCG val и в режиме без истории, а после обучения пишет score_test.npy и score_test_nohist.npy.
  fit --group-drop hist:0.25,itstat:0.1,iagg:0.1,f123:0.05   Р1 «одна сеть — много ракурсов»: у ленты в обучении (fit и finetune) с этими
                          вероятностями выключается ровно одна группа (остаток — ничего): hist — токены истории + DIN (как --hist-drop, sims целы);
                          itstat / iagg / f123 — столбцы X группы (GROUP_PREFIX, и их nan_-флаги) → нейтральный код 0; к входу дописаны
                          флаги «группа выключена» (по одному на группу). fit печатает NDCG val в каждом режиме, пишет score_test_<g>.npy.
  finetune --drop-group-infer full,hist,itstat,iagg,f123   предсказания по режимам после одного дообучения: <tag>/ (full) и <tag>_<g>/
  finetune --ft-group-drop SPEC   group-drop только на дообучении для старых сетей БЕЗ флагов групп (вариант noflag: столбцы группы → 0,
                          история — как hist-drop, входы сети не меняются → старый чекпоинт грузится как есть); p = 0 — обычный ft
  fit --log-steps N       печатать скользящий лосс каждые N шагов (обкатка: лосс падает), в записи эпохи — gpu_mem_gb
  finetune --x2-dir DIR   Н1 на дообучении для старой сети без X2: входной слой inp[0] и skip расширяются на столбцы X2 (старые веса
                          копируются, новые столбцы — нули) → до дообучения предсказания равны старым (печатается x2_parity_max_abs)
  finetune --x2-dir DIR --x2-lr-mult K   то же, но столбцы X2 — отдельные nn.Parameter (inp[0] и skip → SplitLinear) в своей группе AdamW
                          с lr × K (под Adam масштаб градиента сокращается, поэтому не хук, а своя группа); остальная сеть — lr

settf_h11 (03.11) = settf_h10 + флаги дообучения из разбора курса DeepRecSys (все по умолчанию выключены, старые прогоны воспроизводятся):
finetune --reseed (seed torch после сборки сети — честные парные плечи), --gam K / --gam-mult (кусочно-линейная поправка логита по каждому
числовому признаку, нулевой старт, узлы по кодам val∪test без меток), --head-mult (контроль: свой lr головы), --save-ft (веса после ft);
SETTF_TF32=1 — TF32 в fit и finetune.

Трансформер по множеству кандидатов ленты на инженерных признаках (как лучшая одиночная модель 1-го места RecSys 2024 Ekstra Bladet).

Каждый кандидат — токен из 144 признаков быстрой выборки (v1 + статистики + B), нормированных rank-gauss по train; категория — эмбеддинг.
Внимание по всей ленте, softmax-лосс по кликам ленты. Сравнение — с LightGBM на той же выборке (pf_B.npy из gq.py).
python cup/settf.py prep            # ./shm/akr_cup/q → ./shm/akr_cup/settf/{train,val}_{X,cat,y,off,feed}.npy
python cup/settf.py fit --run runs/settf --epochs 8   (через run_gpu.sh: CUDA_VISIBLE_DEVICES задаёт карту)
v2 (признаки собираются на поде, где есть всё): SETTF_DIR=./tmp/akr_cup/settf2 python cup/settf.py prep --source pod --files 80 \
   --extra ./tmp/akr_cup/itemagg   → train/val/test; столбцы — общие для train/val/test (test в feats_v1 урезан до 91 признака)
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import click
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from metric import bootstrap_ci, ndcg_per_feed  # noqa: E402

D = Path(os.environ.get('SETTF_DIR', './shm/akr_cup/settf'))
Q = Path('./shm/akr_cup/q')
NON = {'feed_id', 'item_id', 'target', 'pos', 'timestamp', 'item_in_hist'}


@click.group()
def main():
    pass


def q_files(split):
    """Файлы быстрой выборки по одному (как gq.load, но без склейки всего в память)."""
    for f in sorted((Q / 'feats' / split).glob('*.parquet')):
        yield pl.concat(
            [pl.read_parquet(Q / sub / split / f.name) for sub in ('feats', 'stats', 'newfeat')], how='horizontal'
        )


TRAIN_PARTS = ['train']  # prep --train-splits train,train_odd — 2/3 train


def pod_paths(split, files):
    if split == 'train':
        ps = [p for part in TRAIN_PARTS for p in sorted((Path('./data/feats_v1') / part).glob('*.parquet'))]
        return ps[:files] if files else ps
    return sorted((Path('./data/feats_v1') / split).glob('*.parquet'))


def pod_files(split, files, extra):
    from newfeat import b_feats

    R = Path('.')
    for f in pod_paths(split, files):
        d = pl.concat([pl.read_parquet(f), pl.read_parquet(R / 'feats_v1s' / f.parent.name / f.name)], how='horizontal')
        d = pl.concat(
            [d, b_feats(d)] + [pl.read_parquet(Path(e) / f.parent.name / f.name) for e in extra], how='horizontal'
        )
        if 'target' not in d.columns:
            d = d.with_columns(pl.lit(0, pl.Int8).alias('target'))
        yield d


@main.command()
@click.option('--source', type=click.Choice(['q', 'pod']), default='q')
@click.option('--files', type=int, default=80, help='pod: сколько файлов feats_v1/train')
@click.option('--extra', multiple=True, help='pod: каталоги с готовыми признаками <dir>/<split>/<файл>')
@click.option('--train-splits', default='train', help='части feats_v1 для train: train или train,train_odd (2/3 train)')
@click.option('--cols-json', default=None, help='JSON со списком признаков (подмножество) — для большого объёма')
@click.option('--int8', 'as_int8', is_flag=True, help='хранить X в int8 (round(v·32)) — вдвое меньше места')
@click.option('--procs', type=int, default=1, help='pod: файлы обрабатываются параллельно, каждый пишет свой кусок X')
def prep(source, files, extra, train_splits, cols_json, as_int8, procs):
    from scipy.special import erfinv

    TRAIN_PARTS[:] = train_splits.split(',')

    D.mkdir(parents=True, exist_ok=True)
    it = (lambda sp: q_files(sp)) if source == 'q' else (lambda sp: pod_files(sp, files, extra))
    splits = ('val', 'train') if source == 'q' else ('val', 'test', 'train')
    heads = [next(it(sp)) for sp in splits]
    common = set(heads[0].columns).intersection(*[h.columns for h in heads[1:]])
    if source == 'pod':  # части train (train, train_odd) собирались разными версиями — берём признаки, что есть во всех
        from newfeat import B_NAMES

        R = Path('.')
        for part in TRAIN_PARTS:
            f0 = sorted((R / 'feats_v1' / part).glob('*.parquet'))[0]
            # столбцы из --extra тоже (до 31.10 они здесь отбрасывались — сеть не видела I и N)
            common &= (
                set(pl.read_parquet_schema(f0))
                | set(pl.read_parquet_schema(R / 'feats_v1s' / part / f0.name))
                | set(B_NAMES)
                | {c for e in extra for c in pl.read_parquet_schema(Path(e) / part / f0.name)}
            )
    A_PRE = ('hes', 'hcat_rec_et', 'hcat_last_es', 'hu_es')
    cols = [
        c for c in heads[0].columns if c in common and c not in NON and not c.startswith(A_PRE) and c != 'category_id'
    ]
    if cols_json:
        keep = set(json.loads(Path(cols_json).read_text()))
        cols = [c for c in cols if c in keep]
    del heads
    q_files_ = it
    # границы rank-gauss — по выборке строк из 8 файлов train
    samp = (
        pl.concat([d.select(cols).sample(fraction=0.3, seed=i) for i, d in zip(range(8), q_files_('train'))])
        .cast(pl.Float32)
        .to_numpy()
    )
    qs = np.linspace(0, 1, 1001)
    edges = [
        np.unique(np.nanquantile(samp[:, j], qs)) if np.isfinite(samp[:, j]).any() else np.array([0.0])
        for j in range(len(cols))
    ]
    nan_cols = [j for j in range(len(cols)) if np.isnan(samp[:, j]).any()]
    del samp
    (D / 'meta.json').write_text(
        json.dumps({'cols': cols, 'nan_cols': [cols[j] for j in nan_cols], 'int8_scale': 32 if as_int8 else None})
    )

    def transform(df):
        X = df.select(cols).cast(pl.Float32).to_numpy()
        out = np.zeros((len(X), len(cols) + len(nan_cols)), np.float16)
        for j in range(len(cols)):
            x, e = X[:, j], edges[j]
            nan = np.isnan(x)
            if len(e) > 1:
                u = np.interp(np.where(nan, e[0], x), e, np.linspace(0, 1, len(e)))
                out[:, j] = np.where(nan, 0, math.sqrt(2) * erfinv(np.clip(u, 1e-3, 1 - 1e-3) * 2 - 1))
        for k, j in enumerate(nan_cols):
            out[:, len(cols) + k] = np.isnan(X[:, j])
        if as_int8:
            return np.clip(np.round(out.astype(np.float32) * 32), -127, 127).astype(np.int8)
        return out

    if procs > 1 and source == 'pod':
        _prep_parallel(splits, files, extra, cols, edges, nan_cols, as_int8, procs)
        return
    for name in splits:
        paths = sorted((Q / 'feats' / name).glob('*.parquet')) if source == 'q' else pod_paths(name, files)
        n = sum(pl.scan_parquet(f).select(pl.len()).collect().item() for f in paths)
        X = np.lib.format.open_memmap(
            D / f'{name}_X.npy',
            mode='w+',
            dtype=np.int8 if as_int8 else np.float16,
            shape=(n, len(cols) + len(nan_cols)),
        )
        cats, ys, gs, k = [], [], [], 0
        for df in q_files_(name):
            X[k : k + df.height] = transform(df)
            k += df.height
            cats.append(df['category_id'].to_numpy().astype(np.int16))
            ys.append(df['target'].to_numpy().astype(np.float32))
            gs.append(df['feed_id'].to_numpy())
        assert k == n
        X.flush()
        g = np.concatenate(gs)
        starts = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
        np.save(D / f'{name}_cat.npy', np.concatenate(cats))
        np.save(D / f'{name}_y.npy', np.concatenate(ys))
        np.save(D / f'{name}_off.npy', np.r_[starts, len(g)].astype(np.int64))
        np.save(D / f'{name}_feed.npy', g[starts])
        print(name, X.shape, len(starts), 'feeds', flush=True)


_P = {}


def _prep_init(state):
    _P.update(state)
    TRAIN_PARTS[:] = state['train_parts']


def _prep_one(args):
    """Один файл: признаки → rank-gauss → свой кусок memmap X; возвращает категории, метки, ленты."""
    from scipy.special import erfinv

    name, i, start, path = args
    cols, edges, nan_cols = _P['cols'], _P['edges'], _P['nan_cols']
    R = Path('.')
    from newfeat import b_feats

    d = pl.concat(
        [pl.read_parquet(path), pl.read_parquet(R / 'feats_v1s' / Path(path).parent.name / Path(path).name)],
        how='horizontal',
    )
    d = pl.concat(
        [d, b_feats(d)] + [pl.read_parquet(Path(e) / Path(path).parent.name / Path(path).name) for e in _P['extra']],
        how='horizontal',
    )
    if 'target' not in d.columns:
        d = d.with_columns(pl.lit(0, pl.Int8).alias('target'))
    X = d.select(cols).cast(pl.Float32).to_numpy()
    out = np.zeros((len(X), len(cols) + len(nan_cols)), np.float32)
    for j in range(len(cols)):
        x, e = X[:, j], edges[j]
        nan = np.isnan(x)
        if len(e) > 1:
            u = np.interp(np.where(nan, e[0], x), e, np.linspace(0, 1, len(e)))
            out[:, j] = np.where(nan, 0, math.sqrt(2) * erfinv(np.clip(u, 1e-3, 1 - 1e-3) * 2 - 1))
    for k, j in enumerate(nan_cols):
        out[:, len(cols) + k] = np.isnan(X[:, j])
    mm = np.load(D / f'{name}_X.npy', mmap_mode='r+')
    mm[start : start + len(X)] = (
        np.clip(np.round(out * 32), -127, 127).astype(np.int8) if _P['int8'] else out.astype(np.float16)
    )
    mm.flush()
    return (
        i,
        d['category_id'].to_numpy().astype(np.int16),
        d['target'].to_numpy().astype(np.float32),
        d['feed_id'].to_numpy(),
    )


def _prep_parallel(splits, files, extra, cols, edges, nan_cols, as_int8, procs):
    from multiprocessing import get_context

    state = {
        'cols': cols,
        'edges': edges,
        'nan_cols': nan_cols,
        'extra': list(extra),
        'int8': as_int8,
        'train_parts': list(TRAIN_PARTS),
    }
    for name in splits:
        paths = pod_paths(name, files)
        ns = [pl.scan_parquet(f).select(pl.len()).collect().item() for f in paths]
        starts = np.r_[0, np.cumsum(ns)[:-1]]
        n = int(sum(ns))
        X = np.lib.format.open_memmap(
            D / f'{name}_X.npy',
            mode='w+',
            dtype=np.int8 if as_int8 else np.float16,
            shape=(n, len(cols) + len(nan_cols)),
        )
        del X
        with get_context('spawn').Pool(procs, initializer=_prep_init, initargs=(state,)) as pool:
            res = sorted(
                pool.imap_unordered(_prep_one, [(name, i, int(starts[i]), str(p)) for i, p in enumerate(paths)]),
                key=lambda r: r[0],
            )
        g = np.concatenate([r[3] for r in res])
        st = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
        np.save(D / f'{name}_cat.npy', np.concatenate([r[1] for r in res]))
        np.save(D / f'{name}_y.npy', np.concatenate([r[2] for r in res]))
        np.save(D / f'{name}_off.npy', np.r_[st, len(g)].astype(np.int64))
        np.save(D / f'{name}_feed.npy', g[st])
        print(name, (n, len(cols) + len(nan_cols)), len(st), 'feeds', flush=True)


HC = ['history__item_id__embedding_idx', 'history__event_type', 'history__event_source', 'history__category_id']


@main.command('prep-hist')
@click.option('--train-splits', default='train')
@click.option('--hist', 'H', type=int, default=64)
@click.option('--procs', type=int, default=6)
def prep_hist(train_splits, H, procs):
    """История и эмбеддинги для сети «пользователь + история + кандидаты» (как модель №5 из статьи Авито про нейроранкер главной):
    по лентам — последние H событий (индекс эмбеддинга товара, тип, источник, категория) и эмбеддинг пользователя, по строкам —
    индекс эмбеддинга кандидата. Порядок лент и строк — как у prep (те же файлы feats_v1) → {split}_{hemb,het,hes,hcat,uemb,cemb}.npy"""
    from multiprocessing import get_context

    TRAIN_PARTS[:] = train_splits.split(',')
    for name in ('val', 'test', 'train'):
        paths = [str(p) for p in pod_paths(name, 0)]
        with get_context('spawn').Pool(procs) as pool:
            res = pool.map(_hist_one, [(p, H) for p in paths])
        feed = np.concatenate([r.pop('feed') for r in res])
        if (D / f'{name}_feed.npy').exists():
            assert (np.load(D / f'{name}_feed.npy') == feed).all(), 'порядок лент не совпал с prep'
        for k in res[0]:
            np.save(D / f'{name}_{k}.npy', np.concatenate([r[k] for r in res]))
        print(name, len(feed), 'feeds', flush=True)


def _hist_one(args):
    path, H = args
    path = Path(path)
    R = Path('.')
    raw_split = 'train' if path.parent.name.startswith('train') else path.parent.name
    f = pl.read_parquet(path, columns=['feed_id', 'item_id']).with_row_index('r')
    raw = pl.read_parquet(
        R / 'data/competition' / raw_split / 'impressions' / path.name,
        columns=['feed_id', 'item_id', 'item_id__embedding_idx', 'user_embedding'] + HC,
    )
    cand = raw.select('feed_id', 'item_id', 'item_id__embedding_idx').explode(['item_id', 'item_id__embedding_idx'])
    occ = (
        pl.int_range(pl.len()).over(['feed_id', 'item_id']).alias('occ')
    )  # в train бывают повторы item_id в ленте (0 = нет id)
    j = f.with_columns(occ).join(cand.with_columns(occ), on=['feed_id', 'item_id', 'occ'], how='left').sort('r')
    assert j.height == f.height
    g = f['feed_id'].to_numpy()
    feeds = g[np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]]
    h = (
        pl.DataFrame({'feed_id': feeds, 'k': np.arange(len(feeds))})
        .join(raw.select('feed_id', 'user_embedding', *[pl.col(c).list.head(H) for c in HC]), on='feed_id', how='left')
        .sort('k')
    )
    L = h[HC[0]].list.len().fill_null(0).to_numpy().astype(np.int64)
    rows = np.repeat(np.arange(len(feeds)), L)
    cols = np.arange(L.sum()) - np.repeat(np.r_[0, np.cumsum(L)[:-1]], L)
    out = {
        'feed': feeds,
        'hlen': L.astype(np.int16),
        'cemb': j['item_id__embedding_idx'].fill_null(-1).to_numpy().astype(np.int32),
        'uemb': np.stack(h['user_embedding'].to_numpy()).astype(np.int8),
    }
    for c, k, dt, fill in zip(HC, ('hemb', 'het', 'hes', 'hcat'), (np.int32, np.int8, np.int8, np.int8), (-1, 0, 0, 0)):
        a = np.full((len(feeds), H), fill, dt)
        v = h[c].explode().drop_nulls().to_numpy()
        assert len(v) == L.sum()
        a[rows, cols] = v
        out[k] = a
    return out


def load_emb_table(split, dev):
    """Таблица эмбеддингов товаров части на GPU (int8 [N,128]); на шаре train-таблица обрезана — есть только первые size//128 строк."""
    import torch

    p = Path('./data/competition') / split / 'item_embeddings' / 'data.memmap'
    emb_dir = os.environ.get('SETTF_EMB_DIR')  # h15: свой каталог таблиц (обкатка: «train» = таблица val)
    local = Path(emb_dir or './tmp/akr_cup/emb') / f'{split}.memmap'
    if local.exists():
        p = local
    n = p.stat().st_size // 128
    if (
        split == 'train' and not emb_dir
    ):  # ловушка шары: битая data.memmap train короче на 20 МиБ — только исправленная таблица
        assert n == 81_557_944, f'таблица эмбеддингов train {p}: {n} строк ≠ 81 557 944 (битая копия?)'
    mm = np.memmap(p, np.int8, 'r', shape=(n, 128))
    E = torch.empty((n, 128), dtype=torch.int8, device=dev)
    for s in range(0, n, 2_000_000):
        E[s : s + 2_000_000] = torch.from_numpy(np.ascontiguousarray(mm[s : s + 2_000_000])).to(dev)
    return E


PLE_SPEC = (
    None  # num16: {"pos": позиции столбцов во входе сети, "nan": позиции их флагов NaN (−1 — нет), "K": число бинов}
)
SHIFTED = ('f4', 'it_', 'lit_', 'im_f4', 'iz_f4', 'idev_f4', 'isd_f4')
TABM = 0  # h18: число голов TabM-mini (0 — выключено)
NO_ATTN = False  # h16: поточечный MLP вместо трансформера по ленте (fit --no-attn; finetune/tw — из args.json)
SDEPTH = 0.0  # 09.11 ночь: стохастическая глубина энкодера (p последнего слоя; линейно 0 → p по глубине); 0 — обычный nn.TransformerEncoder
# h15 Р1: группы признаков для group-drop (префиксы имён столбцов settf9F meta; nan_<имя> — флаги пропусков тех же признаков)
GROUP_PREFIX = {
    'hist': (),  # токены истории + DIN (X не трогается)
    'itstat': ('it_', 'lit_', 'hist_cnt', 'cand_cnt'),  # статистики товара по train: CTR/COEC/EWM/показы, популярность
    'iagg': ('i_', 'im_', 'isd_', 'idev_', 'iz_'),  # агрегаты I по товару через все ленты без меток
    'f123': ('f1', 'f2', 'f3'),
}  # f1–f3 и их ранги/отклонения в ленте и категории  # 35 столбцов, меняющих знак связи с кликом train → val (dX_flip)


def ple_spec(K=16):
    """num16: несдвинутые числовые столбцы, поданные в сеть (позиции во входе с учётом Feeds.keep), и позиции их флагов NaN."""
    meta = json.loads((D / 'meta.json').read_text())
    cols, nanc = meta['cols'], meta['nan_cols']
    names = cols + [f'nan_{c}' for c in nanc]
    keep = Feeds.keep if Feeds.keep is not None else np.arange(len(names))
    at = {int(k): i for i, k in enumerate(keep)}
    js = [j for j in range(len(cols)) if j in at and not cols[j].startswith(SHIFTED)]
    return {
        'pos': [at[j] for j in js],
        'nan': [at.get(len(cols) + nanc.index(cols[j]), -1) if cols[j] in nanc else -1 for j in js],
        'cols': [j for j in js],
        'K': K,
    }


def gd_width():
    """сколько столбцов-флагов групп дописано ко входу сети"""
    return len(Feeds.gd) if Feeds.gd and not Feeds.gd_noflag else 0


def setup_groups(spec, noflag=False, indep=False):
    """'hist:0.25,itstat:0.1,…' → Feeds.gd / gd_p / gd_cols (позиции во входе после Feeds.keep). Пустая строка — выключено.
    indep (09.11 ночь, план v3): каждая группа выбрасывается независимо со своей p (сумма может быть > 1); иначе — одна группа на ленту (Р1)."""
    Feeds.gd, Feeds.gd_p, Feeds.gd_cols, Feeds.gd_nan, Feeds.gd_noflag, Feeds.gd_indep = [], None, {}, {}, noflag, indep
    if not spec:
        return
    pairs = [x.split(':') for x in spec.split(',') if x]
    Feeds.gd = [g for g, _ in pairs]
    Feeds.gd_p = np.array([float(v) for _, v in pairs])
    assert set(Feeds.gd) <= set(GROUP_PREFIX) and (Feeds.gd_p.max() <= 1 if indep else Feeds.gd_p.sum() <= 1 + 1e-9), (
        spec
    )
    meta = json.loads((D / 'meta.json').read_text())
    names = meta['cols'] + [f'nan_{c}' for c in meta['nan_cols']]
    keep = Feeds.keep if Feeds.keep is not None else np.arange(len(names))
    inp = [names[k] for k in keep]
    for g in Feeds.gd:
        pre = GROUP_PREFIX[g]
        Feeds.gd_cols[g] = np.array(
            [i for i, c in enumerate(inp) if pre and c.removeprefix('nan_').startswith(pre)], np.int64
        )
        Feeds.gd_nan[g] = np.array(
            [i for i, c in enumerate(inp) if pre and c.startswith('nan_') and c[4:].startswith(pre)], np.int64
        )
    print(
        json.dumps(
            {
                'group_drop': dict(zip(Feeds.gd, Feeds.gd_p.round(4).tolist())),
                'noflag': noflag,
                'cols': {g: [inp[i] for i in v] for g, v in Feeds.gd_cols.items()},
                'nan_to_1': {g: [inp[i] for i in v] for g, v in Feeds.gd_nan.items()},
            }
        ),
        flush=True,
    )


def gd_apply(X, gi):
    """X [B, W, F] (последние len(gd) столбцов — флаги групп): у лент с gi = j столбцы группы j → 0, флаг j → 1. gi = −1 — ничего."""
    F0 = X.shape[2] - gd_width()
    for j, g in enumerate(Feeds.gd):
        sel = np.flatnonzero(gi == j)
        if not len(sel):
            continue
        cols = Feeds.gd_cols[g]
        if len(cols):
            X[sel[:, None, None], np.arange(X.shape[1])[None, :, None], cols[None, None, :]] = 0
        nc = Feeds.gd_nan[g]
        if len(
            nc
        ):  # признаки с флагом пропуска — в состояние «пропуск» (значение 0 + nan_ = 1), а не «медиана при наличии»
            X[sel[:, None, None], np.arange(X.shape[1])[None, :, None], nc[None, None, :]] = 1
        if not Feeds.gd_noflag:
            X[sel, :, F0 + j] = 1


def gd_draw(X):
    """Р1: случайный выброс групп у лент батча X (на месте); возвращает hdrop [B] — у кого выключен путь истории.
    Без indep — одна группа на ленту (тот же поток случайных чисел, что раньше в train_steps); indep — каждая группа независимо."""
    n = len(X)
    if Feeds.gd_indep:
        hd = np.zeros(n, bool)
        for j, g in enumerate(Feeds.gd):
            m = Feeds._gd_rng.random(n) < Feeds.gd_p[j]
            gd_apply(X, np.where(m, j, -1))
            if g == 'hist':
                hd |= m
        return hd
    gi = np.searchsorted(np.cumsum(Feeds.gd_p), Feeds._gd_rng.random(n), 'right')
    gi[gi >= len(Feeds.gd)] = -1
    gd_apply(X, gi)
    return gd_hdrop(gi)


def gd_hdrop(gi):
    """лентам с выключенной группой hist — путь истории выключен"""
    return gi == Feeds.gd.index('hist') if 'hist' in Feeds.gd else np.zeros(len(gi), bool)


class Feeds:
    keep = None  # индексы столбцов X, которые подаём в сеть (None — все)
    x2 = False  # дописывать доп. признаки {split}_X2.npy (cup/make_x2.py) к X
    posb = False  # поправка на позицию показа (есть только у train: {split}_pos.npy, cup/make_pos.py)
    iid = False  # обучаемые эмбеддинги id товара ({split}_iid.npy, cup/make_iid.py)
    kd = 0.0  # вес дистилляции: мягкие метки учителя {split}_soft.npy (settf.py teacher)
    extra_tokens = 0  # история: токенов на ленту сверх кандидатов (1 + H) — учитывается в бюджете батча
    dom = False  # признак домена последним столбцом X: 0 — train, 1 — val/test (совместное обучение --val-mix)
    fw = False  # r3: веса лент train в лоссе ({split}_fw.npy, доменное перевзвешивание; val/test без весов)
    x2_dir = None  # h15: каталог с {split}_X2.npy (по умолчанию — SETTF_DIR)
    fw_path = None  # h15: путь к весам лент train
    hist_drop = 0.0  # h15: доля лент train без пути истории при обучении
    nohist = False  # h15: режим без истории для всех лент (инференс и дообучение)
    _drop_rng = None
    gd = []  # h15 Р1: группы group-drop (порядок флагов во входе)
    gd_p = None  # их вероятности на ленту в обучении
    gd_cols = {}  # группа → позиции столбцов во входе сети (значения и их nan_-флаги) → 0
    gd_nan = {}  # группа → позиции nan_-флагов её признаков → 1 («пропуск», как у холодного товара; код значения при NaN в prep = 0)
    gd_mode = None  # принудительный режим инференса: None — полный, иначе имя выключенной группы
    gd_noflag = False  # без столбцов-флагов групп (старые сети: --ft-group-drop)
    gd_indep = False  # 09.11 ночь: независимый выброс каждой группы (setup_groups indep)
    _gd_rng = None
    log_steps = 0
    cat_lam = 0.0  # h20: вес того же лосса внутри (лента, категория) в дообучении
    cat_kind = 'both'  # h20: какие члены внутри категории: both | softmax | lambda (при loss mix)
    ssl_lam = 0.0  # h21: вес SSL-lite (восстановление замаскированного X кандидатов на лентах без меток)
    ssl_frac = 0.15  # h21: доля маскируемых строк кандидатов
    _ssl_rng = None
    loss_variant = ''  # 08.11 G1–G3: "" | rcr | null | smooth — замена softmax-части лосса (softmax / mix) при обучении
    rcr_alpha = 0.7  # G1 RCR: α·ListCE(σ(s)) + (1 − α)·BCE
    smooth_eps = 0.1  # G3: доля целевой массы на негативах (∝ 1 − γ, γ ~ U(0, 1) на каждый шаг)
    null_w = 0.25  # G2: вес лент без кликов (цель — «нулевой кандидат» net.null_b)
    cold_mask = 0.0  # G4: доля тёплых строк (ds.warm) val, у которых столбцы статистик train → «холодные» значения
    cold_pos = None  # G4: позиции этих столбцов во входе сети (после keep, до X2)
    cold_vals = None  # G4: их значения у настоящих холодных строк (мода по столбцу)
    _cold_rng = None
    dedup = False  # 08.11 B3: история сворачивается по объявлению (первое = самое свежее вхождение; число событий и multi-hot типов — hcnt/hmt)

    def __init__(self, name, hist=False):
        # SETTF_RAM=1: X целиком в память процесса — со случайными лентами в батчах чтение memmap с диска упирается в IO (31.10: эпоха > 40 мин)
        self.X = np.load(D / f'{name}_X.npy', mmap_mode=None if os.environ.get('SETTF_RAM') == '1' else 'r')
        self.cat = np.load(D / f'{name}_cat.npy')
        self.y = np.load(D / f'{name}_y.npy')
        self.off = np.load(D / f'{name}_off.npy')
        self.feed = np.load(D / f'{name}_feed.npy')
        self.n = np.diff(self.off)
        self.name, self.hist, self.E = name, hist, None
        self.X2 = (
            np.load((Path(Feeds.x2_dir) if Feeds.x2_dir else D) / f'{name}_X2.npy', mmap_mode='r') if Feeds.x2 else None
        )
        if self.X2 is not None:
            assert len(self.X2) == len(self.y), (name, 'X2 rows', len(self.X2), '≠', len(self.y))
        self.pos = np.load(D / f'{name}_pos.npy') if Feeds.posb and (D / f'{name}_pos.npy').exists() else None
        self.iid = np.load(D / f'{name}_iid.npy') if Feeds.iid else None
        self.soft = np.load(D / f'{name}_soft.npy') if Feeds.kd and (D / f'{name}_soft.npy').exists() else None
        fwp = Path(Feeds.fw_path) if (Feeds.fw_path and name == 'train') else D / f'{name}_fw.npy'
        self.fw = np.load(fwp).astype(np.float32) if Feeds.fw and fwp.exists() else None
        if Feeds.fw and self.fw is not None:
            assert len(self.fw) == len(self.feed), (name, len(self.fw), len(self.feed))
            print(
                f'feed weights {name}: mean {self.fw.mean():.3f} q05/50/95 {np.quantile(self.fw, [0.05, 0.5, 0.95]).round(3)}',
                flush=True,
            )
        if hist:
            self.h = {k: np.load(D / f'{name}_{k}.npy') for k in ('hemb', 'het', 'hes', 'hcat', 'hlen', 'uemb', 'cemb')}
            assert len(self.h['cemb']) == len(self.y) and len(self.h['hemb']) == len(self.feed)

    def hist_batch(self, idx, rows, mask, dev):
        """Тензоры истории для лент idx (rows/mask — строки кандидатов из get); индексы за пределами таблицы → −1 (нет эмбеддинга).
        B3 (Feeds.dedup): история свёрнута по объявлению — dedup_hist; дополнительно hcnt (событий на объявление) и hmt (биты типов)."""
        import torch

        n = self.E.shape[0]
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)  # noqa: E731
        cemb, hemb = np.where(mask, self.h['cemb'][rows], -1), self.h['hemb'][idx]
        het, hes, hcat, hlen = self.h['het'][idx], self.h['hes'][idx], self.h['hcat'][idx], self.h['hlen'][idx]
        extra = {}
        if Feeds.dedup:
            hemb, het, hes, hcat, hlen, hcnt, hmt = dedup_hist(hemb, het, hes, hcat, hlen, n)
            extra = {'hcnt': t(hcnt.astype(np.int64)), 'hmt': t(hmt.astype(np.int64))}
        cemb, hemb = np.where(cemb < n, cemb, -1), np.where(hemb < n, hemb, -1)
        return {
            'E': self.E,
            'cemb': t(cemb.astype(np.int64)),
            'hemb': t(hemb.astype(np.int64)),
            'het': t(het.astype(np.int64)),
            'hes': t(hes.astype(np.int64)),
            'hcat': t(hcat.astype(np.int64)),
            'hmask': t(np.arange(hemb.shape[1])[None, :] < hlen[:, None]),
            'uemb': t(self.h['uemb'][idx]),
            **extra,
            **(
                {'iid': t((np.where(mask, self.iid[rows], 0).astype(np.int64) % (1 << 22)))}
                if self.iid is not None
                else {}
            ),
        }

    def batches(self, budget, shuffle, rng=None, subset=None):
        """Ленты группируем по длине, в батче не больше budget токенов (кандидатов × ширина); subset — индексы лент."""
        order = (
            np.argsort(self.n, kind='stable')
            if subset is None
            else np.asarray(subset)[np.argsort(self.n[subset], kind='stable')]
        )
        if shuffle:  # перемешиваем внутри «корзин» близкой длины
            order = order[
                np.argsort(self.n[order] // 8 * 1_000_000 + rng.integers(0, 1_000_000, len(order)), kind='stable')
            ]
        out, cur, w = [], [], 0
        for i in order:
            m = int(self.n[i])
            if cur and (len(cur) + 1) * (max(w, m) + self.extra_tokens) > budget:
                out.append(cur)
                cur, w = [], 0
            cur.append(i)
            w = max(w, m)
        if cur:
            out.append(cur)
        if shuffle:
            rng.shuffle(out)
        return out

    def get(self, idx):
        idx = np.asarray(idx)
        st, n = self.off[idx], self.n[idx]
        W = int(n.max())
        ar = np.arange(W)[None, :]
        mask = ar < n[:, None]
        rows = np.where(mask, st[:, None] + ar, 0)
        X = np.asarray(self.X[rows.ravel()]).reshape(len(idx), W, -1)
        if X.dtype == np.int8:
            X = X.astype(np.float32) / 32
        if Feeds.keep is not None:
            X = X[..., Feeds.keep]
        if self.X2 is not None:
            x2 = np.asarray(self.X2[rows.ravel()]).reshape(len(idx), W, -1).astype(np.float32)
            if self.X2.dtype == np.int8:
                x2 = x2 / 32
            X = np.concatenate([X, x2 * mask[..., None]], -1)
        if Feeds.dom:
            X = np.concatenate([X, np.full(X.shape[:2] + (1,), float(self.name != 'train'), np.float32)], -1)
        if Feeds.gd:
            if not Feeds.gd_noflag:
                X = np.concatenate([X, np.zeros(X.shape[:2] + (len(Feeds.gd),), np.float32)], -1)
            if Feeds.gd_mode is not None:
                gd_apply(X, np.full(len(idx), Feeds.gd.index(Feeds.gd_mode)))
        return X, np.where(mask, self.cat[rows], 0).astype(np.int64), np.where(mask, self.y[rows], 0), mask, rows


def _tf32():
    import torch

    if os.environ.get('SETTF_TF32') == '1':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


@main.command()
@click.option('--run', type=click.Path(path_type=Path), required=True)
@click.option('--epochs', type=int, default=8)
@click.option('--d', type=int, default=None, help='ширина (по умолчанию 128; 256 при --no-attn)')
@click.option('--layers', type=int, default=3)
@click.option('--heads', type=int, default=4)
@click.option('--lr', type=float, default=1e-3)
@click.option('--budget', type=int, default=24000, help='токенов в батче')
@click.option('--dropout', type=float, default=0.1)
@click.option('--drop-prefix', multiple=True, help='не подавать столбцы с такими префиксами (и их маски пропусков)')
@click.option('--seed', type=int, default=0)
@click.option(
    '--loss',
    'loss_kind',
    type=click.Choice(['softmax', 'lambda', 'mix', 'listmle']),
    default='softmax',
    help='softmax по кликам ленты / LambdaRank с |ΔNDCG| / их сумма / ListMLE (статья Авито); дообучение берёт тот же лосс из args.json',
)
@click.option(
    '--hist',
    'use_hist',
    is_flag=True,
    help='токены пользователя и истории + эмбеддинги товаров (prep-hist) в одном трансформере с кандидатами',
)
@click.option('--max-feeds', type=int, default=0, help='учить только на первых N лентах train (проверка на подвыборке)')
@click.option('--kd', type=float, default=0.0, help='вес дистилляции к учителю (train_soft.npy из settf.py teacher)')
@click.option('--x2', 'use_x2', is_flag=True, help='дописать к признакам кандидата {split}_X2.npy (cup/make_x2.py)')
@click.option(
    '--keep-cols',
    default='',
    help='подавать только эти признаки (через запятую, + их маски пропусков) — сеть «как в статье» на сырых входах',
)
@click.option(
    '--hist-parts',
    default='user,hist,cand',
    help='абляция --hist: какие части подавать (токен пользователя, события, эмбеддинг кандидата)',
)
@click.option(
    '--val-mix',
    type=int,
    default=0,
    help='совместное обучение: каждую эпоху W проходов по лентам val (фолды ≠ --val-fold) вперемешку с train',
)
@click.option(
    '--val-fold',
    type=int,
    default=-1,
    help='с --val-mix: фолд val (как в finetune), который не видит обучение — по нему оценка и OOF',
)
@click.option('--dom', is_flag=True, help='признак домена (train 0 / val, test 1) последним столбцом X')
@click.option(
    '--ema',
    'ema_decay',
    type=float,
    default=0.0,
    help='EMA весов (decay на шаг, напр. 0.9995): оценка и model.pt — по усреднённым весам',
)
@click.option(
    '--init-from',
    'init_from',
    type=click.Path(path_type=Path),
    default=None,
    help='тёплый старт: веса model.pt другой сети (новые части — с нуля)',
)
@click.option(
    '--reseed',
    'fit_reseed',
    is_flag=True,
    help='torch.manual_seed(seed) после сборки и загрузки сети — одинаковый поток dropout у плеч',
)
@click.option('--new-mult', type=float, default=1.0, help='lr новых частей (ple_*) = lr × new-mult')
@click.option(
    '--feed-weights',
    'feed_weights',
    is_flag=True,
    help='r3: веса лент train из {SETTF_DIR}/train_fw.npy (h15: в обоих слагаемых mix)',
)
@click.option('--fw-path', default=None, help='h15: веса лент train из этого npy (включает --feed-weights)')
@click.option('--x2-dir', default=None, help='h15: каталог {split}_X2.npy (включает --x2)')
@click.option(
    '--hist-drop', type=float, default=0.0, help='h15: доля лент train без пути истории (токены + DIN) при обучении'
)
@click.option('--nohist-infer', is_flag=True, help='h15: обучение и предсказание целиком в режиме без истории')
@click.option(
    '--save-epochs', default='', help='h15: сохранить EMA-веса после этих эпох (через запятую) → model_e<k>.pt'
)
@click.option(
    '--group-drop',
    default='',
    help='h15 Р1: hist:0.25,itstat:0.1,iagg:0.1,f123:0.05 — выключение одной группы на ленту в обучении',
)
@click.option('--log-steps', type=int, default=0, help='h15: печатать скользящий лосс каждые N шагов')
@click.option('--no-attn', is_flag=True, help='h16: поточечный listwise MLP без внимания по ленте (только без --hist)')
@click.option('--tabm', type=int, default=0, help='h18: TabM-mini с K головами (вместе с --no-attn)')
@click.option('--no-x', 'no_x', is_flag=True, help='h19: без инженерных столбцов X (только эмбеддинги и история)')
def fit(
    run,
    epochs,
    d,
    layers,
    heads,
    lr,
    budget,
    dropout,
    drop_prefix,
    seed,
    loss_kind,
    use_hist,
    max_feeds,
    hist_parts,
    kd,
    use_x2,
    keep_cols,
    ema_decay,
    val_mix,
    val_fold,
    dom,
    init_from,
    fit_reseed,
    new_mult,
    feed_weights,
    fw_path,
    x2_dir,
    hist_drop,
    nohist_infer,
    save_epochs,
    group_drop,
    log_steps,
    no_attn,
    tabm,
    no_x,
):
    import torch

    global NO_ATTN, TABM
    NO_ATTN = no_attn
    TABM = tabm
    assert not tabm or no_attn, '--tabm только с --no-attn'
    d = d or (256 if no_attn else 128)
    assert not (no_attn and use_hist) or tabm, '--no-attn с --hist — только TabM (sims)'
    if tabm and use_hist:
        assert set(hist_parts.split(',')) <= {'sims', 'rec', 'num16'}, (
            'TabM с историей: только sims,rec,num16 (без токенов и DIN)'
        )
    torch.manual_seed(seed)
    Feeds.dom = dom
    Feeds.fw = feed_weights or bool(fw_path)
    Feeds.fw_path = fw_path
    use_x2 = use_x2 or bool(x2_dir)
    Feeds.x2 = use_x2
    Feeds.x2_dir = x2_dir
    Feeds.hist_drop = hist_drop
    Feeds.nohist = nohist_infer
    Feeds._drop_rng = np.random.default_rng(seed + 777)
    Feeds.log_steps = log_steps
    save_ep = {int(x) for x in save_epochs.split(',') if x}
    Feeds.kd = kd
    Feeds.posb = 'posb' in hist_parts.split(',')
    Feeds.iid = 'iid' in hist_parts.split(',')

    run.mkdir(parents=True, exist_ok=True)
    dev = torch.device(os.environ.get('SETTF_DEV', 'cuda'))
    _tf32()
    tr, va = Feeds('train', use_hist), Feeds('val', use_hist)
    H = tr.h['hemb'].shape[1] if use_hist else 0
    if use_hist:
        Feeds.extra_tokens = 0 if no_attn else 1 + hist_cfg(hist_parts, H)[0]
        tr.E, va.E = load_emb_table('train', dev), load_emb_table('val', dev)
    sub = np.arange(min(max_feeds, len(tr.feed))) if max_feeds else None
    if drop_prefix:
        meta = json.loads((D / 'meta.json').read_text())
        names = meta['cols'] + [f'nan_{c}' for c in meta['nan_cols']]
        bad = tuple(drop_prefix) + tuple(f'nan_{x}' for x in drop_prefix)
        Feeds.keep = np.array([i for i, c in enumerate(names) if not c.startswith(bad)])
        print('columns', len(names), '->', len(Feeds.keep), flush=True)
    if keep_cols:
        meta = json.loads((D / 'meta.json').read_text())
        names = meta['cols'] + [f'nan_{c}' for c in meta['nan_cols']]
        kc = set(keep_cols.split(',')) | {f'nan_{c}' for c in keep_cols.split(',')}
        Feeds.keep = np.array([i for i, c in enumerate(names) if c in kc])
        print('columns', len(names), '->', len(Feeds.keep), flush=True)
    if no_x:
        Feeds.keep = np.zeros(0, np.int64)
        print('columns X: 0 (--no-x)', flush=True)
    setup_groups(group_drop)
    Feeds._gd_rng = np.random.default_rng(seed + 991)
    F_in = (
        (tr.X.shape[1] if Feeds.keep is None else len(Feeds.keep))
        + (tr.X2.shape[1] if use_x2 else 0)
        + int(dom)
        + gd_width()
    )

    global PLE_SPEC
    if 'num16' in hist_parts.split(','):
        PLE_SPEC = ple_spec(16)
    net = make_net(F_in, d, layers, heads, dropout, H, hist_parts).to(dev)
    if PLE_SPEC is not None:  # границы бинов — квантили кодов train (2 млн строк), без строк с NaN признака
        rs = np.random.default_rng(0)
        smp = (
            np.asarray(tr.X[np.sort(rs.choice(len(tr.X), min(len(tr.X), 2_000_000), replace=False))]).astype(np.float32)
            / 32
        )
        K = PLE_SPEC['K']
        lo = np.zeros((len(PLE_SPEC['cols']), K), np.float32)
        w = np.ones_like(lo)
        names_nan = json.loads((D / 'meta.json').read_text())
        for t_, j in enumerate(PLE_SPEC['cols']):
            v = smp[:, j]
            cname = names_nan['cols'][j]
            if cname in names_nan['nan_cols']:
                v = v[smp[:, len(names_nan['cols']) + names_nan['nan_cols'].index(cname)] == 0]
            e = np.quantile(v, np.linspace(0, 1, K + 1)) if len(v) else np.linspace(-1, 1, K + 1)
            lo[t_] = e[:-1]
            w[t_] = np.maximum(e[1:] - e[:-1], 1e-6)
        net.ple_lo.copy_(torch.from_numpy(lo))
        net.ple_w.copy_(torch.from_numpy(w))
        print(json.dumps({'num16': len(PLE_SPEC['cols']), 'K': K}), flush=True)
    if init_from:
        sd = torch.load(Path(init_from) / 'model.pt', map_location=dev, weights_only=True)
        miss, unexp = net.load_state_dict(sd, strict=False)
        assert not unexp and all(k.startswith(('ple_', 'posb')) for k in miss), (miss, unexp)
        print(json.dumps({'init_from': str(init_from), 'new': miss}), flush=True)
    if fit_reseed:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    (run / 'args.json').write_text(
        json.dumps(
            {
                'd': d,
                'layers': layers,
                'heads': heads,
                'dropout': dropout,
                'drop_prefix': list(drop_prefix),
                'loss': loss_kind,
                'hist': H,
                'max_feeds': max_feeds,
                'hist_parts': hist_parts,
                'feed_weights': feed_weights,
                'keep_cols': keep_cols,
                'x2': use_x2,
                'kd': kd,
                'ema': ema_decay,
                'dom': dom,
                'val_mix': val_mix,
                'val_fold': val_fold,
                'init_from': str(init_from) if init_from else None,
                'lr': lr,
                'epochs': epochs,
                'seed': seed,
                'budget': budget,
                'x2_dir': x2_dir,
                'fw_path': fw_path,
                'hist_drop': hist_drop,
                'nohist_infer': nohist_infer,
                'save_epochs': save_epochs,
                'group_drop': group_drop,
                'h15': True,
                'no_attn': no_attn,
                'h16': True,
                'tabm': tabm,
                'no_x': no_x,
                'h19': True,
            }
        )
    )
    newp = [p for n_, p in net.named_parameters() if n_.startswith('ple_')]
    groups = [{'params': [p for n_, p in net.named_parameters() if not n_.startswith('ple_')], 'lr': lr}]
    if newp:
        groups.append({'params': newp, 'lr': lr * new_mult})
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    nb = len(tr.batches(budget, True, rng, subset=sub))
    mix, ev = None, None
    if val_mix:  # фолды лент val — как в finetune (seed 42); фолд val_fold обучение не видит
        uf = np.unique(va.feed)
        fold_of = dict(zip(uf, np.random.default_rng(42).integers(0, 5, len(uf))))
        fo = np.array([fold_of[x] for x in va.feed])
        mix = [(va, np.flatnonzero(fo != val_fold), val_mix)]
        nb += val_mix * (
            len(va.batches(budget, True, np.random.default_rng(0), subset=mix[0][1])) + 5
        )  # запас: число батчей прохода плавает
        if val_fold >= 0:
            ev = np.flatnonzero(fo == val_fold)
            evr = np.concatenate([np.arange(va.off[i], va.off[i + 1]) for i in ev])
        print(
            'val-mix',
            val_mix,
            'фолд',
            val_fold,
            'лент val в обучении',
            len(mix[0][1]),
            'шагов на эпоху',
            nb,
            flush=True,
        )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, [g['lr'] for g in opt.param_groups], total_steps=epochs * nb + 10, pct_start=0.05
    )

    ema = (
        torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(ema_decay))
        if ema_decay
        else None
    )
    feedrow = np.repeat(va.feed, va.n)
    tie = 1e-9 * np.random.default_rng(0).random(int(va.n.sum()))
    best, hist = -1, []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tl = train_steps(net, tr, budget, rng, opt, sched, dev, feeds=sub, loss_kind=loss_kind, ema=ema, mix=mix)
        s = predict(ema.module if ema else net, va, budget, dev)
        per = (
            ndcg_per_feed(feedrow, va.y, s + tie)[1]['ndcg']
            if ev is None
            else ndcg_per_feed(feedrow[evr], va.y[evr], s[evr] + tie[evr])[1]['ndcg']
        )
        r = {
            'epoch': ep,
            'ndcg': float(per.mean()),
            'train_loss': round(tl, 4),
            'epoch_s': round(time.time() - t0),
            'gpu_mem_gb': round(torch.cuda.max_memory_allocated() / 2**30, 2),
        }
        if ema is not None:  # для сравнения — сырые веса
            sr = predict(net, va, budget, dev)
            r['ndcg_raw'] = round(
                float(
                    (
                        ndcg_per_feed(feedrow, va.y, sr + tie)
                        if ev is None
                        else ndcg_per_feed(feedrow[evr], va.y[evr], sr[evr] + tie[evr])
                    )[1]['ndcg'].mean()
                ),
                5,
            )
        pfb = Q / 'pf_B.npy'
        if pfb.exists():
            r['minus_lgb_B'] = bootstrap_ci(per, np.load(pfb))
        if Feeds.hist_drop > 0 and use_hist:  # тот же чекпоинт в режиме без истории
            Feeds.nohist = True
            sn = predict(ema.module if ema else net, va, budget, dev)
            Feeds.nohist = False
            r['ndcg_nohist'] = round(float(ndcg_per_feed(feedrow, va.y, sn + tie)[1]['ndcg'].mean()), 5)
        for g in Feeds.gd:  # Р1: тот же чекпоинт с выключенной группой
            Feeds.gd_mode = g
            sg = predict(ema.module if ema else net, va, budget, dev)
            Feeds.gd_mode = None
            r[f'ndcg_off_{g}'] = round(float(ndcg_per_feed(feedrow, va.y, sg + tie)[1]['ndcg'].mean()), 5)
        hist.append(r)
        print(json.dumps(r), flush=True)
        if ep in save_ep:
            torch.save((ema.module if ema else net).state_dict(), run / f'model_e{ep}.pt')
        if r['ndcg'] > best:
            best = r['ndcg']
            np.save(run / 'score_val.npy', s)
            if ev is not None:  # OOF отложенного фолда в формате finetune (строки, оценки)
                np.save(run / f'oof_fold{val_fold}.npy', np.stack([evr, s[evr]]))
            np.save(run / 'pf_val.npy', per)
            torch.save((ema.module if ema else net).state_dict(), run / 'model.pt')
    (run / 'run.json').write_text(json.dumps({'history': hist, 'best': best}, indent=1))
    if (D / 'test_X.npy').exists():  # предсказание теста лучшей эпохой (порядок строк = feats_v1/test)
        net.load_state_dict(torch.load(run / 'model.pt', map_location=dev, weights_only=True))
        del tr
        te = Feeds('test', use_hist)
        if use_hist:
            te.E = load_emb_table('test', dev)
        np.save(run / 'score_test.npy', predict(net, te, budget, dev))
        if Feeds.hist_drop > 0 and use_hist:
            Feeds.nohist = True
            np.save(run / 'score_test_nohist.npy', predict(net, te, budget, dev))
            Feeds.nohist = False
        for g in Feeds.gd:
            Feeds.gd_mode = g
            np.save(run / f'score_test_{g}.npy', predict(net, te, budget, dev))
            Feeds.gd_mode = None
    print('DONE', json.dumps({'best': best}), flush=True)


def dedup_hist(hemb, het, hes, hcat, hlen, n):
    """B3 (TWIN V2 / TransAct V2): повторные события по одному объявлению → один токен на месте самого свежего вхождения (позиция 0 —
    свежее). Тип/источник/категория — от этого вхождения; hcnt — число событий, hmt — биты типов всех событий (тип < 16).
    События без эмбеддинга (индекс < 0 или ≥ n) не склеиваются между собой. Длина истории → число уникальных."""
    B, H = hemb.shape
    oe, ot, os_, oc = np.full_like(hemb, -1), np.zeros_like(het), np.zeros_like(hes), np.zeros_like(hcat)
    cnt, mt, ln = np.zeros((B, H), np.int32), np.zeros((B, H), np.int64), np.zeros_like(hlen)
    for b in range(B):
        L = int(hlen[b])
        if L <= 0:
            continue
        e = hemb[b, :L].astype(np.int64)
        key = np.where((e >= 0) & (e < n), e, -2 - np.arange(L))
        _, first, inv, c = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
        o = np.argsort(first, kind='stable')
        k = len(o)
        rank = np.empty(k, np.int64)
        rank[o] = np.arange(k)
        fo = first[o]
        oe[b, :k], ot[b, :k], os_[b, :k], oc[b, :k] = hemb[b, fo], het[b, fo], hes[b, fo], hcat[b, fo]
        cnt[b, :k] = c[o]
        bits = np.zeros(k, np.int64)
        np.bitwise_or.at(bits, rank[inv.ravel()], np.left_shift(1, np.clip(het[b, :L].astype(np.int64), 0, 15)))
        mt[b, :k] = bits
        ln[b] = k
    return oe, ot, os_, oc, ln, cnt, mt


TACT_TR, TACT_TN, TACT_DT = 8, 24, 48  # B1: свежих событий, ближайших по косинусу, ширина ветки


def hist_cfg(parts, H):
    """Из списка частей: сколько событий идёт токенами (tok<N>, по умолчанию все H) и сколько голов у target attention (din<K>, din = 2)."""
    use = parts.split(',')
    tok = [int(p[3:]) for p in use if p.startswith('tok') and p[3:].isdigit()]
    dk = [2 if p == 'din' else int(p[3:]) for p in use if p == 'din' or (p.startswith('din') and p[3:].isdigit())]
    return (min(H, tok[0]) if tok else H), (dk[0] if dk else 0)


@main.command()
@click.option(
    '--runs', required=True, help='сети-учителя через запятую (каталоги с model.pt, args.json); данные — SETTF_DIR'
)
@click.option('--budget', type=int, default=96000)
def teacher(runs, budget):
    """Учитель для дистилляции: каждая сеть предсказывает ленты train, средние вероятности softmax внутри ленты копятся в памяти
    → {SETTF_DIR}/train_soft.npy (float16). Логиты на диск не пишутся: 01.11 кэш 4.5 ГБ в /tmp совпал с остановкой пода."""
    import torch

    dev = torch.device(os.environ.get('SETTF_DEV', 'cuda'))
    tr = None
    acc = None
    off = np.load(D / 'train_off.npy')
    g = np.repeat(np.arange(len(off) - 1), np.diff(off))
    for r in runs.split(','):
        r = Path(r)
        a = json.loads((r / 'args.json').read_text())
        H = a.get('hist', 0)
        Feeds.x2, Feeds.iid = a.get('x2', False), 'iid' in a.get('hist_parts', '').split(',')
        if tr is None:
            tr = Feeds('train', bool(H))
            if H:
                tr.E = load_emb_table('train', dev)
        Feeds.extra_tokens = 1 + hist_cfg(a.get('hist_parts', ''), H)[0] if H else 0
        net = make_net(
            tr.X.shape[1], a['d'], a['layers'], a['heads'], a['dropout'], H, a.get('hist_parts', 'user,hist,cand')
        ).to(dev)
        net.load_state_dict(torch.load(r / 'model.pt', map_location=dev, weights_only=True))
        z = predict(net, tr, budget, dev).astype(np.float32)
        del net
        z = np.exp(z - np.maximum.reduceat(z, off[:-1])[g])
        z /= np.add.reduceat(z, off[:-1])[g]
        acc = z if acc is None else acc + z
        del z
        print('teacher', r.name, time.strftime('%H:%M:%S'), flush=True)
    np.save(D / 'train_soft.npy', (acc / len(runs.split(','))).astype(np.float16))
    print('DONE teacher', flush=True)


def make_tabm(F_in, d, K, dropout, layers=2, H=0, parts=''):
    """h19 TabM v2: z = [X, sims(+rec), PLE(num16), cat16] → K адаптеров ±1 → MLP layers × d → K голов; train — [B, W, K], eval — среднее"""
    import torch
    import torch.nn as nn

    use = parts.split(',')
    NS = (23 + (6 if 'rec' in use else 0)) if H and 'sims' in use else 0
    PL = 'num16' in use

    class TabM(nn.Module):
        def __init__(self):
            super().__init__()
            E = 16
            self.cat = nn.Embedding(64, E)
            npl = 0
            if PL:
                n, KB = len(PLE_SPEC['pos']), PLE_SPEC['K']
                self.register_buffer('ple_pos', torch.tensor(PLE_SPEC['pos'], dtype=torch.long))
                self.register_buffer('ple_nan', torch.tensor(PLE_SPEC['nan'], dtype=torch.long))
                self.register_buffer('ple_lo', torch.zeros(n, KB))
                self.register_buffer('ple_w', torch.ones(n, KB))
                self.ple_W = nn.Parameter(torch.randn(n, KB, 4) * 0.1)
                npl = n * 4
            Fp = F_in + NS + npl + E
            self.r = nn.Parameter(torch.randint(0, 2, (K, Fp)).float() * 2 - 1)
            self.w1 = nn.Parameter(torch.randn(Fp, d) * Fp**-0.5)
            self.b1 = nn.Parameter(torch.zeros(d))
            rest = []
            for _ in range(max(layers, 1) - 1):
                rest += [nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d)]
            self.rest = nn.Sequential(*rest, nn.GELU(), nn.Dropout(dropout))
            self.hw = nn.Parameter(torch.randn(K, d) * d**-0.5)
            self.hb = nn.Parameter(torch.zeros(K))

        def sims(self, hb, mask):
            """как Net.sims в трансформере: 23 косинуса кандидата с пользователем/историей (+6 по корзинам давности при rec)"""
            E, ci, hi = hb['E'], hb['cemb'], hb['hemb']
            ce = E[ci.clamp_min(0)].float() * (ci >= 0)[..., None]
            he = E[hi.clamp_min(0)].float() * (hi >= 0)[..., None]
            S = torch.einsum('bwd,bhd->bwh', ce, he) / 65536.0
            hv = (hb['hmask'] & (hi >= 0))[:, None, :].expand_as(S)
            anyh = hv.any(-1).float()
            cnt = hv.sum(-1).clamp_min(1).float()
            Sm = S.masked_fill(~hv, -2.0)
            mx = Sm.max(-1).values.clamp_min(-1) * anyh
            top3 = Sm.topk(3, -1).values.clamp_min(-1).mean(-1) * anyh
            mean = (S * hv).sum(-1) / cnt
            hi08 = ((S > 0.8) & hv).float().sum(-1) / cnt
            su = torch.einsum('bwd,bd->bw', ce, hb['uemb'].float()) / 65536.0
            per = [
                S.masked_fill(~(hv & (hb['het'] == t)[:, None, :]), -2.0).max(-1).values.clamp_min(-1)
                for t in range(1, 11)
            ]
            f = [torch.stack([su, mx, mean, top3, hi08] + per, -1), Sm[..., :8].clamp_min(-1)]
            if 'rec' in use:
                rec = []
                for a, b in ((0, 16), (16, 64), (64, S.shape[-1])):
                    if b <= a:
                        rec += [torch.zeros_like(su), torch.zeros_like(su)]
                        continue
                    vb = hv[..., a:b]
                    rec += [
                        Sm[..., a:b].max(-1).values.clamp_min(-1) * vb.any(-1).float(),
                        (S[..., a:b] * vb).sum(-1) / vb.sum(-1).clamp_min(1),
                    ]
                f.append(torch.stack(rec, -1))
            return torch.cat(f, -1) * mask[..., None]

        def forward(self, x, c, mask, hb=None):
            zs = [x]
            if NS:
                assert hb is not None, 'TabM с sims требует историю (--hist)'
                zs.append(self.sims(hb, mask))
            if PL:
                xs = x[..., self.ple_pos]
                enc = ((xs[..., None] - self.ple_lo) / self.ple_w).clamp(0, 1)
                nn_ = self.ple_nan >= 0
                enc = enc * (1 - ((x[..., self.ple_nan.clamp_min(0)] != 0) & nn_).float())[..., None]
                zs.append(torch.einsum('bwnk,nke->bwne', enc, self.ple_W).flatten(2))
            zs.append(self.cat(c))
            z = torch.cat(zs, -1)  # [B, W, F']
            h = (
                torch.einsum('bwf,kfd->bwkd', z, self.r[:, :, None] * self.w1[None]) + self.b1
            )  # [B, W, K, d] без [B, W, K, F']
            o = (self.rest(h) * self.hw).sum(-1) + self.hb
            return o if self.training else o.mean(-1)

    return TabM()


def make_net(F_in, d, layers, heads, dropout, H=0, parts='user,hist,cand'):
    """H > 0: последовательность [пользователь, H событий истории, кандидаты] — кандидаты смотрят на историю и друг на друга
    (модель №5 из статьи Авито); событие = проекция эмбеддинга товара + тип + источник + категория + позиция."""
    import torch
    import torch.nn as nn

    if TABM:
        return make_tabm(F_in, d, TABM, dropout, layers, H, parts)

    use = parts.split(',')
    HT, DH = hist_cfg(
        parts, H
    )  # tok<N>: токенами в трансформер — N свежих событий, остальная история — через din/rec; din<K> — K голов
    NS = (
        (23 + (6 if 'rec' in use else 0)) if H and 'sims' in use else 0
    )  # явные сходства (модель №3 статьи); rec — по корзинам давности
    assert not DH or NS, 'din считается по матрице косинусов из sims'

    class SDEnc(nn.Module):
        """09.11 ночь: стохастическая глубина — те же слои и ключи весов (layers.<i>.*), что у nn.TransformerEncoder без norm;
        в обучении слой i пропускается целиком (на весь батч) с вероятностью p·i/(L−1); на eval работают все слои.
        model.pt такой сети грузится и в обычную make_net (SDEPTH = 0) — так её читают x2ft и инференс."""

        def __init__(self, layer, n, p):
            super().__init__()
            import copy

            self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n)])
            self.p = [p * i / max(n - 1, 1) for i in range(n)]

        def forward(self, x, src_key_padding_mask=None):
            for lay, p in zip(self.layers, self.p):
                if self.training and p > 0 and float(torch.rand(())) < p:
                    continue
                x = lay(x, src_key_padding_mask=src_key_padding_mask)
            return x

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(F_in + NS, d * 2), nn.GELU(), nn.Linear(d * 2, d))
            self.cat = nn.Embedding(64, d)
            if NO_ATTN:  # h16: слой трансформера без внимания — поточечные residual FFN-блоки
                assert not H, '--no-attn только без истории'
                self.enc = nn.ModuleList(
                    [
                        nn.Sequential(
                            nn.LayerNorm(d), nn.Linear(d, d * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d * 2, d)
                        )
                        for _ in range(layers)
                    ]
                )
            else:
                layer = nn.TransformerEncoderLayer(d, heads, d * 2, dropout, batch_first=True, norm_first=True)
                self.enc = SDEnc(layer, layers, SDEPTH) if SDEPTH > 0 else nn.TransformerEncoder(layer, layers)
            self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
            self.skip = nn.Linear(F_in + NS, 1)  # поточечная часть — «логрег» по признакам
            if (
                H and 'dcn' in use
            ):  # голова DCN-v2 параллельно MLP (модель №5): явные перемножения [состояние, сходства, эмбеддинг]
                D0 = 2 * d + NS
                self.cross = nn.ModuleList([nn.Linear(D0, D0) for _ in range(2)])
                self.cross_out = nn.Linear(D0, 1)
            if H:
                self.eproj = nn.Sequential(nn.Linear(128, d), nn.LayerNorm(d))
                self.emiss = nn.Parameter(torch.zeros(d))
                self.cproj = nn.Linear(d, d)
                self.uproj = nn.Sequential(nn.Linear(128, d), nn.LayerNorm(d))
                self.het, self.hes, self.hpos, self.role = (
                    nn.Embedding(16, d),
                    nn.Embedding(32, d),
                    nn.Embedding(HT, d),
                    nn.Embedding(3, d),
                )
            if (
                'iid' in use
            ):  # обучаемый эмбеддинг id товара (хеш в 4M корзин) — коллаборативный сигнал поверх контентного эмбеддинга
                self.iemb = nn.Embedding(1 << 22, 32)
                nn.init.zeros_(self.iemb.weight)
                self.iproj = nn.Linear(32, d)
            if (
                'num16' in use
            ):  # кусочно-линейные эмбеддинги несдвинутых числовых признаков (курс DeepRecSys, неделя 5; ДЗ3), нулевой выход на старте
                n, K = len(PLE_SPEC['pos']), PLE_SPEC['K']
                self.register_buffer('ple_pos', torch.tensor(PLE_SPEC['pos'], dtype=torch.long))
                self.register_buffer('ple_nan', torch.tensor(PLE_SPEC['nan'], dtype=torch.long))
                self.register_buffer('ple_lo', torch.zeros(n, K))
                self.register_buffer('ple_w', torch.ones(n, K))
                self.ple_W = nn.Parameter(torch.randn(n, K, 4) * 0.1)
                self.ple_out = nn.Linear(n * 4, d)
                nn.init.zeros_(self.ple_out.weight)
                nn.init.zeros_(self.ple_out.bias)
            if 'posb' in use:  # сдвиг логита за позицию показа min(pos, 63) — только при обучении на train
                self.posb = nn.Embedding(64, 1)
                nn.init.zeros_(self.posb.weight)
            if (
                H and DH
            ):  # target attention (DIN/SIM): каждый кандидат сам взвешивает все H событий по косинусу, типу, источнику, давности
                self.din_t, self.din_s, self.din_p = nn.Embedding(16, DH), nn.Embedding(32, DH), nn.Embedding(H, DH)
                self.din_a = nn.Parameter(torch.full((DH,), 8.0))
                self.din_v = nn.Linear(d, d)
                self.din_o = nn.Linear(DH * d, d)
            if (
                H and 'ddx' in use
            ):  # B3: биты типов и число событий объявления (история свёрнута Feeds.dedup); нулевой старт
                self.dd_mt, self.dd_cnt = nn.Linear(16, d), nn.Embedding(8, d)
                nn.init.zeros_(self.dd_mt.weight)
                nn.init.zeros_(self.dd_mt.bias)
                nn.init.zeros_(self.dd_cnt.weight)
                self.register_buffer(
                    'dd_bounds', torch.tensor([1, 2, 3, 4, 7, 15]), persistent=False
                )  # 1,2,3,4,5–7,8–15,16+
                if DH:
                    self.dd_a = nn.Parameter(torch.zeros(DH))  # + a·ln(n) в логит DIN
            if (
                H and 'tact' in use
            ):  # B1 (TransAct): у каждого кандидата своя последовательность — TR свежих + TN ближайших по косинусу
                assert NS, 'tact берёт косинусы из sims'
                DT = TACT_DT
                self.tact_e, self.tact_c = nn.Linear(d, DT), nn.Linear(d, DT)
                self.tact_t, self.tact_s, self.tact_p = nn.Embedding(16, DT), nn.Embedding(32, DT), nn.Embedding(H, DT)
                self.tact_cos = nn.Parameter(torch.zeros(DT))
                self.tact_enc = nn.TransformerEncoder(
                    nn.TransformerEncoderLayer(DT, 2, DT * 2, dropout, batch_first=True, norm_first=True), 1
                )
                self.tact_out = nn.Linear(2 * DT, d)  # нулевой старт → на старте выход сети не меняется
                nn.init.zeros_(self.tact_out.weight)
                nn.init.zeros_(self.tact_out.bias)

        def ddemb(self, hb):
            """B3: [B, H, d] — проекция битов типов + эмбеддинг корзины числа событий"""
            mt = ((hb['hmt'][..., None] >> torch.arange(16, device=hb['hmt'].device)) & 1).float()
            return self.dd_mt(mt) + self.dd_cnt(torch.bucketize(hb['hcnt'].clamp_min(1), self.dd_bounds))

        def tact(self, E, hb, ci, S, hv, ddv=None):
            """B1: токен = проекция события + кандидата + их произведение + тип/источник/позиция + w·cos; 1 слой внимания на кандидата;
            выход — [среднее по свежим, max по всем] → d (нулевой старт). Кандидаты без истории получают 0."""
            B, W, Hn = S.shape
            TR, TN = min(TACT_TR, Hn), min(TACT_TN, max(Hn - TACT_TR, 0))
            ids = [torch.arange(TR, device=S.device).expand(B, W, TR)]
            if TN:
                ids.append(S.masked_fill(~hv, -2.0)[..., TR:].topk(TN, -1).indices + TR)
            idx = torch.cat(ids, -1)
            T = idx.shape[-1]
            val, cosg = hv.gather(-1, idx), S.gather(-1, idx)
            ev = self.item(E, hb['hemb']) + (ddv if ddv is not None else 0)
            pe = self.tact_e(ev) + self.tact_t(hb['het']) + self.tact_s(hb['hes']) + self.tact_p.weight[:Hn]
            g = pe.gather(1, idx.reshape(B, W * T, 1).expand(-1, -1, pe.shape[-1])).view(B, W, T, -1)
            pc = self.tact_c(ci)[:, :, None]
            tok = g + pc + g * pc + cosg[..., None] * self.tact_cos
            anyv = val.any(-1)
            km = ~val
            km[..., 0] = (
                km[..., 0] & anyv
            )  # без истории: один открытый токен (нет NaN во внимании), выход ниже обнуляется
            o = self.tact_enc(tok.reshape(B * W, T, -1), src_key_padding_mask=km.reshape(B * W, T)).view(B, W, T, -1)
            vf = (~km).to(o.dtype)[..., None]
            rec = (o[:, :, :TR] * vf[:, :, :TR]).sum(2) / vf[:, :, :TR].sum(2).clamp_min(1)
            mx = o.masked_fill(km[..., None], -1e4).max(2).values
            return self.tact_out(torch.cat([rec, mx], -1)) * anyv[..., None].to(o.dtype)

        def item(self, E, idx):
            v = self.eproj(E[idx.clamp_min(0)].float() / 64)
            return torch.where((idx >= 0)[..., None], v, self.emiss)

        def sims(self, hb, mask):
            """Косинусы эмбеддинга кандидата с пользователем и с каждым событием истории (нормы в таблицах = 256) →
            23 признака: с пользователем, max/mean/top-3 по истории, доля событий с cos > 0.8, max по типам событий 1–10, 8 последних."""
            E, ci, hi = hb['E'], hb['cemb'], hb['hemb']
            ce = E[ci.clamp_min(0)].float() * (ci >= 0)[..., None]
            he = E[hi.clamp_min(0)].float() * (hi >= 0)[..., None]
            S = torch.einsum('bwd,bhd->bwh', ce, he) / 65536.0
            hv = (hb['hmask'] & (hi >= 0))[:, None, :].expand_as(S)
            anyh = hv.any(-1).float()
            cnt = hv.sum(-1).clamp_min(1).float()
            Sm = S.masked_fill(~hv, -2.0)
            mx = Sm.max(-1).values.clamp_min(-1) * anyh
            top3 = Sm.topk(3, -1).values.clamp_min(-1).mean(-1) * anyh
            mean = (S * hv).sum(-1) / cnt
            hi08 = ((S > 0.8) & hv).float().sum(-1) / cnt
            su = torch.einsum('bwd,bd->bw', ce, hb['uemb'].float()) / 65536.0
            per = [
                S.masked_fill(~(hv & (hb['het'] == t)[:, None, :]), -2.0).max(-1).values.clamp_min(-1)
                for t in range(1, 11)
            ]
            f = [torch.stack([su, mx, mean, top3, hi08] + per, -1), Sm[..., :8].clamp_min(-1)]
            if 'rec' in use:  # max и среднее косинуса по корзинам давности: события 0–15, 16–63, 64+
                rec = []
                for a, b in ((0, 16), (16, 64), (64, S.shape[-1])):
                    if b <= a:
                        rec += [torch.zeros_like(su), torch.zeros_like(su)]
                        continue
                    vb = hv[..., a:b]
                    rec += [
                        Sm[..., a:b].max(-1).values.clamp_min(-1) * vb.any(-1).float(),
                        (S[..., a:b] * vb).sum(-1) / vb.sum(-1).clamp_min(1),
                    ]
                f.append(torch.stack(rec, -1))
            return torch.cat(f, -1) * mask[..., None], S, hv

        def forward(self, x, c, mask, hb=None):
            if hb is not None and NS:
                sf, S, hv = self.sims(hb, mask)
                x = torch.cat([x, sf], -1)
            h = self.inp(x) + self.cat(c)
            if 'num16' in use:
                xs = x[..., self.ple_pos]
                enc = ((xs[..., None] - self.ple_lo) / self.ple_w).clamp(0, 1)
                nn_ = self.ple_nan >= 0
                enc = enc * (1 - ((x[..., self.ple_nan.clamp_min(0)] != 0) & nn_).float())[..., None]
                h = h + self.ple_out(torch.einsum('bwnk,nke->bwne', enc, self.ple_W).flatten(2))
            if hb is None:
                if NO_ATTN:
                    for blk in self.enc:
                        h = h + blk(h)
                else:
                    h = self.enc(h, src_key_padding_mask=~mask)
                return (self.out(h) + self.skip(x)).squeeze(-1)
            E = hb['E']
            ci = self.item(E, hb['cemb'])
            h = h + self.role.weight[2] + (self.cproj(ci) if 'cand' in use else 0)
            if 'iid' in use:
                h = h + self.iproj(self.iemb(hb['iid']))
            hd = hb.get('hdrop')  # h15: ленты без пути истории (bool [B])
            ddv = None
            if 'ddx' in use:
                assert 'hcnt' in hb, 'ddx требует свёрнутую историю (Feeds.dedup = True)'
                ddv = self.ddemb(hb)
            if DH:
                lg = (
                    self.din_a * S[..., None]
                    + self.din_t(hb['het'])[:, None]
                    + self.din_s(hb['hes'])[:, None]
                    + self.din_p.weight
                )
                if ddv is not None and hasattr(self, 'dd_a'):
                    lg = lg + self.dd_a * torch.log(hb['hcnt'].clamp_min(1).float())[:, None, :, None]
                w = torch.softmax(lg.masked_fill(~hv[..., None], -1e4), 2) * hv.any(-1)[..., None, None].float()
                hv_ = self.din_v(self.item(E, hb['hemb']) + self.het(hb['het']) + (ddv if ddv is not None else 0))
                dz = self.din_o(torch.einsum('bwhk,bhd->bwkd', w, hv_).flatten(2))
                h = h + (dz if hd is None else dz * (~hd)[:, None, None].to(dz.dtype))
            if 'tact' in use:
                tz = self.tact(E, hb, ci, S, hv, ddv)
                h = h + (tz if hd is None else tz * (~hd)[:, None, None].to(tz.dtype))
            t = slice(0, HT)
            hh = (
                self.item(E, hb['hemb'][:, t])
                + self.het(hb['het'][:, t])
                + self.hes(hb['hes'][:, t])
                + self.cat(hb['hcat'][:, t])
                + self.hpos.weight
                + self.role.weight[1]
                + (ddv[:, t] if ddv is not None else 0)
            )
            u = self.role.weight[0] + (self.uproj(hb['uemb'].float() / 64) if 'user' in use else 0)
            seq = torch.cat([u.expand(len(h), -1)[:, None], hh, h], 1)
            hm_ = hb['hmask'][:, t] & ('hist' in use)
            if hd is not None:
                hm_ = hm_ & ~hd[:, None]
            m = torch.cat([torch.ones_like(mask[:, :1]), hm_, mask], 1)
            h = self.enc(seq, src_key_padding_mask=~m)[:, 1 + HT :]
            out = self.out(h) + self.skip(x)
            if 'dcn' in use:
                x0 = torch.cat([h, ci] + ([sf] if NS else []), -1)
                xl = x0
                for w in self.cross:
                    xl = x0 * w(xl) + xl
                out = out + self.cross_out(xl)
            return out.squeeze(-1)

    return Net()


def widen_x2(sd, at, n):
    """веса старой сети → вход шире на n столбцов X2, вставленных на позицию at (после столбцов X, до dom/флагов/сходств); новые — нули"""
    import torch

    out = dict(sd)
    for k in ('inp.0.weight', 'skip.weight'):
        W = sd[k]
        out[k] = torch.cat([W[:, :at], torch.zeros(W.shape[0], n, dtype=W.dtype, device=W.device), W[:, at:]], 1)
    return out


def x2_parity(old_net, net, ds, feeds, budget, dev):
    """предсказания старой сети без X2 и расширенной с X2 на лентах feeds до дообучения — должны совпасть"""
    x2b = ds.X2
    ds.X2 = None
    s0 = predict(old_net, ds, budget, dev, feeds=feeds)
    ds.X2 = x2b
    s1 = predict(net, ds, budget, dev, feeds=feeds)
    rows = np.concatenate([np.arange(ds.off[i], ds.off[i + 1]) for i in feeds])
    d = float(np.abs(s0[rows] - s1[rows]).max())
    print(json.dumps({'x2_parity_max_abs': d, 'feeds': int(len(feeds))}), flush=True)
    return d


def split_x2(net, at, n):
    """Н1 ×lr: inp[0] и skip старой сети → SplitLinear (старый Linear как есть + отдельный Parameter для n столбцов X2, нулевой старт)"""
    import torch
    import torch.nn as nn

    class SplitLinear(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.x2w = nn.Parameter(torch.zeros(base.out_features, n, device=base.weight.device))

        def forward(self, x):
            return self.base(torch.cat([x[..., :at], x[..., at + n :]], -1)) + x[..., at : at + n] @ self.x2w.t()

    net.inp[0] = SplitLinear(net.inp[0])
    net.skip = SplitLinear(net.skip)
    net._x2params = [net.inp[0].x2w, net.skip.x2w]
    return net


def opt_groups(net, groups, lr, mult):
    """выносит параметры X2 (split_x2) в свою группу с lr × mult; groups — список групп AdamW без них"""
    xp = getattr(net, '_x2params', None)
    if not xp:
        return groups
    ids = {id(p) for p in xp}
    out = [dict(g, params=[p for p in g['params'] if id(p) not in ids]) for g in groups]
    return out + [{'params': xp, 'lr': lr * mult}]


def load_widened(run, ckpt, F_in, a, H, dev, va, n2, split=False, extra_parts=''):
    """для finetune/tw: старая сеть без X2 → расширенная (split — столбцы X2 отдельными параметрами); проверка паритета на 300 лентах.
    extra_parts (08.11 B1/B3: tact, ddx) — новые части с нулевым выходом, в старом model.pt их нет; паритет проверяет и их нулевой старт."""
    import torch

    sd = torch.load(run / ckpt, map_location=dev, weights_only=True)
    at = va.X.shape[1] if Feeds.keep is None else len(Feeds.keep)
    parts = a.get('hist_parts', 'user,hist,cand')
    parts2 = ','.join([parts] + [p for p in extra_parts.split(',') if p])
    old = make_net(F_in - n2, a['d'], a['layers'], a['heads'], a['dropout'], H, parts).to(dev)
    old.load_state_dict(sd)

    def _load(net_, sd_):
        miss, unexp = net_.load_state_dict(sd_, strict=False)
        assert not unexp and all(k.startswith(('tact_', 'dd_')) for k in miss), (miss, unexp)

    if split:
        net = make_net(F_in - n2, a['d'], a['layers'], a['heads'], a['dropout'], H, parts2).to(dev)
        _load(net, sd)
        split_x2(net, at, n2)
    else:
        net = make_net(F_in, a['d'], a['layers'], a['heads'], a['dropout'], H, parts2).to(dev)
        _load(net, widen_x2(sd, at, n2))
    d = x2_parity(old, net, va, np.arange(min(300, len(va.feed))), 48000, dev)
    assert d < 1e-3, f'паритет X2 нарушен: {d}'
    del old
    return net


def predict(net, ds, budget, dev, feeds=None):
    """Оценки по строкам ds (по всем лентам или только по индексам лент feeds)."""
    import torch

    net.eval()
    s = np.zeros(len(ds.y), np.float32)
    with torch.no_grad():
        for b in ds.batches(budget * 2, False, subset=feeds):
            X, c, _, mask, rows = ds.get(b)
            hb = ds.hist_batch(np.asarray(b), rows, mask, dev) if ds.hist else None
            if hb is not None and Feeds.nohist:
                hb['hdrop'] = torch.ones(len(b), dtype=torch.bool, device=dev)
            elif hb is not None and Feeds.gd_mode == 'hist':
                hb['hdrop'] = torch.ones(len(b), dtype=torch.bool, device=dev)
            p = (
                net(
                    torch.from_numpy(X).float().to(dev), torch.from_numpy(c).to(dev), torch.from_numpy(mask).to(dev), hb
                )
                .float()
                .cpu()
                .numpy()
            )
            st = ds.off[np.asarray(b)]
            for k, i in enumerate(b):
                s[st[k] : st[k] + ds.n[i]] = p[k, : ds.n[i]]
    net.train()
    return s


def lambda_loss(s, y, mask, per_feed=False, c=None):
    """LambdaRank по всей ленте: логистика по парам (y_i > y_j) с весом |ΔNDCG| от перестановки при текущем порядке."""
    import torch

    B, W = s.shape
    with torch.no_grad():
        order = s.argsort(1, descending=True)
        rank = torch.empty_like(order)
        rank.scatter_(1, order, torch.arange(W, device=s.device).expand(B, W))
        disc = 1.0 / torch.log2(rank.float() + 2)
        gain = (2**y - 1) * mask
        ideal = (
            (gain.sort(1, descending=True)[0] / torch.log2(torch.arange(W, device=s.device).float() + 2))
            .sum(1)
            .clamp_min(1e-9)
        )
        pair = (y[:, :, None] > y[:, None, :]) & mask[:, :, None] & mask[:, None, :]
        if c is not None:  # h20: только пары внутри одной категории
            pair = pair & (c[:, :, None] == c[:, None, :])
        w = (
            (gain[:, :, None] - gain[:, None, :]).abs()
            * (disc[:, :, None] - disc[:, None, :]).abs()
            / ideal[:, None, None]
            * pair
        )
    v = (torch.nn.functional.softplus(s[:, None, :] - s[:, :, None]) * w).sum((1, 2))
    return v if per_feed else v.mean()


def cat_softmax_loss(s, y, mask, c, K=64):
    """h20: softmax-CE внутри каждой (лента, категория) с кликом и ≥ 2 товарами; среднее по таким группам ленты, затем по лентам с ними."""
    import torch

    C = torch.nn.functional.one_hot(c.long().clamp(0, K - 1), K).bool() & mask[..., None]  # [B, W, K]
    yf = y.float()
    nk = C.sum(1)
    yk = (C * yf[..., None]).sum(1)
    valid = (yk > 0) & (nk >= 2)
    if not bool(valid.any()):
        return s.sum() * 0.0
    lse = torch.logsumexp(s[..., None].masked_fill(~C, -1e4), 1)  # [B, K]
    num = ((s[..., None] - lse[:, None, :]) * (yf[..., None] * C)).sum(1)
    lk = -num / yk.clamp_min(1e-9)
    per = (lk * valid).sum(1) / valid.sum(1).clamp_min(1)
    return per[valid.any(1)].mean()


def ssl_attach(net, d, F_in, dev):
    """h21 SSL-lite: голова восстановления X кандидата из его состояния перед выходной головой (вход net.out, хук)"""
    import torch

    assert hasattr(net, 'out'), 'SSL-lite: нужна сеть с головой out (не TabM)'
    cap = {}
    net.out.register_forward_hook(lambda m, i, o: cap.__setitem__('h', i[0]))
    head = torch.nn.Linear(d, F_in).to(dev)
    return {'cap': cap, 'head': head, 'queue': [], 'tot': 0.0, 'k': 0}


def ssl_recon_loss(net, ssl, dev):
    """h21 SSL-lite: в батче лент без меток (ssl["ds"], ленты ssl["feeds"]) доля Feeds.ssl_frac строк кандидатов получает X = 0;
    голова восстанавливает исходный X этих строк из их состояния (MSE по столбцам X, коды rank-gauss/32). Свой ГСЧ — Feeds._ssl_rng."""
    import torch

    ds = ssl['ds']
    if not ssl['queue']:
        ssl['queue'] = list(ds.batches(ssl['budget'], True, Feeds._ssl_rng, subset=ssl['feeds']))
    b = ssl['queue'].pop()
    X, c, y, mask, rows = ds.get(b)
    sel = (Feeds._ssl_rng.random(mask.shape) < Feeds.ssl_frac) & mask
    if not sel.any():
        return None
    hb = ds.hist_batch(np.asarray(b), rows, mask, dev) if ds.hist else None
    Xm = X.copy()
    Xm[sel] = 0
    net(torch.from_numpy(Xm).float().to(dev), torch.from_numpy(c).to(dev), torch.from_numpy(mask).to(dev), hb)
    st = torch.from_numpy(sel).to(dev)
    pred = ssl['head'](ssl['cap']['h'][st].float())
    return ((pred - torch.from_numpy(np.asarray(X[sel], np.float32)).to(dev)) ** 2).mean()


def lambda_rows_ckpt(s, y, mask, chunk):
    """h18: LambdaRank по строкам (per_feed) кусками по chunk строк под checkpoint — в памяти пары W×W только одного куска"""
    import torch
    from torch.utils.checkpoint import checkpoint

    def f(a, b_, m):
        return lambda_loss(a, b_, m, per_feed=True)

    chunk = max(1, int(chunk))
    return torch.cat(
        [
            checkpoint(f, s[i : i + chunk], y[i : i + chunk], mask[i : i + chunk], use_reentrant=False)
            for i in range(0, len(s), chunk)
        ]
    )


def rcr_loss(s, y, mask, alpha):
    """G1 RCR (Bai et al., CIKM 2023): α·ListCE по σ(s) — −Σ y_i/Σy · log(σ(s_i) / Σ_j σ(s_j)) — плюс (1 − α)·BCE(s, y) по строкам ленты.
    s — логиты с −1e4 на пустых позициях; возвращает вектор по лентам."""
    import torch

    F = torch.nn.functional
    yf, m = y.to(s.dtype), mask.to(s.dtype)
    ls = F.logsigmoid(s)
    lden = torch.logsumexp(ls.masked_fill(~mask, -1e4), 1, keepdim=True)
    lce = -((ls - lden) * (yf / yf.sum(1, keepdim=True).clamp_min(1e-9))).sum(1)
    bce = (F.binary_cross_entropy_with_logits(s, yf, reduction='none') * m).sum(1) / m.sum(1).clamp_min(1)
    return alpha * lce + (1 - alpha) * bce


def smooth_softmax_loss(s, y, mask, eps):
    """G3 (XE-NDCG, Bruch 2021, ослабленный): цель softmax = (1 − ε)·y/Σy + ε·(1 − γ)/Σ(1 − γ) по негативам ленты, γ ~ U(0, 1)."""
    import torch

    yf = y.to(s.dtype)
    neg = mask & (yf <= 0)
    g = (1 - torch.rand_like(s)) * neg.float()
    t = (1 - eps) * yf / yf.sum(1, keepdim=True).clamp_min(1e-9) + eps * g / g.sum(1, keepdim=True).clamp_min(1e-9)
    return -(torch.log_softmax(s, 1) * t).sum(1)


def null_softmax_loss(s, y, b0, w_null):
    """G2 (RankFormer-лайт): к логитам ленты добавлен «нулевой кандидат» с обучаемым логитом b0. Ленты с кликами — CE по кликам
    (знаменатель включает b0), ленты без кликов — CE к нулевому с весом w_null. s — все ленты батча (−1e4 на пустых позициях)."""
    import torch

    yf = y.float()
    ext = torch.cat([s.float(), b0.float().reshape(1, 1).expand(len(s), 1)], 1)
    ls = torch.log_softmax(ext, 1)
    ys = yf.sum(1)
    lpos = -(ls[:, :-1] * (yf / ys[:, None].clamp_min(1e-9))).sum(1)
    has = ys > 0
    w = torch.where(has, torch.ones_like(ys), torch.full_like(ys, w_null))
    return (torch.where(has, lpos, -ls[:, -1]) * w).sum() / w.sum().clamp_min(1e-9)


def cold_setup(ds, prefixes, sample=300_000):
    """G4: столбцы статистик объявления из train (по префиксам имён meta.json, значения и их nan_-флаги) и их значения у холодных строк val
    (ds.warm == False) — мода по столбцу. Печатает долю холодных строк, равных моде: < 0,9 значит столбец не чисто «из train» — убрать префикс."""
    meta = json.loads((D / 'meta.json').read_text())
    names = meta['cols'] + [f'nan_{c}' for c in meta['nan_cols']]
    keep = Feeds.keep if Feeds.keep is not None else np.arange(len(names))
    at = {int(k): i for i, k in enumerate(keep)}
    pre = tuple(prefixes) + tuple(f'nan_{p}' for p in prefixes)
    js = [j for j, nm in enumerate(names) if nm.startswith(pre) and j in at]
    assert js, ('G4: нет столбцов с префиксами', prefixes)
    cold = np.flatnonzero(~ds.warm)
    smp = np.sort(np.random.default_rng(0).choice(cold, min(sample, len(cold)), replace=False))
    Xc = np.asarray(ds.X[smp])
    Xc = (Xc.astype(np.float32) / 32 if Xc.dtype == np.int8 else Xc.astype(np.float32))[:, js]
    vals, share = [], []
    for k in range(Xc.shape[1]):
        u, cnt = np.unique(Xc[:, k], return_counts=True)
        vals.append(u[cnt.argmax()])
        share.append(cnt.max() / len(Xc))
    # 08.11: в маску — только столбцы «чисто из train» (доля холодных строк, равных моде, ≥ 0,9; смоук e6: сырые it_* = 1,0, а it_*_rk / *_dm,
    # im_ / isd_ / idev_ / iz_ — 0,03…0,77, это признаки относительно ленты / сплита, у холодных они есть)
    sel = [k for k in range(len(js)) if share[k] >= 0.9]
    assert sel, 'G4: нет столбцов с долей моды ≥ 0,9'
    Feeds.cold_pos = np.array([at[js[k]] for k in sel])
    Feeds.cold_vals = np.array([vals[k] for k in sel], np.float32)
    print(
        json.dumps(
            {
                'G4_cold_rows_val': round(float((~ds.warm).mean()), 4),
                'G4_cols': len(js),
                'G4_cols_used': [names[js[k]] for k in sel],
                'G4_mode_share': {names[j]: round(float(s_), 3) for j, s_ in zip(js, share)},
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def cold_apply(X, rows, mask, ds):
    """G4: у доли Feeds.cold_mask тёплых строк батча столбцы Feeds.cold_pos → Feeds.cold_vals (на месте; X — свежий массив из get)."""
    sel = mask & ds.warm[rows] & (Feeds._cold_rng.random(mask.shape) < Feeds.cold_mask)
    if sel.any():
        sub = X[sel]
        sub[:, Feeds.cold_pos] = Feeds.cold_vals
        X[sel] = sub
    return int(sel.sum())


def listmle_loss(s, y, mask):
    """ListMLE: порядок по метке (ничьи — случайно), на каждом шаге softmax по ещё не выбранным; все шаги разом через logcumsumexp."""
    import torch

    key = torch.where(mask, y * 2 + torch.rand_like(s), -1.0)
    order = key.argsort(1, descending=True)
    ss, mm = s.gather(1, order), mask.gather(1, order)
    ss = ss.masked_fill(~mm, -1e4)
    lse = torch.logcumsumexp(ss.flip(1), 1).flip(1)
    return ((lse - ss) * mm).sum(1).mean()


def train_steps(net, ds0, budget, rng, opt, sched, dev, feeds=None, loss_kind='softmax', ema=None, mix=None, ssl=None):
    import torch

    tot, k = 0.0, 0
    bl = [(ds0, b) for b in ds0.batches(budget, True, rng, subset=feeds)]
    if mix:  # [(датасет, ленты, повторов)] — вперемешку с основными батчами
        for ds2, f2, reps in mix:
            for _ in range(reps):
                bl += [(ds2, b) for b in ds2.batches(budget, True, rng, subset=f2)]
        bl = [bl[i] for i in rng.permutation(len(bl))]
    for ds, b in bl:
        use_soft = ds.soft is not None and Feeds.kd > 0
        X, c, y, mask, rows = ds.get(b)
        has = y.sum(1) > 0
        # при дистилляции (и в G2 «нулевой кандидат») учимся и на лентах без кликов
        keep = np.ones(len(y), bool) if (use_soft or Feeds.loss_variant == 'null') else has
        if not keep.any():
            continue
        X, c, y, mask, rows, has = X[keep], c[keep], y[keep], mask[keep], rows[keep], has[keep]
        if Feeds.cold_mask > 0 and getattr(ds, 'warm', None) is not None:  # G4: «охладить» часть тёплых строк
            cold_apply(X, rows, mask, ds)
        hb = ds.hist_batch(np.asarray(b)[keep], rows, mask, dev) if ds.hist else None
        if hb is not None and Feeds.nohist:
            hb['hdrop'] = torch.ones(len(X), dtype=torch.bool, device=dev)
        elif hb is not None and Feeds.hist_drop > 0 and ds.name == 'train':
            hb['hdrop'] = torch.from_numpy(Feeds._drop_rng.random(len(X)) < Feeds.hist_drop).to(dev)
        if (
            Feeds.gd and Feeds.gd_mode is None
        ):  # Р1: случайная группа на ленту (и в fit, и в finetune); indep — каждая группа независимо
            hdn = gd_draw(X)
            if hb is not None:
                hd_ = torch.from_numpy(hdn).to(dev)
                hb['hdrop'] = hd_ | hb['hdrop'] if 'hdrop' in hb else hd_
        x_t, m_t = torch.from_numpy(X).float().to(dev), torch.from_numpy(mask).to(dev)
        logit = net(x_t, torch.from_numpy(c).to(dev), m_t, hb)
        Kh = 1
        if logit.dim() == 3:  # h18 TabM: K голов → K «копий» ленты, лосс — среднее по головам
            Kh = logit.shape[2]
            assert ds.fw is None and not use_soft and ds.pos is None, 'TabM: без весов лент, дистилляции и posb'
            logit = logit.permute(0, 2, 1).reshape(-1, logit.shape[1])
            m_t = m_t.repeat_interleave(Kh, 0)
            y, has, mask = np.repeat(y, Kh, 0), np.repeat(has, Kh, 0), np.repeat(mask, Kh, 0)
        if ds.pos is not None and hasattr(net, 'posb'):
            logit = logit + net.posb(
                torch.from_numpy(np.where(mask, ds.pos[rows], 0).clip(0, 63).astype(np.int64)).to(dev)
            ).squeeze(-1)
        logit = logit.masked_fill(~m_t, -1e4)
        loss = 0.0
        if has.any():
            hl, yt, hm = (
                (logit, torch.from_numpy(y).to(dev), m_t)
                if has.all()
                else (logit[has], torch.from_numpy(y[has]).to(dev), m_t[has])
            )
            fw = (
                torch.from_numpy(ds.fw[np.asarray(b)[keep][has]]).to(dev) if ds.fw is not None else None
            )  # h15: в обоих слагаемых
            if (
                loss_kind in ('softmax', 'mix') and Feeds.loss_variant != 'null'
            ):  # G2 считается ниже по всем лентам батча
                if Feeds.loss_variant == 'rcr':
                    lv = rcr_loss(hl.float(), yt, hm, Feeds.rcr_alpha)
                elif Feeds.loss_variant == 'smooth':
                    lv = smooth_softmax_loss(hl.float(), yt, hm, Feeds.smooth_eps)
                else:
                    lv = -(torch.log_softmax(hl, 1) * (yt / yt.sum(1, keepdim=True))).sum(1)
                loss = (lv * fw).sum() / fw.sum().clamp_min(1e-6) if fw is not None else lv.mean()
            if loss_kind in ('lambda', 'mix'):
                if fw is not None:
                    loss = loss + (
                        lambda_loss(hl.float(), yt.float(), hm, per_feed=True) * fw
                    ).sum() / fw.sum().clamp_min(1e-6)
                elif Kh > 1:  # h18 TabM: куски с checkpoint
                    loss = loss + lambda_rows_ckpt(hl.float(), yt.float(), hm, -(-len(hl) // Kh)).mean()
                else:
                    loss = loss + lambda_loss(hl.float(), yt.float(), hm)
            if loss_kind == 'listmle':
                loss = listmle_loss(hl.float(), yt.float(), hm)
            if Feeds.cat_lam > 0:  # h20: + λ · тот же лосс внутри каждой (лента, категория) с кликом и ≥ 2 товарами
                assert Kh == 1 and fw is None, 'h20: лосс внутри категории — без TabM и весов лент'
                ct = torch.from_numpy(c if has.all() else c[has]).to(dev)
                cl = 0.0
                if loss_kind in ('softmax', 'mix') and Feeds.cat_kind in ('both', 'softmax'):
                    cl = cat_softmax_loss(hl.float(), yt.float(), hm, ct)
                if loss_kind in ('lambda', 'mix') and Feeds.cat_kind in ('both', 'lambda'):
                    cl = cl + lambda_loss(hl.float(), yt.float(), hm, c=ct)
                loss = loss + Feeds.cat_lam * cl
        if Feeds.loss_variant == 'null' and loss_kind in (
            'softmax',
            'mix',
        ):  # G2: все ленты батча, у пустых цель — нулевой кандидат
            assert Kh == 1 and ds.fw is None and hasattr(net, 'null_b'), (
                'G2: без TabM/весов лент; net.null_b регистрирует x2ft'
            )
            loss = loss + null_softmax_loss(logit, torch.from_numpy(y).to(dev), net.null_b, Feeds.null_w)
        if (
            ssl is not None and Feeds.ssl_lam > 0
        ):  # h21: + λ_ssl · восстановление X на лентах без меток (отложенный фолд / test / поздние)
            lu = ssl_recon_loss(net, ssl, dev)
            if lu is not None:
                loss = loss + Feeds.ssl_lam * lu
                ssl['tot'] += float(lu)
                ssl['k'] += 1
        if use_soft:  # дистилляция: CE к распределению учителя внутри ленты
            st = torch.from_numpy(np.where(mask, ds.soft[rows], 0).astype(np.float32)).to(dev)
            loss = (
                loss
                + Feeds.kd
                * -(torch.log_softmax(logit.float(), 1) * (st / st.sum(1, keepdim=True).clamp_min(1e-9))).sum(1).mean()
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if ema is not None:
            ema.update_parameters(net)
        if sched is not None:
            sched.step()
        tot += loss.item()
        k += 1
        if Feeds.log_steps and k % Feeds.log_steps == 0:
            print(
                json.dumps(
                    {
                        'step': k,
                        'loss': round(loss.item(), 4),
                        'avg': round(tot / k, 4),
                        'finite': bool(math.isfinite(loss.item())),
                    }
                ),
                flush=True,
            )
    return tot / max(k, 1)


def _attach_gam(net, va, K, dev):
    """Кусочно-линейная поправка логита по каждому числовому признаку, поданному в сеть (неделя 5 курса DeepRecSys, ДЗ3 PiecewiseLinearEncoder):
    g_f(уровень) = PLE_K(уровень)·w_f, считается таблицей [признак, 255 уровней int8] и берётся gather'ом (слайд 46: lookup вместо умножения).
    Узлы — квантили кодов val ∪ test (без меток), без экстраполяции за крайние узлы. Строки с NaN признака (код 0 + флаг) поправку не получают."""
    import torch

    meta = json.loads((D / 'meta.json').read_text())
    cols, nanc = meta['cols'], meta['nan_cols']
    names = cols + [f'nan_{c}' for c in nanc]
    keep = Feeds.keep if Feeds.keep is not None else np.arange(len(names))
    at = {int(k): i for i, k in enumerate(keep)}  # столбец X → позиция во входе сети
    num = [j for j in range(len(cols)) if j in at]
    xpos = [at[j] for j in num]
    npos = [at.get(len(cols) + nanc.index(cols[j]), -1) if cols[j] in nanc else -1 for j in num]
    te = np.load(D / 'test_X.npy', mmap_mode='r')
    rs = np.random.default_rng(0)
    smp = np.concatenate(
        [
            np.asarray(va.X[np.sort(rs.choice(len(va.X), min(len(va.X), 600_000), replace=False))]),
            np.asarray(te[np.sort(rs.choice(len(te), min(len(te), 600_000), replace=False))]),
        ]
    )
    lv = np.arange(-127, 128, dtype=np.float32)
    tab = np.zeros((len(num), 255, K), np.float32)
    for t_, j in enumerate(num):
        v = smp[:, j].astype(np.float32)
        if cols[j] in nanc:
            v = v[smp[:, len(cols) + nanc.index(cols[j])] == 0]
        e = np.unique(np.quantile(v, np.linspace(0, 1, K + 1))) if len(v) else np.array([0.0, 1.0])
        for b in range(len(e) - 1):
            tab[t_, :, b] = np.clip((lv - e[b]) / max(e[b + 1] - e[b], 1e-6), 0, 1)
    T = torch.from_numpy(tab).to(dev)
    xp = torch.tensor(xpos, device=dev)
    offs = torch.arange(len(num), device=dev) * 255
    has_n = torch.tensor([p >= 0 for p in npos], device=dev)
    npp = torch.tensor([max(p, 0) for p in npos], device=dev)
    net.gam_w = torch.nn.Parameter(torch.zeros(len(num), K, device=dev))
    base_fwd = net.forward

    def fwd(x, c, mask, hb=None):
        lt = (T * net.gam_w[:, None, :]).sum(-1).flatten()
        xi = (x[..., xp] * 32).round().long().clamp(-127, 127) + 127 + offs
        g = lt[xi] * (1 - ((x[..., npp] != 0) & has_n).float())
        return base_fwd(x, c, mask, hb) + g.sum(-1)

    net.forward = fwd
    print(json.dumps({'gam': K, 'features': len(num), 'params': int(len(num) * K)}), flush=True)


@main.command()
@click.option(
    '--run', type=click.Path(path_type=Path), required=True, help='каталог базовой сети (model.pt, args.json)'
)
@click.option(
    '--fold',
    type=int,
    default=-1,
    help='OOF: учим на фолдах val ≠ fold, предсказываем fold; −1 — весь val, предсказываем test',
)
@click.option('--epochs', type=int, default=3)
@click.option('--lr', type=float, default=1e-4)
@click.option('--budget', type=int, default=24000)
@click.option('--tag', default='ft')
@click.option(
    '--pseudo',
    default='',
    help='псевдоразметка смесью <name> (out/valfinal/oof_blend_<name>.npy, submissions/<name>.parquet): '
    'к размеченным лентам val добавляются ленты с мягкими метками — фолд k val (OOF смеси) для оценки, test для сабмита',
)
@click.option('--pseudo-temp', type=float, default=8.0, help='мягкая метка = exp(temp × ранг смеси в ленте 0..1)')
@click.option(
    '--seed',
    'ft_seed',
    type=int,
    default=0,
    help='seed дообучения (порядок батчей, dropout) — для усреднения нескольких дообучений',
)
@click.option(
    '--reseed',
    is_flag=True,
    help='torch.manual_seed после сборки сети (иначе поток dropout зависит от того, сколько RNG съела make_net)',
)
@click.option(
    '--gam',
    type=int,
    default=0,
    help='K > 0: поправка логита Σ_f g_f(уровень f), g_f кусочно-линейная по K узлам (нулевой старт)',
)
@click.option('--gam-mult', type=float, default=10.0, help='lr весов GAM = lr × gam-mult')
@click.option(
    '--head-mult',
    type=float,
    default=1.0,
    help='lr головы (out, skip, cross_out) = lr × head-mult — контроль для --gam',
)
@click.option('--save-ft', is_flag=True, help='сохранить веса после дообучения: <tag>/ft_fold<k>.pt')
@click.option('--ckpt', default='model.pt', help='h15: чекпоинт базовой сети (model_e4.pt — снапшот эпохи)')
@click.option('--nohist-infer', is_flag=True, help='h15: дообучение и предсказание в режиме без истории')
@click.option(
    '--drop-group-infer',
    default='full',
    help='h15 Р1: режимы предсказания через запятую: full,hist,itstat,iagg,f123 → <tag>/, <tag>_<g>/',
)
@click.option('--ft-group-drop', default='', help='h15 Р1: group-drop только на ft для сети без флагов групп (noflag)')
@click.option(
    '--x2-dir',
    'x2_ft',
    default=None,
    help='h15 Н1: X2 только на дообучении для сети без X2 (расширение входа, нулевой старт)',
)
@click.option('--x2-lr-mult', type=float, default=1.0, help='h15 Н1: lr столбцов X2 = lr × K (своя группа AdamW)')
@click.option(
    '--cat-lam',
    type=float,
    default=0.0,
    help='h20: λ — вес того же лосса внутри (лента, категория) с кликом и ≥ 2 товарами',
)
@click.option(
    '--cat-kind',
    type=click.Choice(['both', 'softmax', 'lambda']),
    default='both',
    help='h20: члены внутри категории (при loss mix)',
)
@click.option(
    '--ssl-lam',
    type=float,
    default=0.0,
    help='h21: λ SSL-lite — восстановление замаскированного X на входах без меток '
    '(фолд ≥ 0: отложенный фолд val; −1: test)',
)
@click.option('--ssl-frac', type=float, default=0.15, help='h21: доля маскируемых строк кандидатов')
def finetune(
    run,
    fold,
    epochs,
    lr,
    budget,
    tag,
    pseudo,
    pseudo_temp,
    ft_seed,
    reseed,
    gam,
    gam_mult,
    head_mult,
    save_ft,
    ckpt,
    nohist_infer,
    drop_group_infer,
    ft_group_drop,
    x2_ft,
    x2_lr_mult,
    cat_lam,
    cat_kind,
    ssl_lam,
    ssl_frac,
):
    """Адаптация сети к val (как refit+ft25 у LightGBM): дообучение с малым lr; фолды лент — как valfinal.py (seed 42, 5 фолдов)."""
    import torch

    dev = torch.device(os.environ.get('SETTF_DEV', 'cuda'))
    _tf32()
    Feeds.cat_lam, Feeds.cat_kind = cat_lam, cat_kind
    Feeds.ssl_lam, Feeds.ssl_frac = ssl_lam, ssl_frac
    a = json.loads((run / 'args.json').read_text())
    global NO_ATTN, TABM
    NO_ATTN = bool(a.get('no_attn', False))
    TABM = int(a.get('tabm', 0) or 0)
    H = a.get('hist', 0)
    Feeds.x2 = a.get('x2', False)
    Feeds.x2_dir = a.get('x2_dir')
    widen = bool(x2_ft) and not Feeds.x2
    if widen:
        Feeds.x2, Feeds.x2_dir = True, x2_ft
    Feeds.nohist = nohist_infer
    Feeds.iid = 'iid' in a.get('hist_parts', '').split(',')
    Feeds.dom = a.get('dom', False)
    va = Feeds('val', bool(H))
    if H:
        Feeds.extra_tokens = 0 if NO_ATTN else 1 + hist_cfg(a.get('hist_parts', ''), H)[0]
        va.E = load_emb_table('val', dev)
    if a.get('drop_prefix'):
        meta = json.loads((D / 'meta.json').read_text())
        names = meta['cols'] + [f'nan_{c}' for c in meta['nan_cols']]
        bad = tuple(a['drop_prefix']) + tuple(f'nan_{x}' for x in a['drop_prefix'])
        Feeds.keep = np.array([i for i, c in enumerate(names) if not c.startswith(bad)])
    if a.get('keep_cols'):
        meta = json.loads((D / 'meta.json').read_text())
        names = meta['cols'] + [f'nan_{c}' for c in meta['nan_cols']]
        kc = set(a['keep_cols'].split(',')) | {f'nan_{c}' for c in a['keep_cols'].split(',')}
        Feeds.keep = np.array([i for i, c in enumerate(names) if c in kc])
    if a.get('no_x'):
        Feeds.keep = np.zeros(0, np.int64)
    setup_groups(a.get('group_drop', ''))
    if not Feeds.gd and ft_group_drop:
        setup_groups(ft_group_drop, noflag=True)
    Feeds._gd_rng = np.random.default_rng(54321 + fold + 1000 * ft_seed)
    modes = [m for m in drop_group_infer.split(',') if m]
    assert all(m == 'full' or m in Feeds.gd for m in modes), (modes, Feeds.gd)
    F_in = (
        (va.X.shape[1] if Feeds.keep is None else len(Feeds.keep))
        + (va.X2.shape[1] if Feeds.x2 else 0)
        + int(Feeds.dom)
        + gd_width()
    )
    global PLE_SPEC
    if 'num16' in a.get('hist_parts', '').split(','):
        sd0 = torch.load(run / 'model.pt', map_location='cpu', weights_only=True)
        PLE_SPEC = {
            'pos': sd0['ple_pos'].tolist(),
            'nan': sd0['ple_nan'].tolist(),
            'cols': [],
            'K': sd0['ple_lo'].shape[1],
        }
    if widen:
        net = load_widened(run, ckpt, F_in, a, H, dev, va, va.X2.shape[1], split=x2_lr_mult != 1.0)
    else:
        net = make_net(
            F_in, a['d'], a['layers'], a['heads'], a['dropout'], H, a.get('hist_parts', 'user,hist,cand')
        ).to(dev)
        net.load_state_dict(torch.load(run / ckpt, map_location=dev, weights_only=True))
    uf = np.unique(va.feed)
    fold_of = dict(zip(uf, np.random.default_rng(42).integers(0, 5, len(uf))))
    fo = np.array([fold_of[x] for x in va.feed])
    tr_idx = np.flatnonzero(fo != fold) if fold >= 0 else np.arange(len(va.feed))
    te_idx = np.flatnonzero(fo == fold) if fold >= 0 else None
    ps = None
    if (
        pseudo
    ):  # ленты без меток с мягкими метками от смеси: фолд k val (OOF смеси не видела меток фолда k) или весь test
        R = Path('.')
        ps = Feeds('val' if fold >= 0 else 'test', bool(H))
        if H:
            ps.E = va.E if fold >= 0 else load_emb_table('test', dev)
        g = np.repeat(np.arange(len(ps.n)), ps.n)
        if fold >= 0:
            sc = np.load(R / 'out/valfinal' / f'oof_blend_{pseudo}.npy')
            assert (np.load(R / 'lgb_oof/corr/val_g.npy') == np.repeat(ps.feed, ps.n)).all(), (
                'порядок строк val у смеси и сети разный'
            )
            p_idx = te_idx
        else:
            sub = pl.read_parquet(R / 'submissions' / f'{pseudo}.parquet')
            assert (sub['feed_id'].to_numpy() == np.repeat(ps.feed, ps.n)).all(), (
                'порядок строк test у смеси и сети разный'
            )
            sc, p_idx = sub['score'].to_numpy(), np.arange(len(ps.n))
        rk = (
            pl.DataFrame({'g': g, 's': sc})
            .select(pl.col('s').rank('average').over('g') / pl.len().over('g'))
            .to_series()
            .to_numpy()
        )
        ps.y = np.exp(pseudo_temp * rk).astype(np.float32)
    if gam:
        _attach_gam(net, va, gam, dev)
    head = {
        id(p)
        for m_ in (getattr(net, 'out', None), getattr(net, 'skip', None), getattr(net, 'cross_out', None))
        if m_ is not None
        for p in m_.parameters()
    }
    groups = [
        {'params': [p for n_, p in net.named_parameters() if n_ != 'gam_w' and id(p) not in head], 'lr': lr},
        {'params': [p for n_, p in net.named_parameters() if id(p) in head], 'lr': lr * head_mult},
    ]
    if gam:
        groups.append({'params': [net.gam_w], 'lr': lr * gam_mult, 'weight_decay': 0.0})
    groups = opt_groups(net, groups, lr, x2_lr_mult)
    if len(groups) and getattr(net, '_x2params', None):
        print(
            json.dumps({'x2_lr': lr * x2_lr_mult, 'x2_params': int(sum(p.numel() for p in net._x2params))}), flush=True
        )
    groups = [g for g in groups if g['params']]  # h18: у TabM нет out/skip — пустую группу головы не передаём
    ssl = None
    if ssl_lam > 0:  # h21: входы без меток — отложенный фолд val (OOF) или test (fold −1); голова с нуля, lr × 10
        Feeds._ssl_rng = np.random.default_rng(777 + fold + 1000 * ft_seed)
        ssl = ssl_attach(net, a['d'], F_in, dev)
        if fold >= 0:
            ssl.update(ds=va, feeds=te_idx)
        else:
            su = Feeds('test', bool(H))
            if H:
                su.E = load_emb_table('test', dev)
            ssl.update(ds=su, feeds=np.arange(len(su.n)))
        ssl['budget'] = budget
        groups.append({'params': list(ssl['head'].parameters()), 'lr': lr * 10})
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(fold + 1 + 1000 * ft_seed)
    if reseed:
        torch.manual_seed(12345 + fold + 1000 * ft_seed)
        torch.cuda.manual_seed_all(12345 + fold + 1000 * ft_seed)
    elif ft_seed:
        torch.manual_seed(ft_seed)
    for ep in range(epochs):
        loss = train_steps(
            net, va, budget, rng, opt, None, dev, feeds=tr_idx, loss_kind=a.get('loss', 'softmax'), ssl=ssl
        )
        r = {'fold': fold, 'epoch': ep + 1, 'loss': round(loss, 4)}
        if ssl is not None:
            r['ssl_recon'] = round(ssl['tot'] / max(ssl['k'], 1), 4)
            ssl['tot'], ssl['k'] = 0.0, 0
        if ps is not None:
            r['pseudo_loss'] = round(
                train_steps(net, ps, budget, rng, opt, None, dev, feeds=p_idx, loss_kind='softmax'), 4
            )
        print(json.dumps(r), flush=True)
    if save_ft:
        (run / tag).mkdir(exist_ok=True)
        torch.save(net.state_dict(), run / tag / f'ft_fold{fold}.pt')
    te = None
    if fold < 0:
        te = ps if ps is not None else (ssl['ds'] if ssl is not None else Feeds('test', bool(H)))
        if H and te.E is None:
            te.E = load_emb_table('test', dev)
    for mode in modes:
        Feeds.gd_mode = None if mode == 'full' else mode
        out = run / (tag if mode == 'full' else f'{tag}_{mode}')
        out.mkdir(exist_ok=True)
        if fold >= 0:
            s = predict(net, va, budget, dev, feeds=te_idx)
            rows = np.concatenate([np.arange(va.off[i], va.off[i + 1]) for i in te_idx])
            np.save(out / f'oof_fold{fold}.npy', np.stack([rows, s[rows]]))
        else:
            np.save(out / 'score_test.npy', predict(net, te, budget, dev))
    Feeds.gd_mode = None
    print('DONE finetune', fold, modes, flush=True)


if __name__ == '__main__':
    main()
