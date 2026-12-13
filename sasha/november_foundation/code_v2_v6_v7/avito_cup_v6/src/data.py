"""Данные на устройстве и сборка батчей (общая для нейросетей и расчёта признаков)."""

import os, numpy as np, torch
from lib import load, emb_table, N_EMB, DATA


class Part:
    """Часть датасета (train/val/test) целиком в тензорах на устройстве.
    lo, hi — диапазон лент (в порядке файлов; файлы — случайные выборки по времени)."""

    def __init__(s, name, dev, lo=0, hi=None, half=False, items=True, pop=0):
        d = load(name)
        n_all = len(d['feed_id'])
        hi = n_all if hi is None else min(hi, n_all)
        s.name, s.n, s.dev = name, hi - lo, dev
        ca, cb = int(d['c_off'][lo]), int(d['c_off'][hi])
        ha, hb = int(d['h_off'][lo]), int(d['h_off'][hi])
        s.nc, s.nh = cb - ca, hb - ha
        t = lambda x, dt=None: (
            torch.from_numpy(np.ascontiguousarray(x)).to(dev)
            if dt is None
            else torch.from_numpy(np.ascontiguousarray(x).astype(dt)).to(dev)
        )
        s.c_len = t(d['c_len'][lo:hi]).long()
        s.h_len = t(d['h_len'][lo:hi]).long()
        s.c_off = torch.cumsum(s.c_len, 0) - s.c_len
        s.h_off = torch.cumsum(s.h_len, 0) - s.h_len
        s.ts = t(d['ts'][lo:hi]).long()
        s.user_id = t(d['user_id'][lo:hi])
        s.feed_id = np.asarray(d['feed_id'][lo:hi])
        s.uemb = t(d['uemb'][lo:hi])
        # индексы эмбеддингов — всегда копия: compact_emb переписывает их на месте, а на процессоре t() отдаёт вид на файл только для чтения (segfault 14.11)
        s.c_eidx = torch.from_numpy(np.array(d['c_eidx'][ca:cb])).to(dev)
        s.c_item = t(d['c_item'][ca:cb]) if items else None
        s.c_cat = t(d['c_cat'][ca:cb], np.uint8)
        s.c_f = t(d['c_f'][ca:cb], np.float16 if half else np.float32)
        s.c_y = t(d['c_y'][ca:cb], np.uint8) if 'c_y' in d else None
        s.c_pos = t(d['c_pos'][ca:cb]) if 'c_pos' in d else None
        s.h_eidx = torch.from_numpy(np.array(d['h_eidx'][ha:hb])).to(dev)
        s.h_item = t(d['h_item'][ha:hb]) if items else None
        s.h_cat = t(d['h_cat'][ha:hb], np.uint8)
        s.h_et = t(d['h_et'][ha:hb], np.uint8)
        s.h_es = t(d['h_es'][ha:hb], np.uint8)
        s.c_pop = s.c_pop2 = None
        if pop:  # межленточные признаки (pop.py): 6 счётчиков [+ 8 признаков совместной встречаемости]
            POP = os.environ.get('CUP3_POP', './tmp/cup3/pop')

            def ld(suf):
                a = np.load(f'{POP}/{name}_cnt{suf}.npy', mmap_mode='r')[ca:cb]
                if pop > 6:
                    a = np.concatenate([a, np.load(f'{POP}/{name}_cv{suf}.npy', mmap_mode='r')[ca:cb]], 1)
                return torch.from_numpy(np.ascontiguousarray(a)).to(dev)

            if name == 'train' or os.path.exists(f'{POP}/{name}_cnt.npy'):
                s.c_pop = ld('')
            else:
                s.c_pop, s.c_pop2 = ld('A'), ld('B')
        s.c_off_np = s.c_off.cpu().numpy()
        s.c_len_np = s.c_len.cpu().numpy()

    def y_np(s):
        return s.c_y.cpu().numpy()

    def off_np(s):
        return np.concatenate([s.c_off_np, [s.nc]])


def load_emb(dev, in_ram=True):
    E = emb_table()
    if dev == 'cpu' and not in_ram:
        return torch.from_numpy(E)  # memmap, страницы подтягиваются по обращению
    out = torch.empty((N_EMB, 128), dtype=torch.int8, device=dev)
    step = 4_000_000
    for i in range(0, N_EMB, step):
        out[i : i + step] = torch.from_numpy(np.ascontiguousarray(E[i : i + step])).to(dev)
    return out


def make_batch(P, E, idx, hcap=256, pop_alt=False):
    """idx — LongTensor номеров лент. Возвращает словарь тензоров с паддингом.
    c*: (B,M,..) кандидаты, h*: (B,H,..) история (от новых к старым), маски cm, hm."""
    dev = idx.device
    cl = P.c_len[idx]
    M = int(cl.max())
    ar = torch.arange(M, device=dev)
    cm = ar[None] < cl[:, None]
    cp = torch.where(cm, P.c_off[idx][:, None] + ar[None], 0)
    ce = P.c_eidx[cp].long()
    cok = (ce >= 0) & cm
    cx = E[ce.clamp(min=0)].float() * cok[..., None]
    hl = P.h_len[idx].clamp(max=hcap)
    H = max(int(hl.max()), 1)
    ah = torch.arange(H, device=dev)
    hm = ah[None] < hl[:, None]
    hp = torch.where(hm, P.h_off[idx][:, None] + ah[None], 0)
    he = P.h_eidx[hp].long()
    hok = (he >= 0) & hm
    hx = E[he.clamp(min=0)].float() * hok[..., None]
    b = dict(
        cm=cm,
        cp=cp,
        cx=cx,
        cok=cok,
        ccat=P.c_cat[cp].long() * cm,
        cf=P.c_f[cp].float(),
        hm=hm,
        hx=hx,
        hok=hok,
        hcat=P.h_cat[hp].long() * hm,
        het=P.h_et[hp].long() * hm,
        hes=P.h_es[hp].long() * hm,
        ue=P.uemb[idx].float(),
        cl=cl,
        hl=hl,
        ts=P.ts[idx],
    )
    if P.c_item is not None:
        b['citem'] = P.c_item[cp]
        b['hitem'] = P.h_item[hp]
    if P.c_y is not None:
        b['y'] = P.c_y[cp].float() * cm
    if P.c_pos is not None:
        b['pos'] = P.c_pos[cp].long()
    if getattr(P, 'c_soft', None) is not None:
        b['soft'] = P.c_soft[cp]
        b['tru'] = P.f_true[idx]
    if P.c_pop is not None:
        b['pop'] = (P.c_pop2 if (pop_alt and P.c_pop2 is not None) else P.c_pop)[cp].float() * cm[..., None]
    return b


def bucket_batches(P, feeds, bs, shuffle, gen=None, pool=64, tok_budget=None):
    """Батчи лент со схожими длинами (меньше паддинга). feeds — LongTensor (cpu) номеров лент.
    tok_budget: если задан, размер батча режется так, чтобы B*(Mmax+Hmax) <= tok_budget."""
    feeds = feeds.cpu()
    if shuffle:
        feeds = feeds[torch.randperm(len(feeds), generator=gen)]
    cl, hl = P.c_len.cpu(), P.h_len.cpu()
    out = []
    step = bs * pool if shuffle else len(feeds)
    for i in range(0, len(feeds), step):
        ch = feeds[i : i + step]
        key = cl[ch] * 1000 + hl[ch]
        ch = ch[torch.argsort(key)]
        j = 0
        while j < len(ch):
            k = min(j + bs, len(ch))
            if tok_budget is not None:
                # длины отсортированы по M; режем, пока не влезем в бюджет
                while k - j > 8:
                    m = int(cl[ch[j:k]].max())
                    h = int(hl[ch[j:k]].max())
                    if (k - j) * (m + h) <= tok_budget:
                        break
                    k = j + max(8, int((k - j) * 0.8))
            out.append(ch[j:k])
            j = k
    if shuffle:
        perm = torch.randperm(len(out), generator=gen)
        out = [out[i] for i in perm]
    return out
