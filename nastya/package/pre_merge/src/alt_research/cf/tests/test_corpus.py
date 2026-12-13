import numpy as np
import torch

from cf import corpus as C
from ln import cluster as CL


def _hist(world):
    return C.Histories.load(world['store'], world['tags'].split(','))


def test_corpora_match_ln():
    assert C.CORPORA == CL.CORPORA


def test_load_alignment(world):
    h = _hist(world)
    n = 0
    for t in world['tags'].split(','):
        z = np.load(world['store'] / t / 'hist.npz')
        n += len(z['typ'])
    assert len(h.item) == len(h.typ) == len(h.src) == len(h.eidx) == n == h.h_off[-1]
    assert (np.diff(h.h_off) >= 0).all() and h.nf == len(h.h_off) - 1


def test_corpus_feeds_equal_ln_rule(world):
    h = _hist(world)
    for cut in C.CORPORA.values():
        a = C.corpus_feeds(h.user_id, h.ts, h.day, cut)
        b = CL.corpus_feeds(h.user_id, h.ts, h.day, cut)
        assert np.array_equal(a, b)


def test_no_row_reads_a_snapshot_of_its_own_day_or_later(world):
    h = _hist(world)
    members = {c: C.corpus_feeds(h.user_id, h.ts, h.day, cut) for c, cut in C.CORPORA.items()}
    day = torch.from_numpy(h.day)
    for coin in (True, False):
        cid = CL.corpus_of_day(day, torch.full_like(day, coin, dtype=torch.bool)).numpy()
        for c in (1, 2, 3):
            rows = np.flatnonzero(cid == c)
            if len(rows) and len(members[c]):
                assert h.day[members[c]].max() < h.day[rows].min()


def test_latest_snapshot_per_named_user(world):
    h = _hist(world)
    f = C.corpus_feeds(h.user_id, h.ts, h.day, C.CORPORA[4])
    named = f[h.user_id[f] != 0]
    assert len(np.unique(h.user_id[named])) == len(named)
    for i in named[:50]:
        same = np.flatnonzero((h.user_id == h.user_id[i]) & (h.day <= C.CORPORA[4]))
        assert h.ts[i] == h.ts[same].max()


def test_vocab_counts(world):
    h = _hist(world)
    v, info = C.build_vocab(h, min_count=3, log=lambda *a: None)
    pos, _ = C.sequences(h, C.corpus_feeds(h.user_id, h.ts, h.day, C.CORPORA[4]))
    it = h.item[pos]
    u, k = np.unique(it[it > 0], return_counts=True)
    union = set()
    for c, cut in C.CORPORA.items():
        pc, _ = C.sequences(h, C.corpus_feeds(h.user_id, h.ts, h.day, cut))
        ic = h.item[pc]
        uc, kc = np.unique(ic[ic > 0], return_counts=True)
        union |= set(uc[kc >= 3].tolist())
        row, ok = v.index(uc)
        assert np.array_equal(v.count[c][row[ok]], kc[ok])
    assert set(v.items.tolist()) == union
    assert set(u[k >= 3].tolist()) <= set(v.items.tolist())
    assert (v.count[0] == 0).all()

    rows, ok = v.index(np.array([u[k >= 3][0], -5]))
    assert ok.tolist() == [True, False]


def test_item_content_rows(world):
    h = _hist(world)
    v, _ = C.build_vocab(h, min_count=1, log=lambda *a: None)
    r = C.item_content_rows(h, v)
    for j in np.flatnonzero(r >= 0)[:30]:
        ev = np.flatnonzero((h.item == v.items[j]) & (h.eidx >= 0))
        assert r[j] in set(h.eidx[ev].tolist())
