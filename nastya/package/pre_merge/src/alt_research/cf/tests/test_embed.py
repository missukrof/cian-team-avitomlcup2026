import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cf import corpus as C
from cf import embed as EM
from cf.tables import CFTables

N_ITEMS, N_GROUPS = 240, 6


def planted(seed=0, n_users=900):
    rng = np.random.default_rng(seed)
    group = rng.integers(0, N_GROUPS, N_ITEMS + 1)
    members = [np.flatnonzero(group[1:] == g) + 1 for g in range(N_GROUPS)]
    fid, uid, ts, offs, items, typ, src, cat, eidx = [], [], [], [0], [], [], [], [], []
    f = 0
    for u in range(1, n_users + 1):
        g = rng.integers(0, N_GROUPS)
        for k in range(2):
            day = int(rng.integers(C.DAY0, C.LAST_DAY + 1))
            H = int(rng.integers(20, 60))
            it = np.where(rng.random(H) < 0.9, rng.choice(members[g], H), rng.integers(1, N_ITEMS + 1, H))
            fid.append(f)
            uid.append(u)
            ts.append(day * 86400 - C.MSK + int(rng.integers(0, 80000)))
            items.append(it)
            offs.append(offs[-1] + H)
            t = np.where(rng.random(H) < 0.5, 1, rng.integers(2, 11, H))
            typ.append(t)
            src.append(np.where(t == 1, 1, 0))
            cat.append(np.full(H, 3))
            eidx.append(it)
            f += 1
    h = C.Histories(
        np.array(fid, np.int64),
        np.array(uid, np.int64),
        np.array(ts, np.int64),
        C.moscow_day(np.array(ts)),
        np.array(offs, np.int64),
        np.concatenate(items).astype(np.int32),
        np.concatenate(typ).astype(np.uint8),
        np.concatenate(src).astype(np.uint8),
        np.concatenate(eidx).astype(np.int32),
        np.concatenate(cat).astype(np.uint8),
        'train',
    )
    E = torch.from_numpy(rng.integers(-100, 100, (N_ITEMS + 1, 128)).astype(np.int8))
    return h, E, group


def small_cfg(**kw):
    base = dict(
        name='t',
        d=16,
        hidden=32,
        window=4,
        min_count=3,
        batch=256,
        n_unif=128,
        epochs='2,2,2,3',
        subsample=0.0,
        lr_dense=3e-3,
        lr_rows=0.3,
        eval_frac=0.05,
    )
    base.update(kw)
    return EM.Cfg(**base)


@pytest.mark.parametrize('preset', ['dir', 'sym'])
def test_learns_planted_groups(preset):
    h, E, group = planted()
    cfg = small_cfg(**{k: v for k, v in EM.PRESETS[preset].items() if k not in ('batch',)})
    vocab, _ = C.build_vocab(h, cfg.min_count, log=lambda *a: None)
    tr = EM.Trainer(cfg, h, vocab, E, torch.device('cpu'), log=lambda *a: None)
    tr.fit()
    T = tr.tables()
    rows = torch.arange(len(vocab.items))
    items = vocab.items
    U = F.normalize(EM.item_vectors(T, 4, rows, E, torch.from_numpy(items), torch.full((len(items),), 3), 'U'), dim=-1)
    V = F.normalize(EM.item_vectors(T, 4, rows, E, torch.from_numpy(items), torch.full((len(items),), 3), 'V'), dim=-1)
    S = (U @ V.T).numpy()
    g = group[items]
    same = g[:, None] == g[None, :]
    np.fill_diagonal(same, False)
    diff = g[:, None] != g[None, :]
    gap = S[same].mean() - S[diff].mean()
    assert gap > 0.08, f'{preset}: same-group minus other-group cosine {gap:.3f}'


def test_rows_adagrad_sums_duplicates():
    r = EM.Rows(5, 2, torch.device('cpu'), lr=1.0, lam=0.0)
    rows = torch.tensor([1, 1, 3])
    grad = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
    r.step(rows, grad, torch.ones(5, dtype=torch.long))

    assert torch.allclose(r.w[1], torch.tensor([-2 / math.sqrt(2), 0.0]), atol=1e-6)
    assert torch.allclose(r.w[3], torch.tensor([0.0, -2 / math.sqrt(2)]), atol=1e-6)
    assert (r.w[[0, 2, 4]] == 0).all()


def test_prior_shrink_weaker_for_frequent_items():
    r = EM.Rows(2, 1, torch.device('cpu'), lr=0.1, lam=10.0)
    r.w[:] = 1.0
    r.step(torch.tensor([0, 1]), torch.zeros(2, 1), torch.tensor([1, 1000]))
    assert r.w[0, 0] < r.w[1, 0] < 1.0 + 1e-6


def test_tables_vectors_match_trainer_vectors():
    h, E, _ = planted(1, n_users=300)
    cfg = small_cfg(epochs='1,1,1,1')
    vocab, _ = C.build_vocab(h, cfg.min_count, log=lambda *a: None)
    tr = EM.Trainer(cfg, h, vocab, E, torch.device('cpu'), log=lambda *a: None)
    tr.fit()
    T = CFTables.from_state(tr.tables().state())
    ids = torch.from_numpy(vocab.items[:7].astype(np.int64))[None]
    cont, ok = EM.unit_content(E, ids)
    cat = torch.full_like(ids, 3)
    for c in (2, 4):
        out = T.vectors(ids, cont, ok, cat, torch.tensor([c]), 'V')
        ref = EM.item_vectors(T, c, torch.arange(7), E, ids[0], cat[0], 'V') @ T.rot[c]
        assert torch.allclose(out['v'][0], ref, atol=1e-4)

    out = T.vectors(torch.tensor([[0, int(ids[0, 0])]]), cont[:, :2], ok[:, :2], cat[:, :2], torch.tensor([0]), 'V')
    assert not out['ok'].any() and (out['v'] == 0).all()


def test_procrustes_recovers_a_rotation():
    h, E, _ = planted(2, n_users=300)
    cfg = small_cfg(epochs='1,1,1,1')
    vocab, _ = C.build_vocab(h, cfg.min_count, log=lambda *a: None)
    tr = EM.Trainer(cfg, h, vocab, E, torch.device('cpu'), log=lambda *a: None)
    tr.fit()
    T = tr.tables()
    Q, _ = torch.linalg.qr(torch.randn(cfg.d, cfg.d, generator=torch.Generator().manual_seed(0)))

    T.count[2] = T.count[4]
    T.dU[1] = (T.dU[3].float() @ Q).half()
    T.dV[1] = (T.dV[3].float() @ Q).half()
    for p in (T.pU, T.pV):
        p.cat[2], p.W1[2], p.b1[2] = p.cat[4], p.W1[4], p.b1[4]
        p.W2[2], p.b2[2] = p.W2[4] @ Q, p.b2[4] @ Q
    R = EM.procrustes(T, E, tr.v_eidx, tr.v_cat)
    assert torch.allclose(Q @ R[2], torch.eye(cfg.d), atol=2e-2)


def test_tied_roles_share_memory_and_survive_save_load(tmp_path):
    h, E, _ = planted(3, n_users=200)
    cfg = small_cfg(epochs='1,1,1,1', tie=True, objective='sym', targets='all', loss='sgns')
    vocab, _ = C.build_vocab(h, cfg.min_count, log=lambda *a: None)
    tr = EM.Trainer(cfg, h, vocab, E, torch.device('cpu'), log=lambda *a: None)
    tr.fit()
    T = tr.tables()
    assert T.tied and T.pV is T.pU
    torch.save(T.state(), tmp_path / 't.pt')
    T2 = CFTables.from_state(torch.load(tmp_path / 't.pt', weights_only=False))
    assert T2.tied and T2.pV is T2.pU and torch.equal(T2.dU, T.dU)
