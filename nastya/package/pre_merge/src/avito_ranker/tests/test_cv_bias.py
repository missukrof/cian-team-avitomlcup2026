import json

import numpy as np
import polars as pl
import pytest
import torch
from click.testing import CliRunner

from avito_ranker.extras.covis import (
    PAIR_SCHEMA,
    build_groups,
    build_pairs,
    build_train_pairs,
    hist_window,
    snapshots,
    target_parts,
    train_meta,
)
from avito_ranker.nn.attn_bias import CHANNELS, attach_cv_bias, build_csr, cvb_path, load_cvb, save_cvb
from avito_ranker.nn.distill import store_fingerprint
from avito_ranker.nn.histories import _right_align
from avito_ranker.nn.ranker import (
    FeedBatcher,
    HistoryFeedRanker,
    load_ranker_checkpoint,
    ranker_from_hparams,
    train_ranker,
)
from tests.test_covis import SCHEMA, _ts
from tests.test_nn_ranker import _toy_store
from tests.test_nn_stage_b import _toy_hist
from tests.test_numeric import _cli_setup

EMB = 'history__item_id__embedding_idx'
SCHEMA_V = {**SCHEMA, EMB: pl.List(pl.Int64)}
C = len(CHANNELS)


def _with_emb(rows):
    return [(*r, [a + 1000 for a in r[4]]) for r in rows]


def _write_v(path, rows):
    pl.DataFrame(_with_emb(rows), schema=SCHEMA_V, orient='row').write_parquet(path)
    return path


def test_hist_window_columns_are_the_history_store_columns():
    rng = np.random.default_rng(0)
    rows = []
    for k in range(30):
        n = int(rng.integers(0, 12))
        h = rng.integers(0, 9, n).tolist()
        rows.append((k, 1, 0, [1], h, [1] * n))
    imp = pl.DataFrame(_with_emb(rows), schema=SCHEMA_V, orient='row')
    for L in (1, 5, 8, 20):
        win = hist_window(imp, L)
        store_cols = _right_align(imp[EMB], L, np.int64, -1)
        for f, a, col in win.iter_rows():
            assert store_cols[f, col] == a + 1000
        n_win = win.group_by('feed_id').len()
        want = {k: min(len(h), L) for k, _, _, _, h, _ in rows if h}
        assert dict(n_win.iter_rows()) == want
    bad = imp.with_columns(pl.col(EMB).list.head(1))
    with pytest.raises(ValueError, match='different lengths'):
        hist_window(bad.filter(pl.col('history__item_id').list.len() > 1), 4)


def _brute_pairs(train_hist, keep_ids, targets, L, window=50):
    c = {}
    for fid, items in train_hist:
        if fid not in keep_ids:
            continue
        for i, b in enumerate(items):
            for j, a in enumerate(items):
                d = j - i
                if d == 0 or abs(d) > window or a == b:
                    continue
                v = c.setdefault((a, b), [0, 0, 0, 0])
                v[0] += 1
                v[1] += abs(d) <= 20
                v[2] += abs(d) <= 5
                v[3] += 0 < d <= 20
    want = {}
    for fid, cands, hist in targets:
        for b in set(cands):
            for j, a in enumerate(hist[:L]):
                v = c.get((a, b))
                if v:
                    want[(fid, b, L - 1 - j)] = tuple(v)
    return want


def _random_world(tmp_path, seed=3):
    rng = np.random.default_rng(seed)
    rows, train_hist = [], []
    for k in range(60):
        n = int(rng.integers(0, 70))
        items = rng.integers(0, 25, n).tolist()
        rows.append((k, int(rng.integers(1, 30)), _ts(20702 + k % 10), [0], items, rng.integers(1, 4, n).tolist()))
        train_hist.append((k, items))
    files = [_write_v(tmp_path / f't{p}.parquet', rows[p::3]) for p in range(3)]
    target = []
    for k in range(8):
        n = int(rng.integers(0, 15))
        target.append(
            (
                1000 + k,
                0,
                _ts(20718),
                rng.integers(0, 25, 6).tolist(),
                rng.integers(0, 25, n).tolist(),
                rng.integers(1, 4, n).tolist(),
            )
        )
    imp = pl.DataFrame(_with_emb(target), schema=SCHEMA_V, orient='row')
    return files, train_hist, target, imp


@pytest.mark.parametrize('L', [4, 10])
def test_build_pairs_equals_the_brute_force_count(tmp_path, L):
    files, train_hist, target, imp = _random_world(tmp_path)
    keep = snapshots(train_meta(files), 20716)
    g = {**target_parts(imp), 'keep': keep, 'win': hist_window(imp, L)}
    g_win = {**g, 'A': g['win'].select(pl.col('a').alias('item_id')).unique()}
    want = _brute_pairs(train_hist, set(keep['feed_id'].to_list()), [(f, it, h) for f, _, _, it, h, _ in target], L)
    assert want, 'the toy world must have links'
    for grp in (g, g_win):
        for passes in (1, 3):
            got = build_pairs([grp], files, passes=passes, step=2, log=lambda *_: None)[0]
            assert got.schema == pl.Schema(PAIR_SCHEMA)
            assert {(r[0], r[1], r[2]): tuple(r[3:]) for r in got.iter_rows()} == want
    with pytest.raises(ValueError, match='win'):
        build_pairs([target_parts(imp) | {'keep': keep}], files, log=lambda *_: None)


def test_pairs_over_the_whole_history_aggregate_to_the_cv_block(tmp_path):
    files, _, _, imp = _random_world(tmp_path, seed=5)
    keep = snapshots(train_meta(files), 20716)
    L = 300
    g = {**target_parts(imp), 'keep': keep, 'win': hist_window(imp, L)}
    block = build_groups([g], files, passes=2, step=2, log=lambda *_: None)[0]
    pairs = build_pairs([g], files, passes=2, step=2, log=lambda *_: None)[0]
    per_a = (
        pairs.join(g['win'], on=['feed_id', 'col'])
        .group_by('feed_id', 'item_id', 'a')
        .agg(pl.col('c50', 'c20', 'c5', 'c20f').first())
    )
    agg = per_a.group_by('feed_id', 'item_id').agg(
        pl.len().alias('n50'),
        (pl.col('c20') > 0).sum().alias('n20'),
        (pl.col('c5') > 0).sum().alias('n5'),
        (pl.col('c20f') > 0).sum().alias('n20f'),
    )
    j = block.join(agg, on=['feed_id', 'item_id'], how='left').fill_null(0)
    for c in ('n50', 'n20', 'n5', 'n20f'):
        assert (j[c].cast(pl.Float64) == j[f'{c}_right'].cast(pl.Float64)).all(), c
    assert (block['n50'] > 0).any()


def test_build_train_pairs_use_only_other_peoples_snapshots_before_the_cutoff(tmp_path):
    a, b, c, d, e, z = 1, 2, 3, 4, 5, 6
    rows = [
        (100, 50, _ts(20715), [b, c, d, e], [a], [1]),
        (101, 51, _ts(20715), [b], [a], [1]),
        (110, 60, _ts(20705), [z], [a, b], [1, 1]),
        (111, 61, _ts(20712), [z], [a, e, b], [1, 1, 1]),
        (112, 50, _ts(20703), [z], [a, c], [1, 1]),
        (113, 62, _ts(20704), [z], [a, d], [1, 1]),
        (114, 62, _ts(20711), [z], [z, z], [1, 1]),
        (115, 51, _ts(20702), [z], [a, e], [1, 1]),
        (120, 70, _ts(20706), [b, c], [a], [1]),
    ]
    f = _write_v(tmp_path / 't.parquet', rows)
    keys = pl.DataFrame({'feed_id': [100, 100, 100, 100, 101, 120, 120], 'item_id': [b, c, d, e, b, b, c]})
    pairs, days = build_train_pairs(keys, [f], days=[20715], lag=5, max_len=4, passes=2, log=lambda *_: None)
    got = {(r['feed_id'], r['item_id'], r['col']): r['c50'] for r in pairs.iter_rows(named=True)}
    assert days == [20715]
    assert got == {(100, b, 3): 1, (100, d, 3): 1, (101, b, 3): 1}
    with pytest.raises(ValueError, match='lag'):
        build_train_pairs(keys, [f], days=[20715], lag=0, max_len=4)


def _store_keys(store):
    return np.repeat(store.feed_id, np.diff(store.offsets)), store.item_id


def _random_pairs(store, L, seed, share=0.4):
    rng = np.random.default_rng(seed)
    fid, iid = _store_keys(store)
    recs = []
    for r in np.flatnonzero(rng.random(len(iid)) < share):
        for col in rng.choice(L, size=int(rng.integers(1, min(3, L) + 1)), replace=False):
            recs.append((int(fid[r]), int(iid[r]), int(col), *map(int, rng.integers(1, 60, 4))))
    return pl.DataFrame(recs, schema=PAIR_SCHEMA, orient='row')


def test_build_csr_gathers_the_pairs_of_each_row_and_refuses_bad_input(tmp_path):
    store = _toy_store(40, seed=1)
    L = 6
    pairs = _random_pairs(store, L, seed=2)
    cvb, info = build_csr(pairs, store.feed_id, store.offsets, store.item_id, L)
    assert info['entries'] == pairs.height and cvb.n_rows == len(store.target) and cvb.n_channels == C
    fid, iid = _store_keys(store)
    rows = np.array([5, 0, 5, len(iid) - 1, 17])
    k, col, val = cvb.gather(rows)
    for r_i, r in enumerate(rows):
        want = pairs.filter((pl.col('feed_id') == fid[r]) & (pl.col('item_id') == iid[r])).sort('col')
        sel = k == r_i
        assert col[sel].tolist() == want['col'].to_list()
        np.testing.assert_allclose(
            val[sel],
            np.column_stack(
                [np.ones(want.height)] + [np.log1p(want[c].to_numpy()) for c in ('c50', 'c20', 'c5', 'c20f')]
            ),
            rtol=2e-3,
        )
    fp = store_fingerprint(store.feed_id, store.offsets, store.item_id)
    save_cvb(tmp_path / 'cvb_x.npz', cvb, fp, {'split': 'x'})
    back = load_cvb(tmp_path / 'cvb_x.npz', fp, len(store.target))
    assert np.array_equal(back.row_ptr, cvb.row_ptr) and np.array_equal(back.col, cvb.col) and back.max_len == L
    with pytest.raises(ValueError, match='another store'):
        load_cvb(tmp_path / 'cvb_x.npz', '0' * 40)
    stray = pl.concat([pairs, pl.DataFrame([(123456789, 1, 0, 1, 1, 1, 1)], schema=PAIR_SCHEMA, orient='row')])
    with pytest.raises(ValueError, match='no store row'):
        build_csr(stray, store.feed_id, store.offsets, store.item_id, L)
    assert (
        build_csr(stray, store.feed_id, store.offsets, store.item_id, L, allow_unmatched=True)[1]['unmatched_pairs']
        == 1
    )
    with pytest.raises(ValueError, match='repeated'):
        build_csr(pl.concat([pairs, pairs.head(1)]), store.feed_id, store.offsets, store.item_id, L)
    with pytest.raises(ValueError, match='window columns'):
        build_csr(pairs, store.feed_id, store.offsets, store.item_id, L - 3 if pairs['col'].max() >= L - 3 else 1)


def test_store_with_bias_is_not_saved_or_subset(tmp_path):
    store = _toy_store(10, seed=0)
    store.cvb = build_csr(_random_pairs(store, 4, 1), store.feed_id, store.offsets, store.item_id, 4)[0]
    with pytest.raises(ValueError, match='attention bias'):
        store.save(tmp_path / 's.npz')
    with pytest.raises(ValueError, match='attention bias'):
        store.subset(store.feed_id[:3])


def _batch(B=3, Lc=4, Lh=6, n_num=2, seed=0, with_cvb=True):
    g = torch.Generator().manual_seed(seed)
    valid = torch.ones(B, Lc, dtype=torch.bool)
    valid[1, -1] = False
    h_valid = torch.ones(B, Lh, dtype=torch.bool)
    h_valid[2, :2] = False
    h_valid[0, 0] = False
    b = {
        'x': torch.rand(B, Lc, n_num, generator=g),
        'pos_rel': torch.rand(B, Lc, generator=g),
        'cat': torch.randint(0, 10, (B, Lc), generator=g),
        'item_e': torch.nn.functional.normalize(torch.randn(B, Lc, 128, generator=g), dim=-1),
        'user_e': torch.nn.functional.normalize(torch.randn(B, 128, generator=g), dim=-1),
        'valid': valid,
        'h_e': torch.nn.functional.normalize(torch.randn(B, Lh, 128, generator=g), dim=-1) * h_valid[..., None],
        'h_type': torch.randint(0, 11, (B, Lh), generator=g),
        'h_source': torch.randint(0, 32, (B, Lh), generator=g),
        'h_cat': torch.randint(0, 128, (B, Lh), generator=g),
        'h_valid': h_valid,
        'm': torch.full((B,), Lc),
    }
    if with_cvb:
        cvb = torch.zeros(B, Lc, Lh, C)
        cvb[0, 1, 3] = torch.tensor([1.0, 2.0, 1.5, 0.7, 0.3])
        cvb[0, 2, 5] = torch.tensor([1.0, 0.5, 0.0, 0.0, 0.5])
        b['cvb'] = cvb
    return b


def _pair_of_models(seed=0, **kw):
    torch.manual_seed(seed)
    base = HistoryFeedRanker(2, d=16, hidden=(32,), n_layers=2, n_heads=2, max_hist=6, dropout=0.0, **kw)
    torch.manual_seed(seed)
    biased = HistoryFeedRanker(2, d=16, hidden=(32,), n_layers=2, n_heads=2, max_hist=6, dropout=0.0, cv_bias=C, **kw)
    return base.eval(), biased.eval()


def test_zero_bias_weights_reproduce_the_model_without_the_bias():
    base, biased = _pair_of_models()
    sb, sv = base.state_dict(), biased.state_dict()
    assert set(sv) - set(sb) == {'cvb_w'} and all(torch.equal(sb[k], sv[k]) for k in sb)
    assert torch.count_nonzero(biased.cvb_w) == 0
    b = _batch()
    with torch.no_grad():
        torch.testing.assert_close(biased.score(b), base.score(b), rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="no 'cvb'"):
        biased.score({k: v for k, v in b.items() if k != 'cvb'})
    with pytest.raises(ValueError, match='cvb batch of shape'):
        biased.score({**b, 'cvb': b['cvb'][:, :, :4]})


def test_bias_enters_only_candidate_to_history_logits_and_moves_only_linked_feeds():
    _, m = _pair_of_models()
    with torch.no_grad():
        m.cvb_w.copy_(torch.tensor([[1.0, 0.5, 0.2, 0.1, 0.3], [-0.4, 0.0, 1.0, 0.0, 0.2]]))
    b = _batch()
    B, Lc, Lh, H = 3, 4, 6, 2
    valid = torch.cat([b['h_valid'], b['valid']], 1)
    is_hist = torch.zeros(Lh + Lc, dtype=torch.bool)
    is_hist[:Lh] = True
    allowed = valid[:, None, :] & (~is_hist[None, :, None] | is_hist[None, None, :])
    allowed = allowed | ~valid[:, :, None]
    mask = m.attention_mask(b, allowed, Lh, Lc, torch.float32).reshape(B, H, Lh + Lc, Lh + Lc)
    want = torch.einsum('bqkc,hc->bhqk', b['cvb'], m.cvb_w.detach())
    blocked = ~allowed[:, None].expand(B, H, -1, -1)
    assert torch.isinf(mask[blocked]).all() and (mask[blocked] < 0).all()
    torch.testing.assert_close(
        mask[:, :, Lh:, :Lh].masked_fill(blocked[:, :, Lh:, :Lh], 0), want.masked_fill(blocked[:, :, Lh:, :Lh], 0)
    )
    assert (mask[:, :, :Lh][~blocked[:, :, :Lh]] == 0).all()
    assert (mask[:, :, Lh:, Lh:][~blocked[:, :, Lh:, Lh:]] == 0).all()
    with torch.no_grad():
        moved = m.score(b)
        m.cvb_w.zero_()
        still = m.score(b)
    assert not torch.allclose(moved[0], still[0])
    torch.testing.assert_close(moved[1:], still[1:], rtol=0, atol=0)


def test_gradient_reaches_the_bias_weights_under_training():
    _, m = _pair_of_models()
    m.train()
    b = _batch()
    s = m.score(b)
    (s[0, 1] - s[0, 0]).backward()
    assert m.cvb_w.grad is not None and torch.count_nonzero(m.cvb_w.grad) > 0
    assert torch.isfinite(m.cvb_w.grad).all()


def test_bias_mask_works_under_bf16_autocast():
    _, m = _pair_of_models()
    with torch.no_grad():
        m.cvb_w.fill_(0.3)
    b = _batch()
    with torch.no_grad(), torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        s16 = m.score(b)
    with torch.no_grad():
        s32 = m.score(b)
    assert torch.isfinite(s16).all() and torch.allclose(s16.float(), s32, atol=0.1)


def _attached(store, L, seed):
    store.cvb = build_csr(_random_pairs(store, L, seed), store.feed_id, store.offsets, store.item_id, L)[0]
    return store


def test_batcher_scatters_the_entries_of_its_rows():
    store = _attached(_toy_store(30, seed=4), 6, seed=5)
    hist = _toy_hist(store, L=6)
    bat = FeedBatcher(store, torch.device('cpu'), hist, cv_bias=True)
    feeds = np.array([3, 0, 7, 12])
    t = bat.batch(feeds)
    assert t['cvb'].shape == (4, int(np.diff(store.offsets)[feeds].max()), 6, C)
    dense = np.zeros(tuple(t['cvb'].shape), np.float32)
    for bi, g in enumerate(feeds):
        for li, r in enumerate(range(store.offsets[g], store.offsets[g + 1])):
            for e in range(store.cvb.row_ptr[r], store.cvb.row_ptr[r + 1]):
                dense[bi, li, store.cvb.col[e]] = store.cvb.val[e]
    np.testing.assert_array_equal(t['cvb'].numpy(), dense)
    assert 'cvb' not in FeedBatcher(store, torch.device('cpu'), hist).batch(feeds)
    with pytest.raises(ValueError, match='history store'):
        FeedBatcher(store, torch.device('cpu'), None, cv_bias=True)
    with pytest.raises(ValueError, match='no attached'):
        FeedBatcher(_toy_store(30, seed=4), torch.device('cpu'), hist, cv_bias=True)
    with pytest.raises(ValueError, match='window'):
        FeedBatcher(store, torch.device('cpu'), _toy_hist(store, L=8), cv_bias=True)


def test_train_ranker_learns_the_bias_weights_and_checks_its_stores():
    train, val = _attached(_toy_store(64, seed=6), 6, 7), _attached(_toy_store(32, seed=8), 6, 9)
    ht, hv = _toy_hist(train, L=6), _toy_hist(val, L=6)
    es = np.arange(8)
    kw = dict(
        d=16,
        n_layers=1,
        n_heads=2,
        epochs=1,
        batch_feeds=16,
        eval_every=2,
        device='cpu',
        seed=0,
        hist_train=ht,
        hist_val=hv,
        position={'pos_mode': 'tower'},
    )
    model, res = train_ranker(train, val, es, {'val_b': np.arange(8, 32)}, [0.0], cv_bias=C, **kw)
    assert torch.count_nonzero(model.cvb_w) > 0 and np.isfinite(res['val_scores']).all()
    hp = {
        'n_num': train.n_num,
        'd': 16,
        'dropout': 0.1,
        'layers': 1,
        'heads': 2,
        'history': True,
        'columns': train.columns,
        'pos_mode': 'tower',
        'cv_bias': C,
    }
    m2 = ranker_from_hparams(hp, {k: v.clone() for k, v in model.state_dict().items()}, max_hist=6)
    assert torch.equal(m2.cvb_w, model.cvb_w)
    val.cvb = None
    with pytest.raises(ValueError, match='val store has no attached'):
        train_ranker(train, val, es, {}, [0.0], cv_bias=C, **kw)
    with pytest.raises(ValueError, match='history model'):
        train_ranker(train, val, es, {}, [0.0], cv_bias=C, **{**kw, 'hist_train': None, 'hist_val': None})


def test_nn_train_cv_bias_end_to_end_and_rescore_reproduces(tmp_path):
    from avito_ranker.cli import main
    from avito_ranker.nn.feeds import FeedStore

    out, cfg = _cli_setup(tmp_path)
    for i, split in enumerate(('train', 'val', 'test')):
        st = FeedStore.load(out / f'feeds_{split}.npz')
        cvb = build_csr(_random_pairs(st, 6, 20 + i), st.feed_id, st.offsets, st.item_id, 6)[0]
        save_cvb(cvb_path(out, split), cvb, store_fingerprint(st.feed_id, st.offsets, st.item_id), {'split': split})
    args = ['--config', str(cfg), 'nn-train', '--label', 'T', '--epochs', '1', '--pos-mode', 'tower']
    r = CliRunner().invoke(main, args + ['--cv-bias'])
    assert r.exit_code == 2 and '--cv-bias needs --history' in r.output, r.output
    r = CliRunner().invoke(main, args + ['--history', '--cv-bias'])
    assert r.exit_code == 0, r.output
    assert 'co-visitation attention bias: 5 channels' in r.output
    stem = 'T_b_hist_cvb_tower_s0'
    hp, state = load_ranker_checkpoint(out / f'{stem}.pt')
    assert hp['cv_bias'] == C and 'cvb_w' in state
    assert (out / f'{stem}_test.parquet').exists()
    r = CliRunner().invoke(
        main, ['--config', str(cfg), 'rescore', '--model', str(out / f'{stem}.pt'), '--label', 'R', '--split', 'val']
    )
    assert r.exit_code == 0, r.output
    got = pl.read_parquet(
        next(out.glob('R*_val.parquet'))
        if list(out.glob('R*_val.parquet'))
        else next((tmp_path / 'art').rglob('R*_val.parquet'))
    )
    want = pl.read_parquet(out / f'{stem}_val.parquet')
    j = want.join(got, on=['feed_id', 'item_id'])
    assert j.height == want.height and np.allclose(j['score'].to_numpy(), j['score_right'].to_numpy(), atol=1e-5)
    (out / 'cvb_val.npz').unlink()
    r = CliRunner().invoke(main, args + ['--history', '--cv-bias', '--label', 'T2'])
    assert r.exit_code == 2 and 'cvb-build' in r.output, r.output
