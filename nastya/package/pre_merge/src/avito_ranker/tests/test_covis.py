import json
import math

import numpy as np
import polars as pl
import pytest
import torch
from click.testing import CliRunner

from avito_ranker.data import MSK_OFFSET
from avito_ranker.extras.covis import (
    COLUMNS,
    build_groups,
    build_train,
    design,
    fit_layer,
    snapshots,
    target_parts,
    train_meta,
)
from avito_ranker.nn.distill import combine_members, per_feed_log_softmax
from avito_ranker.nn.extra import encode_extra
from tests.test_numeric import _cli_setup

SCHEMA = {
    'feed_id': pl.Int64,
    'user_id': pl.Int64,
    'timestamp': pl.Int64,
    'item_id': pl.List(pl.Int64),
    'history__item_id': pl.List(pl.Int64),
    'history__event_type': pl.List(pl.Int8),
}


def _ts(day, hour=12):
    return day * 86400 - MSK_OFFSET + hour * 3600


def _write(path, rows):
    pl.DataFrame(rows, schema=SCHEMA, orient='row').write_parquet(path)
    return path


def test_snapshots_take_the_latest_feed_before_the_cutoff_without_excluded_persons(tmp_path):
    f = _write(
        tmp_path / 't.parquet',
        [
            (1, 7, _ts(20705), [1], [], []),
            (2, 7, _ts(20709), [1], [], []),
            (3, 7, _ts(20712), [1], [], []),
            (4, 8, _ts(20706), [1], [], []),
            (5, 8, _ts(20706), [1], [], []),
            (6, 0, _ts(20704), [1], [], []),
            (9, 0, _ts(20704), [1], [], []),
            (10, 11, _ts(20703), [1], [], []),
        ],
    )
    meta = train_meta([f])
    k = snapshots(meta, 20710).sort('feed_id')['feed_id'].to_list()
    assert k == [2, 5, 6, 9, 10]
    assert snapshots(meta, 20710, exclude_persons=np.array([7, 0]))['feed_id'].sort().to_list() == [5, 6, 9, 10]
    assert snapshots(meta, 20710, exclude_feeds=np.array([9]))['feed_id'].sort().to_list() == [2, 5, 6, 10]
    assert snapshots(meta, 20705)['day'].max() <= 20705


def _brute(train_hist, keep_ids, hist_rows, cands, window=50):
    """Pair counts over the kept snapshots and the per-row features, by plain loops (the definition)."""
    A = {a for _, h, _ in hist_rows for a in h}
    B = {b for _, b in cands}
    c = {}
    for fid, items, types in train_hist:
        if fid not in keep_ids:
            continue
        for i, b in enumerate(items):
            if b not in B:
                continue
            for j, a in enumerate(items):
                d = j - i
                if d == 0 or abs(d) > window or a == b or a not in A:
                    continue
                v = c.setdefault((a, b), [0, 0, 0, 0, 0])
                v[0] += 1
                v[1] += abs(d) <= 20
                v[2] += abs(d) <= 5
                v[3] += abs(d) <= 20 and types[i] == 1 and types[j] == 1
                v[4] += 0 < d <= 20
    feats = {}
    for fid, h, t in hist_rows:
        first = {}
        for i, (a, ty) in enumerate(zip(h, t)):
            first.setdefault(a, (i, ty))
        for f2, b in cands:
            if f2 != fid:
                continue
            row = dict.fromkeys(COLUMNS, 0.0)
            for a, (i, ty) in first.items():
                v = c.get((a, b))
                if not v:
                    continue
                on = v[1] > 0
                row['n50'] += 1
                row['n20'] += on
                row['n5'] += v[2] > 0
                row['n20t'] += v[3] > 0
                row['n20f'] += v[4] > 0
                row['n20o1'] += on and ty == 1
                row['rn20'] += on * 0.5 ** (i / 32)
                row['rn8'] += on * 0.5 ** (i / 8)
                row['l20'] += math.log1p(v[1])
            feats[(fid, b)] = row
    return feats


def test_build_groups_equals_the_brute_force_count(tmp_path):
    rng = np.random.default_rng(3)
    rows, train_hist = [], []
    for k in range(60):
        L = int(rng.integers(0, 70))
        items = rng.integers(0, 25, L).tolist()
        types = rng.integers(1, 4, L).tolist()
        rows.append((k, int(rng.integers(1, 30)), _ts(20702 + k % 10), [0], items, types))
        train_hist.append((k, items, types))
    files = [_write(tmp_path / f't{p}.parquet', rows[p::3]) for p in range(3)]
    target = []
    for k in range(8):
        L = int(rng.integers(0, 12))
        target.append(
            (
                1000 + k,
                0,
                _ts(20718),
                rng.integers(0, 25, 6).tolist(),
                rng.integers(0, 25, L).tolist(),
                rng.integers(1, 4, L).tolist(),
            )
        )
    imp = pl.DataFrame(target, schema=SCHEMA, orient='row')
    keep = snapshots(train_meta(files), 20716)
    g = target_parts(imp)
    for passes in (1, 3):
        got = build_groups([{**g, 'keep': keep}], files, passes=passes, step=2, log=lambda *_: None)[0]
        want = _brute(
            train_hist,
            set(keep['feed_id'].to_list()),
            [(f, h, t) for f, _, _, _, h, t in target],
            [(f, b) for f, _, _, it, _, _ in target for b in set(it)],
        )
        assert got.height == len(want)
        for r in got.iter_rows(named=True):
            w = want[(r['feed_id'], r['item_id'])]
            for c in COLUMNS:
                assert r[c] == pytest.approx(w[c], rel=1e-5, abs=1e-6), (c, r, w)
        assert (got['n50'] > 0).any()


def test_build_train_uses_only_other_peoples_snapshots_before_the_cutoff(tmp_path):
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
    f = _write(tmp_path / 't.parquet', rows)
    keys = pl.DataFrame({'feed_id': [100, 100, 100, 100, 101, 120, 120], 'item_id': [b, c, d, e, b, b, c]})
    res = build_train(keys, [f], days=[20715], lag=5, passes=2, log=lambda *_: None)
    got = {(r['feed_id'], r['item_id']): r for r in res.iter_rows(named=True)}
    assert got[(100, b)]['n50'] == 1 and got[(100, b)]['n20t'] == 1
    assert got[(100, c)]['n50'] == 0
    assert got[(100, d)]['n50'] == 1
    assert got[(100, e)]['n50'] == 0
    assert got[(101, b)]['n50'] == 1
    assert got[(120, b)]['n50'] is None and got[(120, c)]['n20'] is None
    with pytest.raises(ValueError, match='lag'):
        build_train(keys, [f], days=[20715], lag=0)


def test_design_forms_and_missing_rows():
    rng = np.random.default_rng(0)
    n = 50
    v = {c: rng.integers(0, 5, n).astype(float) for c in COLUMNS}
    for c in ('rn20', 'rn8', 'l20'):
        v[c] = v[c] * rng.random(n)
    for c in COLUMNS:
        v[c][:5] = np.nan
    X0, ok = design(v, 'v0')
    X10, _ = design(v, 'v10')
    assert X0.shape == (n, 2) and X10.shape == (n, 11) and not ok[:5].any() and ok[5:].all()
    assert np.all(X10[:5] == 0) and np.array_equal(X10[:, :2], X0)
    i = 7
    want = [
        v['n20'][i] > 0,
        np.log1p(v['n20'][i]),
        v['n50'][i] > 0,
        np.log1p(v['n50'][i]),
        np.log1p(v['n5'][i]),
        np.log1p(v['rn20'][i]),
        np.log1p(v['rn8'][i]),
        np.log1p(v['n20t'][i]),
        np.log1p(v['n20f'][i]),
        np.log1p(v['n20o1'][i]),
        v['l20'][i] / max(v['n20'][i], 1),
    ]
    np.testing.assert_allclose(X10[i], np.array(want, float))
    v['n5'][6] = np.nan
    with pytest.raises(ValueError, match='missing on other rows'):
        design(v, 'v10')


def test_fit_layer_matches_the_torch_objective():
    rng = np.random.default_rng(1)
    m = rng.integers(3, 12, 400)
    off = np.r_[0, np.cumsum(m)]
    n = off[-1]
    X = np.stack([rng.random(n) < 0.3, rng.random(n) * 2], 1).astype(float)
    base = rng.normal(size=n)
    logit = base + X @ np.array([0.8, 0.4])
    y = np.zeros(n)
    for g in range(len(m)):
        p = np.exp(logit[off[g] : off[g + 1]])
        p /= p.sum()
        y[off[g] + rng.choice(m[g], p=p)] = 1
    rows = np.ones(n, bool)
    w = fit_layer(base, X, y, off, rows)
    fidx = torch.tensor(np.repeat(np.arange(len(m)), m))
    o, Xt, yt = torch.tensor(base), torch.tensor(X), torch.tensor(y)
    wt = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([wt], max_iter=200, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        s = o + Xt @ wt
        mx = torch.zeros(len(m), dtype=torch.float64).scatter_reduce(0, fidx, s, 'amax', include_self=False)
        lse = torch.log(torch.zeros(len(m), dtype=torch.float64).index_add(0, fidx, torch.exp(s - mx[fidx]))) + mx
        loss = -(yt * (s - lse[fidx])).sum() / yt.sum() + 1e-3 * (wt**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    np.testing.assert_allclose(w, wt.detach().numpy(), atol=1e-5)
    assert w[0] > 0.3 and w[1] > 0.15
    half = np.repeat(np.arange(len(m)) % 2 == 0, m)
    assert not np.allclose(fit_layer(base, X, y, off, half), w)
    with pytest.raises(ValueError, match='whole feeds'):
        fit_layer(base, X, y, off, np.r_[True, np.zeros(n - 1, bool)])


def test_stage_m_chain_teacher_with_extras_layer_term_student_and_gate(tmp_path):
    from avito_ranker.cli import main
    from avito_ranker.nn.feeds import FeedStore

    out, cfg = _cli_setup(tmp_path)
    run = lambda *a: CliRunner().invoke(main, ['--config', str(cfg), *a])
    stores = {s: FeedStore.load(out / f'feeds_{s}.npz') for s in ('train', 'val', 'test')}
    src, cv = {}, {}
    rng = np.random.default_rng(0)
    for s, st in stores.items():
        feed = np.repeat(st.feed_id, np.diff(st.offsets))
        p = tmp_path / f'sig_{s}.parquet'
        pl.DataFrame(
            {'feed_id': feed, 'item_id': st.item_id, 'sig': st.target + rng.normal(0, 0.5, len(feed))}
        ).write_parquet(p)
        src[s] = [p]
        vals = {
            c: (st.target * rng.integers(0, 3, len(feed)) + rng.integers(0, 2, len(feed))).astype(np.float32)
            for c in COLUMNS
        }
        frame = pl.DataFrame({'feed_id': feed, 'item_id': st.item_id, **vals})
        if s == 'train':
            frame = frame.with_columns(
                [pl.when(pl.col('feed_id') % 20 == 0).then(None).otherwise(pl.col(c)).alias(c) for c in COLUMNS]
            )
        d = tmp_path / f'cv_{s}'
        d.mkdir()
        frame.write_parquet(d / 'part-00.parquet')
        cv[s] = d
    encode_extra(out, 'sig', src, n_bins=8)
    for seed in ('0', '1'):
        r = run(
            'nn-train',
            '--label',
            'K',
            '--history',
            '--epochs',
            '1',
            '--seed',
            seed,
            '--extra',
            'sig',
            '--pos-mode',
            'tower',
        )
        assert r.exit_code == 0, r.output
    members = sorted(str(p) for p in out.glob('K_*_s[01].pt'))
    assert len(members) == 2 and all('_xsig' in m for m in members)

    r = run(
        'nn-teacher',
        '--name',
        'kk',
        '--target',
        'relevance',
        '--model',
        members[0],
        '--model',
        members[1],
        '--split',
        'train',
        '--split',
        'val',
    )
    assert r.exit_code == 0, r.output
    cached = [np.load(out / 'teacher_cache' / f'{p.split("/")[-1][:-3]}_train.npy') for p in members]
    np.testing.assert_allclose(
        np.load(out / 'teacher_kk_train.npy'), combine_members(cached, stores['train'].offsets), atol=1e-6
    )
    cj = json.loads((out / 'teacher_cache' / f'{members[0].split("/")[-1][:-3]}_train.json').read_text())
    assert cj['extra'][0][0] == 'sig'

    r = run(
        'cv-layer',
        '--teacher',
        'kk',
        '--name',
        'kkcv',
        '--form',
        'v10',
        '--source',
        f'val={cv["val"]}',
        '--source',
        f'train={cv["train"]}',
    )
    assert r.exit_code == 0, r.output
    info = json.loads((out / 'cv_layer_kkcv.json').read_text())
    assert info['fitted_on'] == 'val-A-ft' and len(info['weights']) == 11 and set(info['terms']) == {'val', 'train'}
    tt = pl.read_parquet(out / 'extra_src' / 'term_kkcv_train' / '*.parquet')
    assert (tt.filter(pl.col('feed_id') % 20 == 0)['term'] == 0).all() and (tt['term'] != 0).any()

    r = run(
        'nn-teacher',
        '--name',
        'kkcv',
        '--target',
        'relevance',
        '--model',
        members[0],
        '--model',
        members[1],
        '--split',
        'train',
        '--split',
        'val',
        '--add-term',
        f'train={out / "extra_src" / "term_kkcv_train"}',
        '--add-term',
        f'val={out / "extra_src" / "term_kkcv_val"}',
    )
    assert r.exit_code == 0, r.output
    assert r.output.count('cached scores') == 4
    tr = stores['train']
    term = (
        pl.DataFrame({'feed_id': np.repeat(tr.feed_id, np.diff(tr.offsets)), 'item_id': tr.item_id})
        .with_row_index('r')
        .join(tt, on=['feed_id', 'item_id'], how='left')
        .sort('r')['term']
        .to_numpy()
    )
    want = per_feed_log_softmax(np.load(out / 'teacher_kk_train.npy').astype(np.float64) + term, tr.offsets)
    np.testing.assert_allclose(np.load(out / 'teacher_kkcv_train.npy'), want, atol=1e-5)
    assert 'term' in json.loads((out / 'teacher_kkcv_train.json').read_text())
    r = run(
        'nn-teacher',
        '--name',
        'bad',
        '--model',
        members[0],
        '--split',
        'train',
        '--split',
        'val',
        '--add-term',
        f'train={out / "extra_src" / "term_kkcv_train"}',
    )
    assert r.exit_code != 0 and 'every split' in r.output
    r = run('cv-layer', '--teacher', 'kkcv', '--name', 'x2', '--source', f'val={cv["val"]}')
    assert r.exit_code != 0 and 'already carries a term' in r.output

    encode_extra(
        out,
        'cv',
        {
            'train': [cv['train'] / 'part-00.parquet'],
            'val': [cv['val'] / 'part-00.parquet'],
            'test': [cv['test'] / 'part-00.parquet'],
        },
        n_bins=8,
    )
    r = run(
        'nn-train',
        '--label',
        'M',
        '--history',
        '--epochs',
        '1',
        '--extra',
        'sig',
        '--extra',
        'cv',
        '--pos-mode',
        'tower',
        '--teacher',
        'kkcv',
        '--kd-weight',
        '0.5',
    )
    assert r.exit_code == 0, r.output
    stem = next(p.stem for p in out.glob('M_*.pt'))
    assert '_xsig-cv' in stem and 'kkcv' in stem
    na = json.loads((out / 'xext_cv.json').read_text())['na_columns']
    assert na, 'the missing train days must get an indicator column'

    r = run('nn-gate', '--treat', stem, '--control', stem, '--min-gain', '0', '--halves', 'B')
    assert r.exit_code == 0 and 'decided on val-B only' in r.output, r.output
    r = run('nn-gate', '--treat', stem, '--control', members[0].split('/')[-1][:-3], '--halves', 'B')
    assert r.exit_code in (0, 1) and 'decided on val-B only' in r.output, r.output


def test_gate_verdict_on_val_b_only():
    from avito_ranker.extras.gate import verdict

    pairs = [(-0.002, 0.0012), (-0.001, 0.0008)]
    assert not verdict(pairs, 0.0005)[0]
    assert verdict(pairs, 0.0005, 'B')[0]
    assert not verdict([(0.0, 0.002), (0.0, -0.0001)], 0.0005, 'B')[0]
    with pytest.raises(ValueError):
        verdict(pairs, 0.0005, 'A')
