import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths as P

ok = True


def report(name, cond, extra=''):
    global ok
    ok &= bool(cond)
    print(f'[{"OK" if cond else "FAIL"}] {name} {extra}')


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def same_content(a: Path, b: Path, name: str):
    if not a.exists():
        return report(name, False, f'missing {a}')
    x, y = pl.read_parquet(a), pl.read_parquet(b)
    keys_eq = x.select('feed_id', 'item_id').equals(y.select('feed_id', 'item_id'))
    d = (
        float(np.abs(x['score'].to_numpy().astype(np.float64) - y['score'].to_numpy()).max())
        if keys_eq
        else float('nan')
    )
    report(name, keys_eq and d == 0.0 and x.schema == y.schema, f'(keys and row order equal: {keys_eq}; max|diff| {d})')


same_content(P.FINAL6, P.REF_FINAL6, '1. stage 1 final6 == submitted')
if P.FINAL6_AUDIT.exists():
    a = json.loads(P.FINAL6_AUDIT.read_text())
    b = json.loads(P.REF_FINAL6_AUDIT.read_text())
    keys = [
        'winner',
        'meta',
        'test_top1_flip_vs_final4',
        'test_top1_flip_cold',
        'gate_audit',
        'top_weights',
        'verify_submission_frame',
    ]
    diff = [k for k in keys if a.get(k) != b.get(k)]
    report('2. stage 1 audit == submitted audit', not diff, f'(winner {a["winner"]}; differing keys: {diff or "none"})')
else:
    report('2. stage 1 audit == submitted audit', False, 'missing audit')
if P.FINAL.exists():
    report('3. final6_anonlink == submitted (sha256)', sha(P.FINAL) == sha(P.REF_FINAL), f'({sha(P.FINAL)[:16]})')
else:
    report('3. final6_anonlink == submitted (sha256)', False, 'missing')


cache = P.ANON_CACHE / 'test.npz'
if P.ANON_MASK.exists() and cache.exists():
    m, r = np.load(P.ANON_MASK), np.load(P.REF_ANON_MASK)
    T = np.load(cache)
    code = np.repeat(np.arange(len(T['M'])), T['M'])
    base = (
        pl.DataFrame({'feed_id': np.repeat(T['feed_id'], T['M']), 'item_id': T['item']})
        .with_row_index('r')
        .join(pl.read_parquet(P.REF_FINAL6), on=['feed_id', 'item_id'])
        .sort('r')['score']
        .to_numpy()
    )
    mx = np.full(len(T['M']), -np.inf)
    np.maximum.at(mx, code, base)
    d_up = np.flatnonzero(m['up'] != r['up'])
    harmless = np.array_equal(m['down'], r['down']) and all(
        m['up'][i] and not r['up'][i] and base[i] == mx[code[i]] for i in d_up
    )
    report(
        '4. anonlink mask vs reference',
        harmless,
        f'(up {m["up"].sum()} vs {r["up"].sum()}, down {m["down"].sum()} vs {r["down"].sum()}; '
        f'{len(d_up)} extra up row(s), already first in final6, no rank change)',
    )
else:
    report('4. anonlink mask vs reference', False, 'run stage 2 first')


raw_te = (
    pl.scan_parquet(str(P.RAW / 'test/impressions/*.parquet'))
    .select('feed_id', 'user_id', 'timestamp', 'item_id')
    .collect()
)
te_keys = raw_te.select('feed_id', 'item_id').explode('item_id')
if P.FINAL.exists():
    s = pl.read_parquet(P.FINAL)
    miss = te_keys.join(s, on=['feed_id', 'item_id'], how='anti').height
    extra = s.join(te_keys, on=['feed_id', 'item_id'], how='anti').height
    ties = int(s.group_by('feed_id').agg((pl.len() - pl.col('score').n_unique()).alias('t'))['t'].sum())
    nonfin = int((~np.isfinite(s['score'].to_numpy())).sum())
    report(
        '5. final file format',
        miss == extra == ties == nonfin == 0 and s.height == te_keys.height,
        f'(rows {s.height}, missing {miss}, extra {extra}, ties {ties}, non-finite {nonfin}, {dict(s.schema)})',
    )


raw_va = (
    pl.scan_parquet(str(P.RAW / 'val/impressions/*.parquet'))
    .select('feed_id', 'user_id', 'timestamp', 'item_id', 'target')
    .collect()
)
bad = []
for split, raw in (('val', raw_va), ('test', raw_te)):
    with np.load(P.STORE / f'{split}/feeds.npz') as f:
        fid, uid, ts, coff = f['feed_id'], f['user_id'], f['ts'], f['c_off']
    with np.load(P.STORE / f'{split}/cand.npz') as c:
        item = c['item']
        tgt = c['tgt'] if split == 'val' else None
    st = pl.DataFrame({'feed_id': np.repeat(fid, np.diff(coff)).astype(np.int32), 'item_id': item.astype(np.int32)})
    cols = ['item_id', 'target'] if split == 'val' else ['item_id']
    rk = raw.select('feed_id', *cols).explode(cols)
    if st.height != rk.height or st.join(rk, on=['feed_id', 'item_id'], how='anti').height:
        bad.append(f'{split} keys')
    if tgt is not None:
        j = st.with_columns(pl.Series('tgt', tgt.astype(np.float64))).join(rk, on=['feed_id', 'item_id'])
        if (j['tgt'] != j['target'].cast(pl.Float64)).sum():
            bad.append('val labels')
    meta = pl.DataFrame({'feed_id': fid.astype(np.int32), 'u': uid, 't': ts}).join(
        raw.select('feed_id', 'user_id', 'timestamp'), on='feed_id'
    )
    if meta.height != len(fid) or (meta['u'] != meta['user_id']).sum() or (meta['t'] != meta['timestamp']).sum():
        bad.append(f'{split} feed meta')
report(
    '6. store == raw data', not bad, f'({"; ".join(bad) or "val: keys, labels, user_id, ts; test: keys, user_id, ts"})'
)


if '--inputs' in sys.argv:
    mism = []
    for line in (P.DATA / 'MANIFEST.sha256').read_text().splitlines():
        h, rel = line.split('  ', 1)
        f = P.DATA / rel
        if not f.exists() or sha(f) != h:
            mism.append(rel)
    report(
        '7. files == MANIFEST.sha256', not mism, f'({len(mism)} mismatches{": " + ", ".join(mism[:5]) if mism else ""})'
    )

sys.exit(0 if ok else 1)
