import glob, re, numpy as np, polars as pl

D = 'data'


def strings_tail(path, nbytes=40000):
    b = open(path, 'rb').read()[-nbytes:]
    return [s.decode() for s in re.findall(rb'[\x20-\x7e]{12,}', b)]


print('== E. parquet footers (readable strings)')
for p in ['train', 'val', 'test']:
    fs = sorted(glob.glob(f'{D}/{p}/impressions/*.parquet'))
    st = strings_tail(fs[0])
    keys = [
        s[:160]
        for s in st
        if any(
            k in s.lower() for k in ('spark', 'created', 'polars', 'arrow', 'pandas', 'writer', 'version', 'parquet-')
        )
    ]
    print(f'  {p}: files {len(fs)}, first {fs[0].split("/")[-1]}, last {fs[-1].split("/")[-1]} | {keys[:4]}')
print(
    '  sample_submission:',
    [
        s[:120]
        for s in strings_tail(f'{D}/sample_submission.parquet')
        if any(k in s.lower() for k in ('spark', 'created', 'polars', 'arrow', 'pandas', 'writer'))
    ][:3],
)


def part(p, files, cols):
    out = []
    for i, f in enumerate(files):
        out.append(
            pl.read_parquet(f, columns=cols).with_columns(pl.lit(i).alias('file'), pl.int_range(pl.len()).alias('row'))
        )
    return pl.concat(out)


print('\n== E. how feeds are spread over files and ordered inside a file')
for p, step in [('train', 16), ('val', 1), ('test', 1)]:
    fs = sorted(glob.glob(f'{D}/{p}/impressions/*.parquet'))
    idx = list(range(0, len(fs), step))
    d = part(p, [fs[i] for i in idx], ['feed_id', 'user_id', 'timestamp'])
    nfile = len(fs)
    fi = np.array(idx)[d['file'].to_numpy()]
    fid = d['feed_id'].to_numpy().astype(np.int64)
    uid = d['user_id'].to_numpy().astype(np.int64)
    ts = d['timestamp'].to_numpy().astype(np.int64)
    row = d['row'].to_numpy()
    rows_per = d.group_by('file').len()['len']

    def rho(a, b):
        return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])

    within = lambda x: float(
        np.mean([rho(x[d['file'].to_numpy() == k], row[d['file'].to_numpy() == k]) for k in range(min(8, len(idx)))])
    )
    usp = (
        pl.DataFrame({'u': uid, 'f': fi})
        .filter(pl.col('u') > 0)
        .group_by('u')
        .agg(pl.col('f').n_unique().alias('nf'), pl.len().alias('n'))
        .filter(pl.col('n') >= 2)
    )
    print(
        f'  {p}: rows per file {rows_per.min()}..{rows_per.max()} | feed_id % files == file: {np.mean(fid % nfile == fi):.3f} | user_id % files == file: {np.mean(uid % nfile == fi):.3f} | corr(file, ts) {rho(fi, ts):+.3f} corr(file, feed_id) {rho(fi, fid):+.3f} | inside a file: corr(row, ts) {within(ts):+.3f}, corr(row, feed_id) {within(fid):+.3f}, corr(row, user_id) {within(uid):+.3f} | users with >= 2 feeds in the sample: {usp.height}, of them all in one file: {(usp["nf"] == 1).mean() if usp.height else float("nan"):.3f}'
    )
    print(
        f'      timestamp % 128: {np.unique(ts % 128).tolist()[:6]} | feed_id range {fid.min()}..{fid.max()} | quantiles of feed_id {np.quantile(fid, [0.1, 0.5, 0.9]).astype(int).tolist()}'
    )
print('\n== E. sample submission order against test impressions')
te = part('test', sorted(glob.glob(f'{D}/test/impressions/*.parquet')), ['feed_id', 'item_id'])
ex = te.explode('item_id').with_columns(pl.int_range(pl.len()).alias('k'))
ss = pl.read_parquet(f'{D}/sample_submission.parquet').with_columns(pl.int_range(pl.len()).alias('s'))
j = ex.join(ss, on=['feed_id', 'item_id'], how='inner')
print(
    f'  rows test {ex.height}, sample {ss.height}, joined {j.height} | same global order: {bool((j.sort("k")["s"].to_numpy() == np.arange(j.height)).all()) if j.height == ss.height else False}'
)
g = j.sort('feed_id', 'k').with_columns(
    (pl.col('k') - pl.col('k').min().over('feed_id')).alias('kk'),
    (pl.col('s') - pl.col('s').min().over('feed_id')).alias('sk'),
)
print(
    f'  same order of candidates inside a feed: {float((g["kk"] == g["sk"]).mean()):.4f} | sample sorted by item_id inside a feed: {float(ss.with_columns((pl.col("item_id").diff().over("feed_id") > 0).alias("up"))["up"].drop_nulls().mean()):.3f} | score column: unique {ss["score"].n_unique()}'
)
sf = ss.group_by('feed_id', maintain_order=True).agg(pl.col('s').min())
tf_ = te.with_columns(pl.int_range(pl.len()).alias('t')).select('feed_id', 't')
jf = sf.join(tf_, on='feed_id')
print(
    f'  feed order in sample vs test files: rank corr {float(np.corrcoef(np.argsort(np.argsort(jf["s"].to_numpy())), np.argsort(np.argsort(jf["t"].to_numpy())))[0, 1]):+.4f} | sample feeds sorted by feed_id: {bool((np.diff(sf["feed_id"].to_numpy()) > 0).all())}'
)
print('\n== I. time; J. anonymous feeds; D. user embedding basics')
for p in ['val', 'test']:
    d = part(
        p,
        sorted(glob.glob(f'{D}/{p}/impressions/*.parquet')),
        ['feed_id', 'user_id', 'timestamp', 'user_embedding', 'history__item_id', 'item_id'],
    )
    ue = np.stack(d['user_embedding'].to_numpy()).astype(np.float32)
    nrm = np.linalg.norm(ue, axis=1)
    uid = d['user_id'].to_numpy()
    ts = d['timestamp'].to_numpy().astype(np.int64)
    H = d['history__item_id'].list.len().to_numpy()
    M = d['item_id'].list.len().to_numpy()
    an = uid == 0
    hr = ((ts + 10800) % 86400) // 3600
    print(
        f'  {p}: feeds {len(uid)} | anonymous {an.mean():.3f} | user_embedding norm: named {nrm[~an].mean():.1f} ± {nrm[~an].std():.1f}, anonymous {nrm[an].mean():.1f} ± {nrm[an].std():.1f}; zero vectors: named {(nrm[~an] == 0).mean():.3f}, anonymous {(nrm[an] == 0).mean():.3f}; distinct anonymous vectors {len(np.unique(ue[an], axis=0))} of {an.sum()}'
    )
    print(
        f'      H: named mean {H[~an].mean():.0f}, H=0 {np.mean(H[~an] == 0):.3f}; anonymous mean {H[an].mean():.0f}, H=0 {np.mean(H[an] == 0):.3f} | M: named {M[~an].mean():.0f}, anonymous {M[an].mean():.0f} | feeds per hour (MSK 0..23): {np.bincount(hr, minlength=24).tolist()}'
    )
    du = (
        pl.DataFrame({'u': uid, 'ts': ts})
        .filter(pl.col('u') > 0)
        .group_by('u')
        .agg(
            pl.len().alias('n'),
            (pl.col('ts').max() - pl.col('ts').min()).alias('span'),
            pl.col('ts').n_unique().alias('nts'),
        )
    )
    m2 = du.filter(pl.col('n') >= 2)
    print(
        f'      named users {du.height}, with >= 2 feeds {m2.height}; of them same timestamp for all feeds: {(m2["nts"] == 1).sum()}, median span {m2["span"].median()} s'
    )
print('\n== F. embedding tables (val, test): references, duplicates, order, missing')
for p in ['val', 'test']:
    d = part(
        p,
        sorted(glob.glob(f'{D}/{p}/impressions/*.parquet')),
        [
            'item_id',
            'item_id__embedding_idx',
            'history__item_id',
            'history__item_id__embedding_idx',
            'category_id',
            'target',
        ]
        if p == 'val'
        else [
            'item_id',
            'item_id__embedding_idx',
            'history__item_id',
            'history__item_id__embedding_idx',
            'category_id',
        ],
    )
    ci = d['item_id'].explode().to_numpy()
    ce = d['item_id__embedding_idx'].explode().to_numpy().astype(np.int64)
    hi = d['history__item_id'].explode().drop_nulls().to_numpy()
    he = d['history__item_id__embedding_idx'].explode().drop_nulls().to_numpy().astype(np.int64)
    n = int(open(f'{D}/{p}/item_embeddings/data.meta').read().split('[')[1].split(',')[0])
    ref = np.zeros(n, bool)
    ref[ce[ce >= 0]] = True
    refc = ref.copy()
    ref[he[he >= 0]] = True
    ai = np.r_[ci, hi]
    ae = np.r_[ce, he]
    mp = pl.DataFrame({'i': ai, 'e': ae}).unique()
    per_item = mp.group_by('i').len()
    per_idx = mp.filter(pl.col('e') >= 0).group_by('e').len()
    o = mp.filter(pl.col('e') >= 0).sort('e')
    print(
        f'  {p}: table rows {n} | referenced by candidates {refc.mean():.4f}, by candidates or history {ref.mean():.4f} | items with > 1 index {int((per_item["len"] > 1).sum())}, indices with > 1 item {int((per_idx["len"] > 1).sum())} | rank corr(index, item_id) {float(np.corrcoef(np.argsort(np.argsort(o["e"].to_numpy())), np.argsort(np.argsort(o["i"].to_numpy())))[0, 1]):+.4f}'
    )
    print(
        f'      no embedding: candidates {np.mean(ce < 0):.4f}, history events {np.mean(he < 0):.4f}'
        + (
            f' | CTR with embedding {d["target"].explode().to_numpy()[ce >= 0].mean():.4f}, without {d["target"].explode().to_numpy()[ce < 0].mean():.4f}'
            if p == 'val'
            else ''
        )
    )
    E = np.fromfile(f'{D}/{p}/item_embeddings/data.memmap', dtype=np.int8).reshape(-1, 128)
    nr = np.linalg.norm(E[:500000].astype(np.float32), axis=1)
    v = np.ascontiguousarray(E).view(np.dtype((np.void, 128))).ravel()
    _, inv, cn = np.unique(v, return_inverse=True, return_counts=True)
    dup = cn[inv] > 1
    print(
        f'      vector norm {nr.mean():.2f} ± {nr.std():.2f} (min {nr.min():.1f}, max {nr.max():.1f}) | rows whose vector is an exact copy of another row: {dup.mean():.4f}; largest group of identical vectors: {cn.max()}; all-zero rows: {int((np.abs(E).sum(1) == 0).sum())}'
    )
    if p == 'val':
        t = d['target'].explode().to_numpy()
        okc = ce >= 0
        dc = dup[ce[okc]]
        print(
            f'      val candidates whose vector has an exact twin: {dc.mean():.4f}, CTR {t[okc][dc].mean():.4f} vs {t[okc][~dc].mean():.4f} without a twin'
        )
