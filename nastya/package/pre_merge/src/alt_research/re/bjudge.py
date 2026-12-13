import numpy as np, polars as pl

RG = ('fresh', 'pub', 'priv')


class Judge:
    def __init__(self, bundle: str):
        Z = np.load(bundle)
        self.code = code = Z['code'].astype(np.int64)
        self.t = t = Z['t'].astype(float)
        self.keep = Z['keep']
        self.dayA = Z['dayA']
        self.Mf = Z['M']
        self.fid = Z['fid']
        self.n = n = len(self.fid)
        self.cnt = cnt = np.bincount(code, minlength=n)
        self.start = start = np.r_[0, np.cumsum(cnt)[:-1]]
        self.npos = npos = np.bincount(code, t, minlength=n).astype(int)
        self.cs = cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(400) + 2))]
        self.tie = tie = np.random.default_rng(0).random(len(code))
        self.W = {rg: Z[f'W_{rg}'] for rg in RG}
        self.SIDES = [h for hh in (Z['h0'], Z['h1'], Z['h2']) for h in (hh, ~hh)]
        self.K = pl.DataFrame({'feed_id': Z['ek_feed'], 'item_id': Z['ek_item']}).with_row_index('_r')
        self.LONG = (self.Mf[code] > 120).astype(float)

        P = np.flatnonzero(t > 0)
        pr = np.repeat(np.arange(len(P)), cnt[code[P]])
        rr = np.concatenate([np.arange(start[code[p]], start[code[p]] + cnt[code[p]]) for p in P])
        pp = P[pr]
        fp = code[P]

        def ndcg(x):
            a, b = x[rr], x[pp]
            ahead = (a > b) | ((a == b) & (tie[rr] < tie[pp]))
            return np.bincount(fp, 1 / np.log2(np.bincount(pr, ahead, minlength=len(P)) + 2), minlength=n) / cs[npos]

        def slow(x):
            o = np.lexsort((tie, -x, code))
            r = np.arange(len(code)) - start[code[o]]
            return np.bincount(code[o], t[o] / np.log2(r + 2), minlength=n) / cs[npos]

        self.ndcg = ndcg
        lay = np.maximum(Z['f5'].astype(float), 0)
        self.S10 = {
            rg: self.zf(Z[f'b96_{rg}'])
            + 0.3 * lay
            + 0.05 * self.zf(Z[f'e10j_{rg}'])
            + 0.2 * self.LONG * self.zf(Z[f'e11j_{rg}'])
            for rg in RG
        }
        for y in (self.S10['pub'], np.round(self.S10['pub'], 1)):
            assert np.allclose(slow(y), ndcg(y), atol=1e-12, equal_nan=True), 'fast ndcg differs from the sort form'
        self.N10 = {rg: ndcg(self.S10[rg]) for rg in RG}

    def zf(self, x):
        x = np.asarray(x, float)
        code, n, cnt = self.code, self.n, self.cnt
        mu = np.bincount(code, x, minlength=n) / cnt
        sd = np.sqrt(np.maximum(np.bincount(code, (x - mu[code]) ** 2, minlength=n) / cnt, 0))
        return (x - mu[code]) / np.where(sd[code] > 0, sd[code], 1)

    def col(self, path, name='score'):
        b = pl.read_parquet(path).select(
            pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col(name).cast(pl.Float64).alias('x')
        )
        j = self.K.join(b, on=['feed_id', 'item_id'], how='left').sort('_r')
        assert j['x'].null_count() == 0, path
        return j['x'].to_numpy()

    def wm(self, x, rg, m=None):
        w = self.W[rg] if m is None else self.W[rg] * m
        return float((x * w).sum() / w.sum())

    def wse(self, d, rg):
        w = self.W[rg]
        m = self.keep
        ww = w[m] / w[m].sum()
        mu = (d[m] * ww).sum()
        return float(np.sqrt(((d[m] - mu) ** 2 * ww**2).sum()))

    def gain(self, add):
        return {rg: self.ndcg(self.S10[rg] + (add[rg] if isinstance(add, dict) else add)) - self.N10[rg] for rg in RG}

    def fmt(self, d):
        return ' | '.join(
            f'{rg} {self.wm(d[rg], rg):+.5f}±{self.wse(d[rg], rg):.5f} (A {self.wm(d[rg], rg, self.dayA):+.5f} B {self.wm(d[rg], rg, ~self.dayA):+.5f}; '
            f'{sum(self.wm(d[rg], rg, h) > 0 for h in self.SIDES)}/6)'
            for rg in RG
        )

    def honest(self, opts):
        assert 'nothing' in opts
        reads = {rg: [] for rg in RG}
        picks = []
        for i, sd in enumerate(self.SIDES):
            k = max(
                opts,
                key=lambda o: 0.3 * self.wm(opts[o]['pub'], 'pub', sd) + 0.7 * self.wm(opts[o]['priv'], 'priv', sd),
            )
            picks.append(k)
            for rg in RG:
                reads[rg].append(self.wm(opts[k][rg], rg, self.SIDES[i ^ 1]))
        return {rg: (float(np.mean(reads[rg])), sum(r > 0 for r in reads[rg])) for rg in RG}, picks
