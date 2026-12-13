from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

GRID = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0)


class Hold:
    def __init__(self, run: Path):
        h = np.load(run / 'hold_rows.npz')
        self.fid, self.item, self.y = (
            h['feed_id'].astype(np.int64),
            h['item_id'].astype(np.int64),
            h['target'].astype(np.float64),
        )
        self.M, self.feed, self.user = (
            h['M'].astype(np.int64),
            h['feed'].astype(np.int64),
            h['user_id'].astype(np.int64),
        )
        self.room, self.hor = (
            h['room_future'].astype(np.float64),
            {'public': h['hor_public'], 'private': h['hor_private']},
        )
        self.n = len(self.M)
        assert int(self.M.sum()) == len(self.y)
        self.code = np.repeat(np.arange(self.n), self.M)
        self.start = np.r_[0, np.cumsum(self.M)[:-1]]
        self.npos = np.bincount(self.code, self.y, minlength=self.n).astype(int)
        self.cs = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(int(self.M.max())) + 2))]
        self.tie = np.random.default_rng(0).random(len(self.y))
        key = np.where(self.user == 0, -self.feed - 1, self.user)
        uu = np.unique(key)
        self.halves = []
        for s in range(3):
            side = dict(zip(uu.tolist(), (np.random.default_rng(100 + s).random(len(uu)) < 0.5).tolist()))
            h_ = np.array([side[k] for k in key.tolist()])
            self.halves += [h_, ~h_]

    def same_rows(self, run: Path):
        h = np.load(run / 'hold_rows.npz')
        assert np.array_equal(h['feed_id'], self.fid) and np.array_equal(h['item_id'], self.item), (
            f'{run}: another hold-out (stores or --holdout differ)'
        )

    def z(self, s: np.ndarray) -> np.ndarray:
        s = s.astype(np.float64)
        mu = np.bincount(self.code, s, minlength=self.n) / self.M
        sd = np.sqrt(np.maximum(np.bincount(self.code, (s - mu[self.code]) ** 2, minlength=self.n) / self.M, 0))
        return (s - mu[self.code]) / np.where(sd[self.code] > 0, sd[self.code], 1.0)

    def ndcg(self, s: np.ndarray) -> np.ndarray:
        """full-list NDCG of every feed, binary gain, random order inside ties, 1 for a feed without a click"""
        o = np.lexsort((self.tie, -s, self.code))
        r = np.arange(len(s)) - self.start[self.code[o]]
        dcg = np.bincount(self.code[o], self.y[o] / np.log2(r + 2), minlength=self.n)
        return np.where(self.npos > 0, dcg / np.maximum(self.cs[self.npos], 1e-12), 1.0)


def mean_se(d: np.ndarray, m: np.ndarray) -> tuple[float, float]:
    x = d[m]
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def honest(H: Hold, variants: dict, ref: np.ndarray, m: np.ndarray) -> tuple[float, int, list]:
    reads, picks = [], []
    for i, h in enumerate(H.halves):
        a, b = m & h, m & H.halves[i ^ 1]
        w = max(variants, key=lambda k: variants[k][a].mean())
        picks.append(w)
        reads.append(float((variants[w][b] - ref[b]).mean()))
    return float(np.mean(reads)), sum(r > 0 for r in reads), picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ctl', required=True)
    ap.add_argument('--x', default='')
    ap.add_argument('--layer', default='')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    assert a.x or a.layer, 'give members with X2 (--x), the boosted layer (--layer), or both'
    assert not (a.x and ',' in a.layer), (
        'with --x give one --layer folder (several layers are compared only without --x)'
    )
    ctl, xs = [Path(p) for p in a.ctl.split(',')], [Path(p) for p in a.x.split(',') if p]
    H = Hold(ctl[0])
    for r in ctl[1:] + xs + [Path(p) for p in a.layer.split(',') if p]:
        H.same_rows(r)
    C = np.mean([H.z(np.load(r / 'hold_natural.npy')) for r in ctl], 0)
    nC = H.ndcg(C)
    rep = dict(controls=[str(p) for p in ctl], x2=[str(p) for p in xs], feeds=H.n, control_ndcg=float(nC.mean()))
    print(
        f'hold-out: {H.n} feeds, {len(H.y)} rows; controls {len(ctl)}, members with X2 {len(xs)}; control NDCG {nC.mean():.5f}'
    )
    ok1 = ok2 = True
    for pol in ('public', 'private'):
        m = H.room >= H.hor[pol]
        if m.sum() < 8:
            print(f'\n=== {pol}-like horizon: only {int(m.sum())} feeds with room - skipped')
            continue
        if not xs:
            print(f'\n=== {pol}-like horizon: {int(m.sum())} feeds with room')
            r, V = dict(feeds=int(m.sum())), []
            for li, ld in enumerate(a.layer.split(',')):
                L = np.load(Path(ld) / f'hold_layer_{pol}.npy').astype(np.float64)
                cov = np.load(Path(ld) / f'hold_cov_{pol}.npy').astype(np.float64)
                vL = {w: H.ndcg(C + w * L) for w in GRID}
                V.append(vL)
                q = dict(covered_rows=float(cov[np.repeat(m, H.M)].mean()), layer_over_control=honest(H, vL, nC, m))
                q['layer_fixed'] = {w: (float((vL[w] - nC)[m].mean()), mean_se(vL[w] - nC, m)[1]) for w in GRID}
                b = max(q['layer_fixed'], key=lambda w: q['layer_fixed'][w][0])
                line = (
                    f'  [{li}] {ld}: covered rows {q["covered_rows"]:.4f}; control + w * layer - control: honest {q["layer_over_control"][0]:+.5f} '
                    f'({q["layer_over_control"][1]}/6; w {q["layer_over_control"][2]}); best fixed w {b}: {q["layer_fixed"][b][0]:+.5f} +- {q["layer_fixed"][b][1]:.5f}'
                )
                if li:
                    reads = []
                    for i, h in enumerate(H.halves):
                        fit_, rd = m & h, m & H.halves[i ^ 1]
                        w0, w1 = (
                            max(V[0], key=lambda k: V[0][k][fit_].mean()),
                            max(vL, key=lambda k: vL[k][fit_].mean()),
                        )
                        reads.append(float((vL[w1] - V[0][w0])[rd].mean()))
                    b0 = max(V[0], key=lambda k: V[0][k][m].mean())
                    q['vs_layer0'] = (float(np.mean(reads)), sum(x > 0 for x in reads), mean_se(vL[b] - V[0][b0], m)[1])
                    line += (
                        f' | against [0]: {q["vs_layer0"][0]:+.5f} +- {q["vs_layer0"][2]:.5f} ({q["vs_layer0"][1]}/6)'
                    )
                print(line)
                r[f'layer{li}'] = q
            rep[pol] = r
            continue
        X = np.mean([H.z(np.load(r / f'hold_{pol}.npy')) for r in xs], 0)
        Xoff = np.mean([H.z(np.load(r / f'hold_x2off_{pol}.npy')) for r in xs], 0)
        adj = np.mean(
            [np.load(r / f'hold_{pol}.npy').astype(np.float64) - np.load(r / f'hold_x2off_{pol}.npy') for r in xs], 0
        )
        none = np.repeat(
            np.bincount(H.code, np.load(xs[0] / f'hold_ev_{pol}.npy').astype(float), minlength=H.n) == 0, H.M
        )
        if none.any() and np.abs(adj[none]).max() > 1e-3:
            print(
                f'WARNING: adj is not 0 on feeds without any evidence (max {np.abs(adj[none]).max():.4g}) - check the hold-out files'
            )
        else:
            print(f'  check: adj = 0 on the {int(np.unique(H.code[none]).size)} feeds without any evidence')
        cov = np.load(xs[0] / f'hold_cov_{pol}.npy').astype(np.float64)
        nX, nOff = H.ndcg(X), H.ndcg(Xoff)
        r = dict(feeds=int(m.sum()), covered_rows=float(cov[np.repeat(m, H.M)].mean()))
        r['x2_vs_control'] = mean_se(nX - nC, m)
        vA = {w: H.ndcg(C + w * adj) for w in GRID}
        r['adj_over_control'] = honest(H, vA, nC, m)
        r['adj_best_fixed'] = max(((w, float((vA[w] - nC)[m].mean())) for w in GRID), key=lambda t: t[1])
        nocov = m & (np.bincount(H.code, cov, minlength=H.n) == 0)
        r['p3_off_vs_control'] = mean_se(nOff - nC, m)
        r['p3_off_vs_control_no_covered_row'] = mean_se(nOff - nC, nocov) if nocov.sum() > 50 else None
        r['p3_feeds_without_covered_row'] = int(nocov.sum())
        print(f'\n=== {pol}-like horizon: {r["feeds"]} feeds with room, covered rows {r["covered_rows"]:.4f}')
        print(f'  members with X2 - control            {r["x2_vs_control"][0]:+.5f} +- {r["x2_vs_control"][1]:.5f}')
        print(
            f'  control + w * adj - control (honest)  {r["adj_over_control"][0]:+.5f} ({r["adj_over_control"][1]}/6; w {r["adj_over_control"][2]}); best fixed w {r["adj_best_fixed"][0]}: {r["adj_best_fixed"][1]:+.5f}'
        )
        if a.layer:
            L = np.load(Path(a.layer) / f'hold_layer_{pol}.npy').astype(np.float64)
            vL = {w: H.ndcg(C + w * L) for w in GRID}
            r['layer_over_control'] = honest(H, vL, nC, m)
            r['layer_best_fixed'] = max(((w, float((vL[w] - nC)[m].mean())) for w in GRID), key=lambda t: t[1])

            p1, p2 = [], []
            for i, h in enumerate(H.halves):
                fit, rd = m & h, m & H.halves[i ^ 1]
                wl = max(vL, key=lambda k: vL[k][fit].mean())
                wa = max(vA, key=lambda k: vA[k][fit].mean())
                p1.append(float((nX - vL[wl])[rd].mean()))
                p2.append(float((vA[wa] - vL[wl])[rd].mean()))
            wl = r['layer_best_fixed'][0]
            r['P1'] = (float(np.mean(p1)), sum(v > 0 for v in p1), mean_se(nX - vL[wl], m)[1])
            r['P2'] = (float(np.mean(p2)), sum(v > 0 for v in p2), mean_se(vA[r['adj_best_fixed'][0]] - vL[wl], m)[1])
            ok1 &= r['P1'][0] >= 0.0010
            ok2 &= r['P2'][0] >= 0.0005
            print(
                f'  control + w * layer - control (honest) {r["layer_over_control"][0]:+.5f} ({r["layer_over_control"][1]}/6); best fixed w {r["layer_best_fixed"][0]}: {r["layer_best_fixed"][1]:+.5f}'
            )
            print(
                f'  P1 input against layer                {r["P1"][0]:+.5f} +- {r["P1"][2]:.5f} ({r["P1"][1]}/6)   rule >= +0.0010'
            )
            print(
                f'  P2 layer from the network             {r["P2"][0]:+.5f} +- {r["P2"][2]:.5f} ({r["P2"][1]}/6)   rule >= +0.0005'
            )
        print(
            f'  P3 X2 switched off - control          {r["p3_off_vs_control"][0]:+.5f} +- {r["p3_off_vs_control"][1]:.5f}'
            + (
                f'; on {r["p3_feeds_without_covered_row"]} feeds without a covered row {r["p3_off_vs_control_no_covered_row"][0]:+.5f} +- {r["p3_off_vs_control_no_covered_row"][1]:.5f}'
                if r['p3_off_vs_control_no_covered_row']
                else ''
            )
        )
        rep[pol] = r
    if a.layer and xs:
        rep['P1_pass'], rep['P2_pass'] = bool(ok1), bool(ok2)
        print(f'\nRULES: P1 {"PASS" if ok1 else "not passed"}, P2 {"PASS" if ok2 else "not passed"}')
    if a.out:
        Path(a.out).write_text(
            json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
        )


if __name__ == '__main__':
    main()
