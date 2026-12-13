from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np

PHASE0_SRC = Path('runs/prism_phase0/src')
if str(PHASE0_SRC) not in sys.path:
    sys.path.insert(0, str(PHASE0_SRC))

from common import within_feed_auc, within_feed_cat_auc
from data_union import STORE_ROOT, UnionShard
from prism_physics import P0_OUT, exact_ndcg_pessimistic, log, upload_p1

P1_OUT = Path('runs/prism_phase1/out')


def z_per_feed(scores: np.ndarray, c_off: np.ndarray) -> np.ndarray:
    out = np.zeros_like(scores, dtype=np.float32)
    for f in range(len(c_off) - 1):
        a, b = int(c_off[f]), int(c_off[f + 1])
        if b <= a:
            continue
        s = scores[a:b]
        sd = float(s.std())
        out[a:b] = (s - float(s.mean())) / max(sd, 1e-4)
    return out


def feed_corr(a: np.ndarray, b: np.ndarray, c_off: np.ndarray) -> float:
    za = z_per_feed(a, c_off)
    zb = z_per_feed(b, c_off)
    return float(np.corrcoef(za, zb)[0, 1])


def main() -> None:
    sum_dir = P1_OUT / 'summary'
    sum_dir.mkdir(parents=True, exist_ok=True)

    val_sh = UnionShard(STORE_ROOT / 'val', 'val', horizon='k7', is_train=False)
    c_off = val_sh.c_off
    h_off = val_sh.h_off
    tgt = val_sh.c_tgt
    c_cat = val_sh.c_cat

    cold_z = np.load(P0_OUT / 'val_cold_mask.npz')
    cold_strict = cold_z['cold_strict']
    nohist_cat = np.zeros(len(tgt), dtype=bool)
    for f in range(len(c_off) - 1):
        ca, cb = int(c_off[f]), int(c_off[f + 1])
        ha, hb = int(h_off[f]), int(h_off[f + 1])
        uhc = np.unique(val_sh.h_cat[ha:hb])
        nohist_cat[ca:cb] = ~np.isin(c_cat[ca:cb], uhc)

    models = ['pairedge_v6', 'paretoconv', 'avibe_top24']
    avail = [m for m in models if (P1_OUT / m / 'val_k7.npy').exists()]
    log(f'Evaluating Phase 1 models: {avail}')

    report: Dict[str, object] = {'models': {}, 'pairwise_corr_k7': {}, 'blends': {}}
    preds_k4: Dict[str, np.ndarray] = {}
    preds_k7: Dict[str, np.ndarray] = {}
    preds_fr: Dict[str, np.ndarray] = {}
    preds_te: Dict[str, np.ndarray] = {}

    for m in avail:
        d = P1_OUT / m
        fr = np.load(d / 'val_fresh.npy')
        k4 = np.load(d / 'val_k4.npy')
        k7 = np.load(d / 'val_k7.npy')
        preds_fr[m], preds_k4[m], preds_k7[m] = fr, k4, k7
        if (d / 'test.npy').exists():
            preds_te[m] = np.load(d / 'test.npy')
        res = {
            'ndcg_fresh': round(exact_ndcg_pessimistic(fr, tgt, c_off), 5),
            'ndcg_k4': round(exact_ndcg_pessimistic(k4, tgt, c_off), 5),
            'ndcg_k7': round(exact_ndcg_pessimistic(k7, tgt, c_off), 5),
            'wcat_auc_k7_ALL': round(within_feed_cat_auc(k7, tgt, c_cat, c_off)[0], 5),
            'wcat_auc_k7_COLD': round(within_feed_cat_auc(k7, tgt, c_cat, c_off, mask=cold_strict)[0], 5),
            'wf_auc_k7_nohist_cat': round(within_feed_auc(k7, tgt, c_off, mask=nohist_cat)[0], 5),
        }
        report['models'][m] = res
        log(
            f'  [{m:14s}] fresh={res["ndcg_fresh"]:.5f} k4={res["ndcg_k4"]:.5f} k7={res["ndcg_k7"]:.5f} | wcat_COLD={res["wcat_auc_k7_COLD"]:.5f}'
        )

    for i, m1 in enumerate(avail):
        for m2 in avail[i + 1 :]:
            r = round(feed_corr(preds_k7[m1], preds_k7[m2], c_off), 4)
            report['pairwise_corr_k7'][f'{m1}_vs_{m2}'] = r
            log(f'  corr_k7({m1}, {m2}) = {r:.4f}')

    if len(avail) >= 2:
        zf_fr = {m: z_per_feed(preds_fr[m], c_off) for m in avail}
        zf_k4 = {m: z_per_feed(preds_k4[m], c_off) for m in avail}
        zf_k7 = {m: z_per_feed(preds_k7[m], c_off) for m in avail}

        cand_weights = []
        if 'pairedge_v6' in avail and 'paretoconv' in avail:
            for w_pe in (0.4, 0.5, 0.6, 0.7):
                cand_weights.append(
                    (f'pe{int(w_pe * 100)}_pc{int((1 - w_pe) * 100)}', {'pairedge_v6': w_pe, 'paretoconv': 1.0 - w_pe})
                )
        if len(avail) == 3:
            for w_av in (0.10, 0.20, 0.30, 0.40):
                rem = 1.0 - w_av
                cand_weights.append(
                    (
                        f'all3_av{int(w_av * 100)}',
                        {'pairedge_v6': 0.55 * rem, 'paretoconv': 0.45 * rem, 'avibe_top24': w_av},
                    )
                )

        best_b_name, best_b_score, best_w = '', -1.0, {}
        for nm, ws in cand_weights:
            b_fr = sum(w * zf_fr[m] for m, w in ws.items())
            b_k4 = sum(w * zf_k4[m] for m, w in ws.items())
            b_k7 = sum(w * zf_k7[m] for m, w in ws.items())
            nf = exact_ndcg_pessimistic(b_fr, tgt, c_off)
            n4 = exact_ndcg_pessimistic(b_k4, tgt, c_off)
            n7 = exact_ndcg_pessimistic(b_k7, tgt, c_off)
            report['blends'][nm] = {
                'weights': ws,
                'ndcg_fresh': round(nf, 5),
                'ndcg_k4': round(n4, 5),
                'ndcg_k7': round(n7, 5),
                'mean_k4k7': round(0.5 * (n4 + n7), 5),
            }
            log(f'  [blend {nm:14s}] fresh={nf:.5f} k4={n4:.5f} k7={n7:.5f} mean_k4k7={0.5 * (n4 + n7):.5f}')
            if 0.5 * (n4 + n7) > best_b_score:
                best_b_score = 0.5 * (n4 + n7)
                best_b_name = nm
                best_w = ws

        if best_w:
            np.save(
                sum_dir / 'prism_phase1_blend_val_fresh.npy',
                sum(w * zf_fr[m] for m, w in best_w.items()).astype(np.float32),
            )
            np.save(
                sum_dir / 'prism_phase1_blend_val_k4.npy',
                sum(w * zf_k4[m] for m, w in best_w.items()).astype(np.float32),
            )
            np.save(
                sum_dir / 'prism_phase1_blend_val_k7.npy',
                sum(w * zf_k7[m] for m, w in best_w.items()).astype(np.float32),
            )
            if all(m in preds_te for m in best_w):
                te_sh = UnionShard(STORE_ROOT / 'test', 'test', horizon='test', is_train=False)
                b_te = sum(w * z_per_feed(preds_te[m], te_sh.c_off) for m, w in best_w.items()).astype(np.float32)
                np.save(sum_dir / 'prism_phase1_blend_test.npy', b_te)
            report['best_blend'] = {'name': best_b_name, 'weights': best_w, 'mean_k4k7': round(best_b_score, 5)}

    (sum_dir / 'phase1_summary_audit.json').write_text(json.dumps(report, indent=2))
    upload_p1(sum_dir, 'summary')
    log('Phase 1 unified summary audit COMPLETE!')


if __name__ == '__main__':
    main()
