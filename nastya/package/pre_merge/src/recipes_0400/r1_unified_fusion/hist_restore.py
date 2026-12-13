from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def build_train_item_to_eidx(store: Path, train_tags: list[str]) -> tuple[np.ndarray, np.ndarray]:
    ids_list, eidx_list = [], []
    for t in train_tags:
        p = store / t
        with np.load(p / 'cand.npz') as c:
            e = c['eidx'].astype(np.int32)
            ok = e >= 0
            if ok.any():
                ids_list.append(c['item'][ok].astype(np.int64))
                eidx_list.append(e[ok])
        if (p / 'hitem.npy').exists():
            hi = np.load(p / 'hitem.npy').astype(np.int64)
            with np.load(p / 'hist.npz') as h:
                he = h['eidx'].astype(np.int32)
            ok = (he >= 0) & (hi > 0)
            if ok.any():
                ids_list.append(hi[ok])
                eidx_list.append(he[ok])
    if not ids_list:
        return np.zeros(0, np.int64), np.zeros(0, np.int32)
    all_ids = np.concatenate(ids_list)
    all_e = np.concatenate(eidx_list)
    order = np.argsort(all_ids, kind='mergesort')
    all_ids, all_e = all_ids[order], all_e[order]
    uniq, first = np.unique(all_ids, return_index=True)
    return uniq, all_e[first]


def build_hist_restore_maps(store: Path, train_tags: list[str], out_dir: Path) -> dict:
    """Build restoration maps (pos -> train_eidx) for val and test history events with eidx == -1."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    uniq_id, train_eidx = build_train_item_to_eidx(store, train_tags)
    stats = {'train_indexed_items': int(len(uniq_id)), 'splits': {}}

    for split in ('val', 'test'):
        p = store / split
        with np.load(p / 'hist.npz') as h:
            he = h['eidx'].astype(np.int32)
        hi = np.load(p / 'hitem.npy').astype(np.int64)
        miss = np.flatnonzero((he < 0) & (hi > 0))
        if len(miss) and len(uniq_id):
            miss_ids = hi[miss]
            j = np.searchsorted(uniq_id, miss_ids)
            hit = (j < len(uniq_id)) & (uniq_id[np.minimum(j, len(uniq_id) - 1)] == miss_ids)
            pos = miss[hit].astype(np.int64)
            rest_e = train_eidx[j[hit]].astype(np.int32)
        else:
            pos = np.zeros(0, np.int64)
            rest_e = np.zeros(0, np.int32)
        np.savez(out_dir / f'{split}.npz', pos=pos, train_eidx=rest_e)
        n_miss = int((he < 0).sum())
        stats['splits'][split] = {
            'total_hist': int(len(he)),
            'missing_eidx': n_miss,
            'restored': int(len(pos)),
            'restored_share_of_missing': round(float(len(pos) / max(n_miss, 1)), 4),
        }
    (out_dir / 'restore_meta.json').write_text(json.dumps(stats, indent=2))
    return stats


def apply_hist_restore(h_eidx: np.ndarray, restore_npz: Path, train_emb_offset: int) -> np.ndarray:
    """Apply saved restoration map to a split's history eidx array (pointing into unified Tables.E)."""
    out = np.array(h_eidx, dtype=np.int32, copy=True)
    if not restore_npz.exists():
        return out
    with np.load(restore_npz) as z:
        pos = z['pos'].astype(np.int64)
        te = z['train_eidx'].astype(np.int32)
    if len(pos):
        out[pos] = te + int(train_emb_offset)
    return out
