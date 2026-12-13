from __future__ import annotations

import os
import argparse
import gc
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from ln import data as LN_D
from recipes_0400.r1_unified_fusion.agepop_12d import CausalAgePopTable
from recipes_0400.v2_0406.module_b_hstu_rankformer import build_v2_model
from recipes_0400.v2_0406.train_v2 import N_V3_FEATURES, PairConcatView, SplitMmapConcat, predict_split_v2_fp32
from recipes_0400.v4_0410.apex_ranker_v4 import ApexRankerV4


MODEL_SPECS = {
    'joint_v2_s84': ('v2', 'joint_v2', 384, False, False, False, False, 'run_joint_v2_s84/out/best_joint_v2_s84.pt'),
    'xdec_v2_s83': ('v2', 'xdec_v2', 384, False, False, False, False, 'run_xdec_v2_s83/out/best_xdec_v2_s83.pt'),
    'joint_v3_pal_s85': (
        'v2',
        'joint_v2',
        384,
        True,
        True,
        False,
        False,
        'run_joint_v3_pal_s85/out/best_joint_v3_pal_s85.pt',
    ),
    'xdec_v3_pal_s85': (
        'v2',
        'xdec_v2',
        384,
        True,
        True,
        False,
        False,
        'run_xdec_v3_pal_s85/out/best_xdec_v3_pal_s85.pt',
    ),
    'hstu_rf_s82': ('v2', 'hstu_rf', 384, False, False, False, False, 'run_hstu_rf_s82/out/best_hstu_rf_s82.pt'),
    'long_m100_joint_s84': (
        'v2',
        'joint_v2',
        384,
        False,
        False,
        False,
        False,
        'run_long_m100_joint_v2_s84/out/best_long_m100_joint_v2_s84.pt',
    ),
    'rand_ft_joint_s84': (
        'v2',
        'joint_v2',
        384,
        False,
        False,
        False,
        False,
        'run_rand_ft_joint_v2_s84/out/best_rand_ft_joint_v2_s84.pt',
    ),
    'apex_v4_sfr_diff_s95': (
        'v4',
        'apex_v4',
        384,
        True,
        True,
        True,
        True,
        'run_apex_v4_sfr_diff_s95/out/best_apex_v4_sfr_diff_s95.pt',
    ),
}


def _load_model(tag: str, ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, bool, bool]:
    kind, arch, d, v3_f, pal, sfr, diff_h, _ = MODEL_SPECS[tag]
    v3_dim = N_V3_FEATURES if v3_f else 0
    if kind == 'v4':
        model = ApexRankerV4(
            d=d,
            heads=8,
            n_hist_layers=2,
            n_main_layers=4,
            retr_k=16,
            dropout=0.05,
            v3_dim=v3_dim,
            pal_pos_bias=pal,
            sfr=sfr,
            diff_head=diff_h,
        ).to(device)
    else:
        model = build_v2_model(arch, d=d, v3_dim=v3_dim, pal_pos_bias=pal).to(device)
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, v3_f, sfr


def _ensure_ckpt(tag: str, ckpt_cache: Path, gdrive_root: str, local_out_root: Path) -> Path:
    rel = MODEL_SPECS[tag][-1]
    local_candidate = local_out_root / rel
    if local_candidate.exists() and local_candidate.stat().st_size > 1_000_000:
        return local_candidate
    dst = ckpt_cache / Path(rel).name
    if dst.exists() and dst.stat().st_size > 1_000_000:
        return dst
    ckpt_cache.mkdir(parents=True, exist_ok=True)
    src = f'{gdrive_root.rstrip("/")}/{rel}'
    print(f'[hold_e11] Pulling {src} -> {dst}...', flush=True)
    subprocess.run(['rclone', 'copyto', src, str(dst)], check=True, timeout=300)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--store', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--gdrive-root', default='gdrive:avito_s10_v2')
    ap.add_argument('--gdrive-out', default='gdrive:avito_s10_v2/hold_e11_oof')
    ap.add_argument('--local-out-root', default=os.path.join(os.environ.get('TMP_ROOT', 'tmp'), 'avito_v2/out'))
    ap.add_argument(
        '--tags', default='joint_v2_s84,xdec_v2_s83,joint_v3_pal_s85,xdec_v3_pal_s85,hstu_rf_s82,apex_v4_sfr_diff_s95'
    )
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    data_dir = Path(args.data)
    store = Path(args.store)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_cache = out_dir / '_ckpts'
    tags = [t.strip() for t in args.tags.split(',') if t.strip()]
    all_tr_tags = LN_D.train_tags()

    need_tags = []
    for tag in tags:
        p_on = out_dir / f'{tag}_hold_e11.parquet'
        p_off = out_dir / f'{tag}_hold_e11_x2off.parquet'
        if p_on.exists() and p_off.exists():
            print(f'[hold_e11] Skip {tag} (already exists)', flush=True)
        else:
            need_tags.append(tag)

    meta_path = out_dir / 'hold_e11_meta.npz'
    need_meta = not meta_path.exists()
    if not need_tags and not need_meta:
        print('[hold_e11] Everything already exported!', flush=True)
        return

    need_pop = any(not MODEL_SPECS[t][5] for t in need_tags)
    hold_pop_by_split: dict[str, np.ndarray] = {}
    rng = np.random.default_rng(42)
    if need_pop:
        print(
            '[hold_e11] Phase 1: Collecting hold_e11 unique items & building filtered CausalAgePopTable (<4 GiB RAM)...',
            flush=True,
        )
        hold_item_chunks = []
        for tr_tag in all_tr_tags:
            hold_idx = np.flatnonzero(np.load(store / tr_tag / 'hold_e11.npy').astype(bool))
            if len(hold_idx) == 0:
                continue
            with np.load(store / tr_tag / 'feeds.npz') as f:
                c_off = f['c_off']
            with np.load(store / tr_tag / 'cand.npz') as cd:
                items_all = cd['item']
            hold_item_chunks.append(np.concatenate([items_all[int(c_off[fi]) : int(c_off[fi + 1])] for fi in hold_idx]))
        hold_uniq_items = np.unique(np.concatenate(hold_item_chunks).astype(np.int64))
        del hold_item_chunks
        print(f'[hold_e11] Phase 1: {len(hold_uniq_items):,} unique hold_e11 items (bit-exact filter)', flush=True)
        pop_tbl = CausalAgePopTable(store, all_tr_tags, allowed_items=hold_uniq_items)
        for tr_tag in all_tr_tags:
            hold_idx = np.flatnonzero(np.load(store / tr_tag / 'hold_e11.npy').astype(bool))
            if len(hold_idx) == 0:
                continue
            with np.load(store / tr_tag / 'feeds.npz') as f:
                c_off = f['c_off']
                ts = f['ts']
            with np.load(store / tr_tag / 'cand.npz') as cd:
                items_all = cd['item']
            sub_items = np.concatenate([items_all[int(c_off[fi]) : int(c_off[fi + 1])] for fi in hold_idx])
            sub_lens = np.array([int(c_off[fi + 1]) - int(c_off[fi]) for fi in hold_idx], dtype=np.int64)
            sub_off = np.r_[0, np.cumsum(sub_lens)]
            sub_day = LN_D.moscow_day(ts[hold_idx])
            hold_pop_by_split[tr_tag] = pop_tbl.lookup(sub_items, sub_day, sub_off, sample_lag_rng=rng).astype(
                np.float16
            )
        del pop_tbl
        gc.collect()
        print(
            f'[hold_e11] Phase 1 done: extracted hold_pop for {len(hold_pop_by_split)} splits & freed CausalAgePopTable.',
            flush=True,
        )

    print('[hold_e11] Phase 2: Loading embedding tables (CPU) and models (GPU)...', flush=True)
    tables = LN_D.Tables(data_dir, ['train'], device=torch.device('cpu'))
    loaded = {}
    for tag in need_tags:
        ckpt_p = _ensure_ckpt(tag, ckpt_cache, args.gdrive_root, Path(args.local_out_root))
        loaded[tag] = _load_model(tag, ckpt_p, device)
        print(f'[hold_e11] Loaded {tag} from {ckpt_p.name}', flush=True)

    dfs_on = {tag: [] for tag in loaded}
    dfs_off = {tag: [] for tag in loaded}
    meta_parts = {
        k: []
        for k in ('feed_id', 'user_id', 'ts', 'M', 'H', 'item', 'tgt', 'cat', 'f', 'eidx', 'h_eidx', 'h_cat', 'h_type')
    }

    for si, tr_tag in enumerate(all_tr_tags):
        hold_m = np.load(store / tr_tag / 'hold_e11.npy').astype(bool)
        hold_idx = np.flatnonzero(hold_m)
        if len(hold_idx) == 0:
            continue
        ts1 = time.time()
        sp = LN_D.Split(store, [tr_tag], tables.off['train'], torch.device('cpu'), with_items=True, with_hitem=False)

        if need_meta:
            h_off_np = np.r_[0, np.cumsum(sp.H_np).astype(np.int64)]
            meta_parts['feed_id'].append(sp.feed_id[hold_idx])
            meta_parts['user_id'].append(sp.user_id[hold_idx])
            meta_parts['ts'].append(sp.ts[hold_idx])
            meta_parts['M'].append(sp.M_np[hold_idx])
            meta_parts['H'].append(sp.H_np[hold_idx])
            for fi in hold_idx:
                a, b = int(sp.c_off_np[fi]), int(sp.c_off_np[fi + 1])
                ha, hb = int(h_off_np[fi]), int(h_off_np[fi + 1])
                meta_parts['item'].append(sp.item[a:b])
                meta_parts['tgt'].append(sp.c_tgt[a:b].numpy().astype(np.int8))
                meta_parts['cat'].append(sp.c_cat[a:b].numpy().astype(np.int16))
                meta_parts['f'].append(sp.c_f[a:b].numpy().astype(np.float32))
                meta_parts['eidx'].append(sp.c_eidx[a:b].numpy().astype(np.int32))
                meta_parts['h_eidx'].append(sp.h_eidx[ha:hb].numpy().astype(np.int32))
                meta_parts['h_cat'].append(sp.h_cat[ha:hb].numpy().astype(np.int16))
                meta_parts['h_type'].append(sp.h_typ[ha:hb].numpy().astype(np.int8))

        if loaded:
            sp_pop = None
            if tr_tag in hold_pop_by_split:
                sp_pop = np.zeros((sp.nc, 12), dtype=np.float16)
                sub_p = hold_pop_by_split.pop(tr_tag)
                cur = 0
                for fi in hold_idx:
                    a, b = int(sp.c_off_np[fi]), int(sp.c_off_np[fi + 1])
                    m = b - a
                    sp_pop[a:b] = sub_p[cur : cur + m]
                    cur += m
            sp_x2 = SplitMmapConcat([store / tr_tag / 'xcand_x2ext_e0.npy'])
            sp_moda = SplitMmapConcat([store / tr_tag / 'modA_v2_e0.npy'])
            sp_cf = SplitMmapConcat([store / tr_tag / 'xcand_cf18.npy'])
            sp_v3 = PairConcatView(
                SplitMmapConcat([store / tr_tag / 'f5_hawkes_28d_e0.npy']),
                SplitMmapConcat([store / tr_tag / 'svd64_16d.npy']),
            )
            for tag, (model, v3_f, sfr) in loaded.items():
                p_arr = None if sfr else sp_pop
                v3_arr = sp_v3 if v3_f else None
                d_on = predict_split_v2_fp32(
                    model,
                    sp,
                    tables,
                    dom_val=1.0,
                    pop_arr=p_arr,
                    x2_arr=sp_x2,
                    cf_arr=sp_cf,
                    moda_arr=sp_moda,
                    v3_arr=v3_arr,
                    device=device,
                    feed_indices=hold_idx,
                )
                d_off = predict_split_v2_fp32(
                    model,
                    sp,
                    tables,
                    dom_val=1.0,
                    pop_arr=p_arr,
                    x2_arr=sp_x2,
                    cf_arr=sp_cf,
                    moda_arr=sp_moda,
                    v3_arr=v3_arr,
                    device=device,
                    x2_off_mode='full',
                    feed_indices=hold_idx,
                )
                dfs_on[tag].append(d_on)
                dfs_off[tag].append(d_off)

        del sp
        gc.collect()
        print(
            f'  [{si + 1:2d}/{len(all_tr_tags)}] {tr_tag}: {len(hold_idx)} hold_e11 feeds in {time.time() - ts1:.1f}s',
            flush=True,
        )

    if need_meta:
        M_all = np.concatenate(meta_parts['M']).astype(np.int64)
        H_all = np.concatenate(meta_parts['H']).astype(np.int64)
        np.savez(
            meta_path,
            feed_id=np.concatenate(meta_parts['feed_id']),
            user_id=np.concatenate(meta_parts['user_id']),
            ts=np.concatenate(meta_parts['ts']),
            M=M_all,
            H=H_all,
            c_off=np.r_[0, np.cumsum(M_all)],
            h_off=np.r_[0, np.cumsum(H_all)],
            item=np.concatenate(meta_parts['item']),
            tgt=np.concatenate(meta_parts['tgt']),
            cat=np.concatenate(meta_parts['cat']),
            f=np.vstack(meta_parts['f']),
            eidx=np.concatenate(meta_parts['eidx']),
            h_eidx=np.concatenate(meta_parts['h_eidx']),
            h_cat=np.concatenate(meta_parts['h_cat']),
            h_type=np.concatenate(meta_parts['h_type']),
        )
        print(f'[hold_e11] Saved meta: {meta_path} ({len(M_all)} feeds, {int(M_all.sum())} rows)', flush=True)

    for tag in loaded:
        df_on = pl.concat(dfs_on[tag], how='vertical')
        df_off = pl.concat(dfs_off[tag], how='vertical')
        df_on.write_parquet(out_dir / f'{tag}_hold_e11.parquet')
        df_off.write_parquet(out_dir / f'{tag}_hold_e11_x2off.parquet')
        print(f'[hold_e11] Saved {tag}: on={df_on.height}, off={df_off.height}', flush=True)

    if args.gdrive_out:
        subprocess.run(
            ['rclone', 'copy', str(out_dir), args.gdrive_out, '--exclude', '_ckpts/**', '--transfers', '4'], check=False
        )
    print(f'[hold_e11] ALL DONE in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
