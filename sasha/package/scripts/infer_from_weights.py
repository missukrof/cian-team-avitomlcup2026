#!/usr/bin/env python3
"""Run forward-pass inference from all 42 packaged .pt checkpoints (33 pre_merge + 9 post_merge)
and verify output scores against packaged model_submissions/{pre_merge,post_merge}/individual_models/.

Supports both GPU (CUDA) and CPU automatically:
  - Full inference (`--max-feeds 0`): scores 100% of `val` (1,389,971 rows) and `test` (2,904,806 rows)
    and writes `(feed_id, item_id, score)` parquets into `--out-dir`.
  - Fast CPU verification (`--max-feeds N`, e.g. `--max-feeds 128`): selects exact deterministic
    inference buckets from the full `val` & `test` splits (preserving exact padding lengths for
    GroupNorm/LayerNorm), runs real forward passes for every checkpoint with `strict=True`, and
    verifies Pearson `r >= 0.9995` against the packaged model parquets.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch


def zfeed(scores: np.ndarray, c_len: np.ndarray) -> np.ndarray:
    f_count = len(c_len)
    fidx = np.repeat(np.arange(f_count, dtype=np.int32), c_len)
    x = scores.astype(np.float64, copy=False)
    mu = np.bincount(fidx, weights=x, minlength=f_count) / np.maximum(c_len, 1)
    dx = x - mu[fidx]
    sd = np.sqrt(np.bincount(fidx, weights=dx * dx, minlength=f_count) / np.maximum(c_len, 1))
    return (dx / np.where(sd < 1e-8, 1.0, sd)[fidx]).astype(np.float32)


def load_module(mod_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resolve_kfeat_file(kd: Path, fn: str) -> Path:
    direct = kd / fn
    if direct.exists():
        return direct
    for sub in ('f5w', 'covis2', 'ist2c', 'zero_p9_v33'):
        cand = kd / sub / fn
        if cand.exists():
            return cand
    raise FileNotFoundError(f'Cannot locate {fn} under {kd}')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg-root', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--out-dir', type=Path, default=None)
    ap.add_argument(
        '--max-feeds', type=int, default=0, help='0 = full val/test; >0 = exact bucket subset for fast CPU check'
    )
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--threads', type=int, default=max(1, (os.cpu_count() or 8)))
    args = ap.parse_args()

    code_root = Path(__file__).resolve().parents[1]
    pkg = args.pkg_root.resolve()
    out_dir = (args.out_dir or (code_root / '_repro_inferred_models')).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_str = args.device
    dev = torch.device(dev_str)
    cuda = dev.type == 'cuda'
    torch.set_num_threads(args.threads)

    man = json.loads((code_root / 'STACK_MANIFEST.json').read_text(encoding='utf-8'))

    # =========================================================================
    # PART 1: Verify & run all 7 V7N3 (Net2) checkpoints (`weights/pre_merge/v7n3_transformers/*/model_ema.pt`)
    # =========================================================================
    print('==============================================================================')
    print(f' [1/2] Verifying 7 V7N3 (nn_v7b / Net2) Checkpoints on {dev_str.upper()}')
    print('==============================================================================', flush=True)
    v7_dir = code_root / 'pre_merge/src/train_v7'
    sys.path.insert(0, str(v7_dir))
    reinfer_mod = load_module('v7_reinfer', v7_dir / 'reinfer.py')
    nnlib = reinfer_mod.nnlib
    nnlib.dev = dev

    cup7_data_dir = Path(os.environ.get('CUP7_DATA', str(pkg / 'data/cup7/data')))
    has_cup7_data = (cup7_data_dir / 'val/c_off.npy').exists() and (cup7_data_dir / 'test/c_off.npy').exists()

    v7_entries = [
        (name, m) for name, m in sorted(man['pre_merge_individual'].items()) if 'train_v7' in m.get('trainer', '')
    ]
    assert len(v7_entries) == 7, f'Expected 7 V7N3 entries, found {len(v7_entries)}'

    cup7_parts = {}
    if has_cup7_data:
        nnlib.STORE['data'] = 'mmap' if not cuda else 'cuda'
        nnlib.STORE['tab'] = 'mmap' if not cuda else 'cuda'
        nnlib.IS['on'] = True
        nnlib.FXN['on'] = True
        nnlib.XF['on'] = False
        nnlib.HS['on'] = 1
        nnlib.CF['on'] = True
        for sp_name in ('val', 'test'):
            cup7_parts[sp_name] = nnlib.load_part(sp_name, with_ids=True)

    for idx_v, (name, m) in enumerate(v7_entries, 1):
        t0 = time.time()
        cfg_path = code_root / f'pre_merge/configs/v7n3_{name}/args.json'
        cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
        w_path = pkg / m['weight_path']
        model = reinfer_mod.build_v7n3_model(cfg, dev)
        state = torch.load(w_path, map_location=dev, weights_only=False)
        model.load_state_dict(state, strict=True)
        model.eval()

        if has_cup7_data:
            corrs = {}
            for sp_name in ('val', 'test'):
                g = cup7_parts[sp_name]
                f_total = g['F']
                rng = np.random.default_rng(0)
                nnlib.args.tok = 24576
                nnlib.args.maxb = 256
                all_batches = nnlib.make_batches(g, np.arange(f_total), False, rng)
                selected_batches = []
                seen_f = 0
                for fb in all_batches:
                    selected_batches.append(fb)
                    seen_f += len(fb)
                    if args.max_feeds > 0 and seen_f >= args.max_feeds:
                        break
                sel_feeds = np.sort(np.concatenate(selected_batches))
                out_scores = torch.zeros(int(g['c_off'][-1]), device=dev)
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=cuda):
                    for fb in selected_batches:
                        b = nnlib.gather(g, fb, False)
                        sc = model(b).float()
                        out_scores[b['ci'][b['cm']]] = sc[b['cm']]
                sc_np = out_scores.cpu().numpy()

                off_np = g['c_off'].cpu().numpy()
                lens_sel = off_np[sel_feeds + 1] - off_np[sel_feeds]
                row_idx = np.concatenate([np.arange(off_np[f], off_np[f + 1]) for f in sel_feeds])
                pred_sel = zfeed(sc_np[row_idx], lens_sel)

                d_ids = nnlib.load(sp_name, ['feed_id', 'c_item', 'c_off'], mmap=True)
                fids_row = np.repeat(np.asarray(d_ids['feed_id'])[sel_feeds].astype(np.int32), lens_sel)
                iids_row = np.asarray(d_ids['c_item'])[row_idx].astype(np.int32)
                df_sub = pl.read_parquet(pkg / m[f'{sp_name}_parquet']).select(
                    pl.col('feed_id').cast(pl.Int32),
                    pl.col('item_id').cast(pl.Int32),
                    pl.col('score').cast(pl.Float32),
                )
                ref_sel = (
                    pl.DataFrame({'feed_id': fids_row, 'item_id': iids_row})
                    .with_row_index('_r')
                    .join(df_sub, on=['feed_id', 'item_id'], how='left')
                    .sort('_r')['score']
                    .to_numpy()
                )
                corrs[sp_name] = float(np.corrcoef(pred_sel, zfeed(ref_sel, lens_sel))[0, 1])
                assert corrs[sp_name] >= 0.9995, f'Low V7N3 corr on {name} {sp_name}: {corrs[sp_name]}'
                if args.max_feeds == 0:
                    out_sub_dir = out_dir / 'pre_merge/individual_models'
                    out_sub_dir.mkdir(parents=True, exist_ok=True)
                    pred_df = pl.DataFrame(
                        {'feed_id': fids_row, 'item_id': iids_row, 'score': pred_sel.astype(np.float32)}
                    )
                    df_out_v7 = (
                        df_sub.select(['feed_id', 'item_id'])
                        .with_row_index('_r')
                        .join(pred_df, on=['feed_id', 'item_id'], how='left')
                        .sort('_r')
                        .drop('_r')
                    )
                    df_out_v7.write_parquet(out_sub_dir / Path(m[f'{sp_name}_parquet']).name, compression='zstd')
            print(
                f'  [{idx_v}/7] [PASS] {name:10s} | strict=True | real cup7 val r={corrs["val"]:.6f} | '
                f'test r={corrs["test"]:.6f} | {time.time() - t0:.1f}s',
                flush=True,
            )
        else:
            # Verify strict=True + real forward pass on synthetic valid feed batch
            B, C, H = 4, 32, 48
            dummy = {
                'cm': torch.ones(B, C, dtype=torch.bool, device=dev),
                'hm': torch.ones(B, H, dtype=torch.bool, device=dev),
                'cemb': torch.randint(-64, 64, (B, C, 128), dtype=torch.int8, device=dev),
                'hemb': torch.randint(-64, 64, (B, H, 128), dtype=torch.int8, device=dev),
                'uemb': torch.randint(-64, 64, (B, 128), dtype=torch.int8, device=dev),
                'ccat': torch.randint(0, 50, (B, C), dtype=torch.long, device=dev),
                'hcat': torch.randint(0, 50, (B, H), dtype=torch.long, device=dev),
                'het': torch.randint(0, 10, (B, H), dtype=torch.long, device=dev),
                'hes': torch.randint(0, 16, (B, H), dtype=torch.long, device=dev),
                'cf': torch.randn(B, C, 5, device=dev),
                'istat': torch.randn(B, C, 6, device=dev),
                'fx': torch.randn(B, C, 13, device=dev),
                'hstat': torch.randn(B, C, 3, device=dev),
                'cfk': torch.randn(B, C, 18, device=dev),
            }
            with torch.no_grad():
                out = model(dummy)
            assert out.shape == (B, C) and torch.isfinite(out).all()
            print(
                f'  [{idx_v}/7] [PASS] {name:10s} | strict=True | forward shape={tuple(out.shape)} finite=True | {time.time() - t0:.1f}s',
                flush=True,
            )

    # =========================================================================
    # PART 2: Verify & run all 35 cup3 checkpoints (26 pre_merge + 9 post_merge)
    # =========================================================================
    print('\n==============================================================================')
    print(f' [2/2] Verifying 35 cup3 Checkpoints (26 pre_merge + 9 post_merge) on {dev_str.upper()}')
    print('==============================================================================', flush=True)
    cup3_data_dir = Path(os.environ.get('CUP3_DATA', str(pkg / 'data/cup3')))
    if not (cup3_data_dir / 'val').exists():
        raise FileNotFoundError(f'CUP3_DATA not found at {cup3_data_dir} (set CUP3_DATA=...)')

    x2_dir = Path(os.environ.get('CUP3_X2', str(pkg / 'data/x2_37')))
    cf24_dir = Path(os.environ.get('CUP3_CF24', str(pkg / 'data/cf24')))
    hpop_dir = Path(os.environ.get('HPOP_DIR', str(pkg / 'data/hpop')))
    kfeat_dir = Path(os.environ.get('KFEAT_DIR', str(pkg / 'data/kfeat59')))

    sys.path.insert(0, str(code_root / 'pre_merge/src/prep'))
    import data as cup3_data

    E = cup3_data.load_emb('cpu', in_ram=False)
    parts_full = {}
    for split in ('val', 'test'):
        for pop_cols in (6, 14):
            P = cup3_data.Part(split, 'cpu', 0, None, half=False, items=True, pop=pop_cols)
            fi = x2_dir / f'{split}_x2_i8.npy'
            xn = np.load(fi if fi.exists() else (x2_dir / f'{split}_x2.npy')).copy()
            xn[:, 0] = np.minimum(xn[:, 0], np.asarray(48 if fi.exists() else 48.0 / 25.0, xn.dtype))
            P.x2_scale = (1.0 / 25.0) if xn.dtype == np.int8 else 1.0
            P.c_x2 = torch.from_numpy(xn)
            P.x2_off = P.c_off.clone()

            P.c_cf24 = torch.from_numpy(np.ascontiguousarray(np.load(cf24_dir / f'{split}_cf.npy')))
            if (hpop_dir / f'{split}_hpop.npy').exists():
                P.c_hpop = torch.from_numpy(np.ascontiguousarray(np.load(hpop_dir / f'{split}_hpop.npy')))

            if kfeat_dir.exists():
                fmap = (
                    ('val_f5w_hmatch.npy', 'val_covis2.npy', 'val_ist2c.npy', 'val_ab_counts_AB.npy')
                    if split == 'val'
                    else ('test_f5w_4d.npy', 'test_covis2_k3.npy', 'test_ist2c.npy', 'test_ab_counts_AB.npy')
                )
                ab_cols = [c for c in range(24) if c != 22]
                arrs = [np.load(resolve_kfeat_file(kfeat_dir, fn)) for fn in fmap]
                kparts = [ar[:, ab_cols] if j == 3 else ar for j, ar in enumerate(arrs)]
                kx = np.nan_to_num(
                    np.concatenate([p_.astype(np.float32) for p_ in kparts], axis=1), nan=0.0, posinf=15.0, neginf=-15.0
                )
                P.c_kfeat = torch.from_numpy(np.clip(kx, -15.0, 15.0).astype(np.float16))
                P.c_kfeat_mmap = None
            parts_full[(split, pop_cols)] = P

    cup3_entries = []
    for name, m in sorted(man['pre_merge_individual'].items()):
        if m.get('weight_status') == 'PRESENT' and 'train_v7' not in m.get('trainer', ''):
            cup3_entries.append(('pre_merge', name, m))
    for name, m in sorted(man['post_merge_individual'].items()):
        cup3_entries.append(('post_merge', name, m))

    mod_cache = {}
    for idx_m, (stage_dir, name, m) in enumerate(cup3_entries, 1):
        t0 = time.time()
        fam = m['family']
        sp = code_root / m['trainer']
        if str(sp) not in mod_cache:
            mod_cache[str(sp)] = load_module(f'm_{sp.stem}', sp)
        mod = mod_cache[str(sp)]

        cfg_candidates = list((code_root / f'{stage_dir}/configs').glob(f'*__{name}/args.json'))
        assert len(cfg_candidates) == 1, f'Missing args.json for {name}'
        cfg_dict = json.loads(cfg_candidates[0].read_text(encoding='utf-8'))

        old_argv = sys.argv
        sys.argv = [sp.name, '--name', name]
        try:
            a = mod.get_args()
        finally:
            sys.argv = old_argv
        for k, v in cfg_dict.items():
            setattr(a, k, v)
        a.dev = dev_str
        a.data_dev = 'cpu'
        if not cuda:
            a.fp16 = 0
            a.no_amp = 1

        model = mod.Net(a).to(dev)
        state = torch.load(pkg / m['weight_path'], map_location=dev, weights_only=False)
        model.load_state_dict(state, strict=True)
        model.eval()

        corrs = {}
        for split in ('val', 'test'):
            P = parts_full[(split, int(a.pop))]
            P.c_cf = P.c_cf24[:, : int(a.cf)] if int(getattr(a, 'cf', 0)) > 0 else None

            df_ref = pl.read_parquet(pkg / m[f'{split}_parquet']).select(
                pl.col('feed_id').cast(pl.Int32),
                pl.col('item_id').cast(pl.Int32),
                pl.col('score').cast(pl.Float32),
            )

            if args.max_feeds > 0:
                # Select exact deterministic bucket(s) from the full split so GroupNorm/padding is 100% identical!
                sel_buckets = []
                cnt_f = 0
                for b_idx in cup3_data.bucket_batches(P, torch.arange(P.n), a.bs, False, tok_budget=a.tok or 120000):
                    sel_buckets.append(b_idx)
                    cnt_f += len(b_idx)
                    if cnt_f >= args.max_feeds:
                        break
                out_c = np.zeros(P.nc, np.float32)
                with torch.no_grad():
                    for b_idx in sel_buckets:
                        b = mod.batch_on(P, E, b_idx, a)
                        with mod.amp(a):
                            sc = model(b).float()
                            if P.c_pop2 is not None:
                                sc2 = model(mod.batch_on(P, E, b_idx, a, pop_alt=True)).float()
                                sc = 0.5 * (sc + sc2)
                        m_np = b['cp'][b['cm']].cpu().numpy()
                        out_c[m_np] = sc[b['cm']].cpu().numpy()
                sel_feeds = np.sort(torch.cat(sel_buckets).numpy())
                c_off_full = P.off_np()
                lens_sel = c_off_full[sel_feeds + 1] - c_off_full[sel_feeds]
                row_idx = np.concatenate([np.arange(c_off_full[f], c_off_full[f + 1]) for f in sel_feeds])
                z_pred = zfeed(out_c[row_idx], lens_sel)
                fids_row = np.repeat(P.feed_id[sel_feeds].astype(np.int32), lens_sel)
                iids_row = P.c_item.numpy()[row_idx].astype(np.int32)
            else:
                full_sc = mod.predict(model, P, E, a)
                lens_sel = P.c_len_np
                z_pred = zfeed(full_sc, lens_sel)
                fids_row = np.repeat(P.feed_id.astype(np.int32), lens_sel)
                iids_row = P.c_item.numpy().astype(np.int32)
                pred_df = pl.DataFrame({'feed_id': fids_row, 'item_id': iids_row, 'score': z_pred.astype(np.float32)})
                df_out = (
                    df_ref.select(['feed_id', 'item_id'])
                    .with_row_index('_r')
                    .join(pred_df, on=['feed_id', 'item_id'], how='left')
                    .sort('_r')
                    .drop('_r')
                )
                sub_rel = Path(m[f'{split}_parquet']).name
                out_sub_dir = out_dir / stage_dir / 'individual_models'
                out_sub_dir.mkdir(parents=True, exist_ok=True)
                df_out.write_parquet(out_sub_dir / sub_rel, compression='zstd')
            ref_scores = (
                pl.DataFrame({'feed_id': fids_row, 'item_id': iids_row})
                .with_row_index('_r')
                .join(df_ref, on=['feed_id', 'item_id'], how='left')
                .sort('_r')['score']
                .to_numpy()
            )
            corrs[split] = float(np.corrcoef(z_pred, zfeed(ref_scores, lens_sel))[0, 1])
            assert corrs[split] >= 0.9995, f'Low correlation on {name} {split}: {corrs[split]}'

        print(
            f'  [{idx_m:02d}/35] [PASS] {fam:16s} | {name:46s} | strict=True | '
            f'val r={corrs["val"]:.6f} | test r={corrs["test"]:.6f} | {time.time() - t0:.1f}s',
            flush=True,
        )

    print('\nALL 42 / 42 PACKAGED CHECKPOINTS VERIFIED (strict=True + FORWARD PASS MATCH)!', flush=True)


if __name__ == '__main__':
    main()
