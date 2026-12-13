from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from ln import data as LN_D

from recipes_0400.common.constants import CUT_DAYS
from recipes_0400.r1_unified_fusion.agepop_12d import CausalAgePopTable
from recipes_0400.r1_unified_fusion.hist_restore import apply_hist_restore
from recipes_0400.v2_0406.module_b_hstu_rankformer import build_v2_model
from recipes_0400.v2_0406.train_v2 import _eval_scored, predict_split_v2_fp32


def _need(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f'missing store file: {path}')


def export_best(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--store', required=True)
    ap.add_argument('--best', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--arch', choices=['hstu_rf', 'xdec_v2', 'joint_v2'], required=True)
    ap.add_argument('--d', type=int, default=384)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--gdrive-dir', default='')
    args = ap.parse_args(argv)

    t0 = time.time()
    device = torch.device(args.device)
    store = Path(args.store)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best = Path(args.best)
    if not best.is_file():
        raise SystemExit(f'missing checkpoint: {best}')

    model = build_v2_model(args.arch, d=args.d).to(device).eval()
    state = torch.load(best, map_location=device, weights_only=True)
    res = model.load_state_dict(state, strict=True)
    print(f'[export] loaded {best} ({best.stat().st_size} bytes) strict={res}', flush=True)

    data_dev = (
        device
        if (device.type == 'cuda' and torch.cuda.get_device_properties(device).total_memory >= 70 * (1024**3))
        else torch.device('cpu')
    )
    print(f'[export] loading val/test tables on {data_dev}', flush=True)
    tables = LN_D.Tables(args.data, ['train', 'val', 'test'], device=data_dev)
    va = LN_D.Split(store, ['val'], tables.off['val'], data_dev, with_items=True, with_hitem=False)
    te = LN_D.Split(store, ['test'], tables.off['test'], data_dev, with_items=True, with_hitem=False)

    restore_dir = store / 'hist_restore_r1'
    for sp, name in ((va, 'val'), (te, 'test')):
        _need(restore_dir / f'{name}.npz')
        h_np = sp.h_eidx.cpu().numpy()
        restored = apply_hist_restore(h_np, restore_dir / f'{name}.npz', tables.off['train'])
        sp.h_eidx.copy_(torch.from_numpy(restored).to(data_dev))

    tr_tags = LN_D.train_tags()
    pop_tbl = CausalAgePopTable(store, tr_tags)
    va_pop_f = pop_tbl.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['fresh'])
    va_pop_k4 = pop_tbl.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['k4'])
    va_pop_k7 = pop_tbl.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['k7'])
    te_pop = pop_tbl.lookup(te.item, te.day_np, te.c_off_np, max_cut_day=CUT_DAYS['fresh'])

    for rel in (
        'val/xcand_x2ext.npy',
        'val/xcand_x2ext_k4.npy',
        'val/xcand_x2ext_k7.npy',
        'test/xcand_x2ext.npy',
        'val/xcand_cf18.npy',
        'test/xcand_cf18.npy',
        'val/modA_v2.npy',
        'test/modA_v2.npy',
    ):
        _need(store / rel)
    va_x2_f = np.asarray(np.load(store / 'val/xcand_x2ext.npy'), dtype=np.float16)
    va_x2_k4 = np.asarray(np.load(store / 'val/xcand_x2ext_k4.npy'), dtype=np.float16)
    va_x2_k7 = np.asarray(np.load(store / 'val/xcand_x2ext_k7.npy'), dtype=np.float16)
    te_x2 = np.asarray(np.load(store / 'test/xcand_x2ext.npy'), dtype=np.float16)
    va_cf = np.asarray(np.load(store / 'val/xcand_cf18.npy'), dtype=np.float16)
    te_cf = np.asarray(np.load(store / 'test/xcand_cf18.npy'), dtype=np.float16)
    va_moda = np.asarray(np.load(store / 'val/modA_v2.npy'), dtype=np.float16)
    te_moda = np.asarray(np.load(store / 'test/modA_v2.npy'), dtype=np.float16)

    exports = {}
    metrics = {}
    regimes = (
        ('val', va, va_pop_f, va_x2_f, va_cf, va_moda, None),
        ('val_k4', va, va_pop_k4, va_x2_k4, va_cf, va_moda, None),
        ('val_k7', va, va_pop_k7, va_x2_k7, va_cf, va_moda, None),
        ('val_k7_x2off', va, va_pop_k7, va_x2_k7, va_cf, va_moda, 'full'),
        ('test', te, te_pop, te_x2, te_cf, te_moda, None),
        ('test_x2off', te, te_pop, te_x2, te_cf, te_moda, 'full'),
    )
    for rname, sp_r, pop_r, x2_r, cf_r, moda_r, xoff in regimes:
        t1 = time.time()
        df = predict_split_v2_fp32(
            model,
            sp_r,
            tables,
            dom_val=1.0,
            pop_arr=pop_r,
            x2_arr=x2_r,
            cf_arr=cf_r,
            moda_arr=moda_r,
            device=device,
            x2_off_mode=xoff,
        )
        p_out = out_dir / f'{args.tag}_{rname}.parquet'
        df.write_parquet(p_out)
        exports[rname] = str(p_out)
        if rname.startswith('val'):
            metrics[rname] = round(_eval_scored(va, df), 6)
        print(f'[export] {rname} rows={df.height} sec={time.time() - t1:.0f} ndcg={metrics.get(rname, "")}', flush=True)

    j_sc = None
    if all(k in metrics for k in ('val_k4', 'val_k7', 'val_k7_x2off')):
        j_sc = round(0.25 * metrics['val_k4'] + 0.55 * metrics['val_k7'] + 0.20 * metrics['val_k7_x2off'], 6)

    out = {
        'tag': args.tag,
        'arch': args.arch,
        'd': args.d,
        'best': str(best),
        'best_bytes': best.stat().st_size,
        'metrics': metrics,
        'J': j_sc,
        'exports': exports,
        'elapsed_sec': round(time.time() - t0, 1),
    }
    (out_dir / f'result_{args.tag}.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)

    if args.gdrive_dir:
        subprocess.run(
            ['rclone', 'copy', str(out_dir), args.gdrive_dir, '--transfers', '4'],
            check=False,
        )
        print(f'[export] copied to {args.gdrive_dir}', flush=True)
    return out


if __name__ == '__main__':
    export_best()
