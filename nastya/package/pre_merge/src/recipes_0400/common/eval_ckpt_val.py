from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ln import data as LN_D
from recipes_0400.common.constants import CUT_DAYS
from recipes_0400.r1_unified_fusion.agepop_12d import CausalAgePopTable, N_POP_FEATURES
from recipes_0400.r1_unified_fusion.causal_cfcand import N_CF_FEATURES
from recipes_0400.r1_unified_fusion.hist_restore import apply_hist_restore
from recipes_0400.r1_unified_fusion.model_fusion import FusionJoint, FusionXDec
from recipes_0400.r1_unified_fusion.train_r1 import eval_scored_ndcg, predict_split_fp32
from recipes_0400.r1_unified_fusion.x2_hist_ext import N_X2_EXT_FEATURES


class MmapValTables:
    """Drop-in replacement for LN_D.Tables backed by OS page-cached np.memmap (zero extra RAM copy!)."""

    def __init__(self, data_dir: Path):
        self.tr_mm = LN_D.open_table(data_dir, 'train')
        self.va_mm = LN_D.open_table(data_dir, 'val')
        self.n_tr = len(self.tr_mm)
        self.off = {'train': 0, 'val': self.n_tr}

    def unit(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dev = idx.device
        idx_np = idx.cpu().numpy()
        ok = idx_np >= 0
        safe = np.maximum(idx_np, 0)
        in_va = safe >= self.n_tr
        out = np.zeros((*idx_np.shape, self.tr_mm.shape[1]), dtype=np.float32)
        m_tr = ok & (~in_va)
        m_va = ok & in_va
        if m_tr.any():
            out[m_tr] = self.tr_mm[safe[m_tr]].astype(np.float32)
        if m_va.any():
            out[m_va] = self.va_mm[safe[m_va] - self.n_tr].astype(np.float32)
        t = torch.from_numpy(out).to(dev)
        ok_t = torch.from_numpy(ok).to(dev)
        t = t / t.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return t * ok_t.unsqueeze(-1), ok_t


def _load_or_build_val_pop(store_dir: Path, va: LN_D.Split) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cache_p = store_dir / 'val_pop_live_cache.npz'
    if cache_p.exists():
        z = np.load(cache_p)
        return z['fresh'], z['k4'], z['k7']
    agepop = CausalAgePopTable(store_dir, LN_D.train_tags())
    pf = agepop.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['fresh'])
    pk4 = agepop.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['k4'])
    pk7 = agepop.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['k7'])
    np.savez(cache_p, fresh=pf, k4=pk4, k7=pk7)
    return pf, pk4, pk7


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--store', required=True)
    ap.add_argument('--tag', default='')
    ap.add_argument('--arch', choices=('auto', 'xdec', 'joint'), default='auto')
    ap.add_argument('--d', type=int, default=0)
    ap.add_argument('--log-jsonl', default='')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args(argv)

    t0 = time.time()
    ck_p = Path(args.ckpt)
    if not ck_p.exists():
        print(json.dumps({'status': 'missing_ckpt', 'ckpt': str(ck_p)}))
        return

    ck = torch.load(ck_p, map_location='cpu', weights_only=False)
    step = int(ck.get('step', 0))
    saved_args = ck.get('args', {})
    sd = ck['ema']

    arch = (
        args.arch
        if args.arch != 'auto'
        else saved_args.get('arch', 'joint' if 'blocks.0.attn.qkv.weight' in sd else 'xdec')
    )
    d = args.d if args.d > 0 else int(saved_args.get('d', sd['u_proj.weight'].shape[0]))
    tag = args.tag or saved_args.get('tag', ck_p.stem.replace('ckpt_', ''))

    if args.log_jsonl and Path(args.log_jsonl).exists():
        for line in Path(args.log_jsonl).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get('tag') == tag and int(r.get('step', -1)) == step:
                print(json.dumps({**r, 'cached': True}))
                return

    dev = torch.device(args.device)
    data_dir, store_dir = Path(args.data), Path(args.store)
    tables = MmapValTables(data_dir)
    va = LN_D.Split(store_dir, ['val'], tables.off['val'], torch.device('cpu'), with_items=True, with_hitem=False)
    restore_npz = store_dir / 'hist_restore_r1' / 'val.npz'
    if restore_npz.exists():
        va.h_eidx.copy_(torch.from_numpy(apply_hist_restore(va.h_eidx.numpy(), restore_npz, tables.off['train'])))

    pop_f, pop_k4, pop_k7 = _load_or_build_val_pop(store_dir, va)
    x2_f = np.asarray(np.load(store_dir / 'val' / 'xcand_x2ext.npy'), np.float16)
    x2_k4 = np.asarray(np.load(store_dir / 'val' / 'xcand_x2ext_k4.npy'), np.float16)
    x2_k7 = np.asarray(np.load(store_dir / 'val' / 'xcand_x2ext_k7.npy'), np.float16)
    cf_v = np.asarray(np.load(store_dir / 'val' / 'xcand_cf18.npy'), np.float16)

    heads = 8 if d % 8 == 0 else 4
    if arch == 'xdec':
        model = FusionXDec(
            d=d,
            heads=heads,
            enc_layers=2,
            dec_layers=4,
            pop_dim=N_POP_FEATURES,
            x2_dim=N_X2_EXT_FEATURES,
            cf_dim=N_CF_FEATURES,
        )
    else:
        model = FusionJoint(
            d=d, heads=heads, layers=6, pop_dim=N_POP_FEATURES, x2_dim=N_X2_EXT_FEATURES, cf_dim=N_CF_FEATURES
        )
    model.load_state_dict(sd)
    model.to(dev).eval()

    vf = predict_split_fp32(
        model, va, tables, dom_val=1.0, pop_arr=pop_f, x2_arr=x2_f, cf_arr=cf_v, device=dev, batch_feeds=64
    )
    vk4 = predict_split_fp32(
        model, va, tables, dom_val=1.0, pop_arr=pop_k4, x2_arr=x2_k4, cf_arr=cf_v, device=dev, batch_feeds=64
    )
    vk7 = predict_split_fp32(
        model, va, tables, dom_val=1.0, pop_arr=pop_k7, x2_arr=x2_k7, cf_arr=cf_v, device=dev, batch_feeds=64
    )
    vx2 = predict_split_fp32(
        model,
        va,
        tables,
        dom_val=1.0,
        pop_arr=pop_k7,
        x2_arr=x2_k7,
        cf_arr=cf_v,
        device=dev,
        batch_feeds=64,
        x2_off_mode='full',
    )

    rec = {
        'ts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'tag': tag,
        'arch': arch,
        'd': d,
        'step': step,
        'val_fresh': round(eval_scored_ndcg(va, vf), 6),
        'val_k4_pub': round(eval_scored_ndcg(va, vk4), 6),
        'val_k7_priv': round(eval_scored_ndcg(va, vk7), 6),
        'val_k7_x2off': round(eval_scored_ndcg(va, vx2), 6),
        'eval_sec': round(time.time() - t0, 1),
    }
    if args.log_jsonl:
        with open(args.log_jsonl, 'a') as f:
            f.write(json.dumps(rec) + '\n')
    print(json.dumps(rec), flush=True)


if __name__ == '__main__':
    main()
