#!/usr/bin/env python3
"""Re-run inference of a trained V7N3 net (nn_v7b / Net2) on val / test from a saved .pt checkpoint.
Supports both GPU (CUDA) and CPU automatically.
Usage:
  python reinfer.py <tag> <ckpt_pt> <args_json_or_log_txt> <cf_dir> <out_root> [parts=val,test]
"""

import ast
import json
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nnlib


def build_v7n3_model(cfg_dict: dict, device: torch.device):
    g_ = lambda k, d=0: cfg_dict.get(k, d)
    cfn = nnlib.CF['n'] if g_('cf') else 0
    fx = 13 if g_('fxn') else 0
    hp_n = int(np.load(f'{nnlib.HP["dir"]}/val_hpop.npy', mmap_mode='r').shape[1]) if g_('hpop') else 0
    if g_('arch', 'v7') == 'v8':
        return nnlib.Net2(
            g_('d'),
            g_('heads'),
            fxg=g_('fxg'),
            sp=g_('simproj'),
            sp_x=g_('sp_x'),
            sp_cnt=g_('sp_cnt'),
            sp_gate=g_('sp_gate'),
            sp_mlp=g_('sp_mlp'),
            sp_cc=g_('sp_cc'),
            sp_z=g_('sp_z'),
            sp_bx=g_('sp_bx'),
            sp_sh=g_('sp_sh'),
            sp_cu=g_('sp_cu'),
            cnt2=g_('cnt2'),
            finx=g_('finx'),
            umem=g_('umem'),
            dom=g_('dom'),
            sp_nobias=g_('sp_nobias'),
            sp_nofeat=g_('sp_nofeat'),
            itower=g_('itower'),
            hpop=hp_n,
            a5=int(g_('aux_f5', 0) > 0),
            a6=int(g_('aux_ctr', 0) > 0),
            a7=int(g_('aux_f3', 0) > 0),
            a9=int(g_('aux_du', 0) > 0),
            nh=g_('nh', 2),
            nc=g_('nc', 2),
            ffn=g_('ffn', 2),
            istat=g_('istat'),
            xf=g_('xf'),
            drop=g_('drop', 0.0),
            ls=g_('ls', 1.0),
            fx=fx,
            headx=g_('headx'),
            ctx=g_('ctx'),
            ordh=int(g_('aux_ord', 0.0) > 0),
            hstat=g_('hstat'),
            frec=int(g_('frec', 0) > 0),
            ssl=int(g_('ssl', 0) > 0),
            popaux=int(g_('popaux', 0) > 0),
            xh=int(g_('xneg_w', 0) > 0),
            cf=cfn,
        ).to(device)
    return nnlib.Net(
        g_('d'),
        g_('heads'),
        sp=g_('simproj'),
        sp_x=g_('sp_x'),
        cset=g_('cset'),
        hself=g_('hself'),
        istat=g_('istat'),
        xf=g_('xf'),
        fx=fx,
        sims2=g_('sims2'),
        ca2=g_('ca2'),
        drop=g_('drop', 0.0),
        cf=cfn,
        hstat=g_('hstat'),
        ordh=int(g_('aux_ord', 0.0) > 0),
        a5=int(g_('aux_f5', 0) > 0),
        a6=int(g_('aux_ctr', 0) > 0),
        a7=int(g_('aux_f3', 0) > 0),
        a9=int(g_('aux_du', 0) > 0),
    ).to(device)


if __name__ == '__main__':
    tag = sys.argv[1]
    ckpt_path = sys.argv[2]
    cfg_path = sys.argv[3]
    cfdir = sys.argv[4]
    out_root = sys.argv[5]
    parts = (sys.argv[6] if len(sys.argv) > 6 else 'val,test').split(',')
    if cfg_path.endswith('.json'):
        A = json.load(open(cfg_path, encoding='utf-8'))
    else:
        A = ast.literal_eval(open(cfg_path, encoding='utf-8').readline().split('args ', 1)[1].strip())
    g_ = lambda k, d=0: A.get(k, d)
    dev = nnlib.dev
    nnlib.STORE['data'] = 'mmap' if dev.type == 'cpu' else 'cuda'
    nnlib.STORE['tab'] = 'mmap' if dev.type == 'cpu' else 'cuda'
    nnlib.args.tok = 24576
    nnlib.args.maxb = 256
    nnlib.IS['on'] = bool(g_('istat'))
    nnlib.FXN['on'] = bool(g_('fxn'))
    nnlib.XF['on'] = bool(g_('xf'))
    nnlib.HS['on'] = int(g_('hstat'))
    nnlib.CF['on'] = bool(g_('cf'))
    nnlib.CF['dir'] = cfdir

    model = build_v7n3_model(A, dev)
    state = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model.load_state_dict(state, strict=True)
    model.eval()
    os.makedirs(f'{out_root}/nn_{tag}', exist_ok=True)
    _amp = os.environ.get('AMP_INFER', 'bf16' if dev.type == 'cuda' else 'fp32')
    for part in parts:
        g = nnlib.load_part(part)
        N = int(g['c_off'][-1])
        F = g['F']
        out = torch.zeros(N, device=dev)
        rng = np.random.default_rng(0)
        with (
            torch.no_grad(),
            torch.autocast(
                'cuda',
                dtype=torch.float16 if _amp == 'fp16' else torch.bfloat16,
                enabled=(dev.type == 'cuda' and _amp != 'fp32'),
            ),
        ):
            for fb in nnlib.make_batches(g, np.arange(F), False, rng):
                b = nnlib.gather(g, fb, False)
                s = model(b).float()
                out[b['ci'][b['cm']]] = s[b['cm']]
        s = out.cpu().numpy().astype(np.float32)
        np.save(f'{out_root}/nn_{tag}/{part}.npy', s)
        print(f'Saved {out_root}/nn_{tag}/{part}.npy (rows={len(s)})', flush=True)
