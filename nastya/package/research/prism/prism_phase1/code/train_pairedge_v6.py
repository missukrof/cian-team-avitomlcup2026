from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data_union import N_UNION_DIM, STORE_ROOT, UnionShard, to_device
from prism_physics import (
    EMA,
    PAL,
    PLR,
    PRISMPhysicsModule,
    eval_multi_horizon,
    log,
    predict_shard,
    ranking_loss,
    upload_p1,
    upload_p1_async,
)

SC = 11.3


class BiasedMHA(nn.Module):
    def __init__(self, d: int, nh: int, drop: float = 0.08):
        super().__init__()
        self.nh = nh
        self.hd = d // nh
        self.drop = drop
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)

    def forward(self, x: torch.Tensor, mem: torch.Tensor, am: torch.Tensor) -> torch.Tensor:
        B, Lq, D = x.shape
        Lm = mem.shape[1]
        q = self.q(x).view(B, Lq, self.nh, self.hd).transpose(1, 2)
        k = self.k(mem).view(B, Lm, self.nh, self.hd).transpose(1, 2)
        v = self.v(mem).view(B, Lm, self.nh, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=am.to(q.dtype), dropout_p=self.drop if self.training else 0.0
        )
        return self.o(y.transpose(1, 2).reshape(B, Lq, D))


class HistBlock(nn.Module):
    def __init__(self, d: int, nh: int, drop: float = 0.08):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.sa = BiasedMHA(d, nh, drop)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.dp = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, am: torch.Tensor) -> torch.Tensor:
        h = self.n1(x)
        x = x + self.dp(self.sa(h, h, am))
        return x + self.dp(self.ff(self.n2(x)))


class PairEdgeV6Block(nn.Module):
    def __init__(self, d: int, nh: int, d_cross_e: int, d_pair_e: int, drop: float = 0.08):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.ca = BiasedMHA(d, nh, drop)
        self.cbias = nn.Sequential(nn.Linear(d_cross_e, 32), nn.GELU(), nn.Linear(32, nh))
        nn.init.zeros_(self.cbias[2].weight)
        nn.init.zeros_(self.cbias[2].bias)

        self.n2 = nn.LayerNorm(d)
        self.sa = BiasedMHA(d, nh, drop)
        self.pbias = nn.Sequential(nn.Linear(d_pair_e, 64), nn.GELU(), nn.Linear(64, nh))
        nn.init.zeros_(self.pbias[2].weight)
        nn.init.zeros_(self.pbias[2].bias)

        self.n3 = nn.LayerNorm(d)
        self.w12 = nn.Linear(d, 4 * d)
        self.w3 = nn.Linear(2 * d, d)
        self.dp = nn.Dropout(drop)

    def forward(
        self,
        c: torch.Tensor,
        mem: torch.Tensor,
        am_cross_base: torch.Tensor,
        cross_edge: torch.Tensor,
        am_self_base: torch.Tensor,
        pair_edge: torch.Tensor,
    ) -> torch.Tensor:

        eb_c = self.cbias(cross_edge).permute(0, 3, 1, 2)
        B, nh, M, H = eb_c.shape
        zero_u = torch.zeros((B, nh, M, 1), device=eb_c.device, dtype=eb_c.dtype)
        am_c = am_cross_base + torch.cat([zero_u, eb_c], dim=-1)
        c = c + self.dp(self.ca(self.n1(c), mem, am_c))

        eb_p = self.pbias(pair_edge).permute(0, 3, 1, 2)
        am_s = am_self_base + eb_p
        h = self.n2(c)
        c = c + self.dp(self.sa(h, h, am_s))

        u, v = self.w12(self.n3(c)).chunk(2, dim=-1)
        return c + self.dp(self.w3(F.silu(u) * v))


class PairEdgeV6Union(nn.Module):
    def __init__(self, d: int = 384, heads: int = 8, le: int = 2, ld: int = 4, drop: float = 0.08):
        super().__init__()
        self.d = d
        self.phys = PRISMPhysicsModule()

        self.item_c = nn.Sequential(nn.Linear(128 + 16 + 64, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.item_h = nn.Sequential(nn.Linear(128 + 16 + 64, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.user_t = nn.Sequential(nn.Linear(128 + 16, d), nn.GELU(), nn.Linear(d, d))

        self.ccat = nn.Embedding(54, d)
        self.hcat = nn.Embedding(54, d)
        self.et = nn.Embedding(11, d)
        self.es = nn.Embedding(31, d)
        self.hpos = nn.Embedding(257, d)
        self.hour = nn.Embedding(24, d)
        self.wday = nn.Embedding(7, d)
        self.noemb = nn.Parameter(torch.zeros(2, d))

        self.phys_in = PLR(PRISMPhysicsModule.D_PHYS, d, k=6, dout_per=4, sigma=0.25)
        self.union_norm = nn.LayerNorm(N_UNION_DIM)
        self.union_in = nn.Sequential(
            nn.Linear(N_UNION_DIM, 2 * d),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(2 * d, d),
        )

        self.loc_in = nn.Sequential(nn.Linear(26, d), nn.GELU(), nn.Linear(d, d))
        nn.init.zeros_(self.loc_in[2].weight)
        nn.init.zeros_(self.loc_in[2].bias)

        self.in_h = nn.LayerNorm(d)
        self.in_c = nn.LayerNorm(d)

        self.enc = nn.ModuleList([HistBlock(d, heads, drop) for _ in range(le)])
        self.enc_norm = nn.LayerNorm(d)
        self.dec = nn.ModuleList(
            [
                PairEdgeV6Block(d, heads, PRISMPhysicsModule.D_CROSS_EDGE, PRISMPhysicsModule.D_PAIR_EDGE, drop)
                for _ in range(ld)
            ]
        )

        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.aux_cat_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.pal = PAL(64)

        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(
        self, b: Dict[str, torch.Tensor], return_aux: bool = True
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        cm, hm = b['cm'], b['hm']
        B, M = cm.shape
        H = hm.shape[1]
        ccat = b['ccat'].clamp(0, 53)
        hcat = b['hcat'].clamp(0, 53)
        het = b['het'].clamp(0, 10)
        hes = b['hes'].clamp(0, 30)

        p = self.phys(b)
        e_av_c = self.phys.E_avibe_64[ccat]
        e_av_h = self.phys.E_avibe_64[hcat]

        h_in = torch.cat([p['h_pure'] * SC, p['h_reg'] * 4.0, e_av_h * 4.0], dim=-1)
        pos_idx = torch.arange(H, device=cm.device).clamp(max=256)
        h = (
            self.item_h(h_in)
            + self.hcat(hcat)
            + self.et(het)
            + self.es(hes)
            + self.hpos(pos_idx)[None]
            + (~b['hok']).float().unsqueeze(-1) * self.noemb[0]
        )
        h = self.in_h(h)

        u_in = torch.cat([p['u_pure'] * SC, p['u_reg_pred'] * 4.0], dim=-1)
        u = self.user_t(u_in)
        t_msk = b['ts'] + 3 * 3600
        u = u + self.hour((t_msk // 3600) % 24) + self.wday((t_msk // 86400) % 7)

        mem = torch.cat([u.unsqueeze(1), h], dim=1)
        mm = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=cm.device), hm], dim=1)
        am_h = torch.zeros((B, 1, 1, 1 + H), device=cm.device, dtype=mem.dtype).masked_fill(~mm[:, None, None, :], -1e4)
        for blk in self.enc:
            mem = blk(mem, am_h)
        mem = self.enc_norm(mem)

        c_in = torch.cat([p['c_pure'] * SC, p['c_reg'] * 4.0, e_av_c * 4.0], dim=-1)
        xu = self.union_norm(b['x_union'].float().clamp(-25.0, 25.0))
        loc_base = torch.cat([b['cf'].float(), p['key_cols']], dim=-1)
        d_sim = loc_base - torch.bmm(p['w_sim'], loc_base)
        d_cat = loc_base - torch.bmm(p['w_cat'], loc_base)
        loc_feat = torch.cat([d_sim, d_cat], dim=-1).clamp(-10.0, 10.0)

        c = (
            self.item_c(c_in)
            + self.ccat(ccat)
            + self.phys_in(p['cand_phys'])
            + self.union_in(xu)
            + self.loc_in(loc_feat)
            + (~b['cok']).float().unsqueeze(-1) * self.noemb[1]
        )
        c = self.in_c(c)

        am_cross_base = torch.zeros((B, 1, M, 1 + H), device=cm.device, dtype=c.dtype).masked_fill(
            ~mm[:, None, None, :], -1e4
        )
        am_self_base = torch.zeros((B, 1, M, M), device=cm.device, dtype=c.dtype).masked_fill(
            ~cm[:, None, None, :], -1e4
        )

        for blk in self.dec:
            c = blk(c, mem, am_cross_base, p['cross_edge'], am_self_base, p['pair_edge'])

        logits = self.head(c).squeeze(-1)
        if not return_aux:
            return logits, None
        aux = {
            'aux_cat': self.aux_cat_head(c).squeeze(-1),
            'pal': self.pal(b['pos'], cm),
        }
        return logits, aux


def run_unit_test(device: torch.device) -> None:
    log('Running PairEdge-V6-Union unit tests (forward, backward, finite, PAL-drop invariance)...')
    model = PairEdgeV6Union(d=384, heads=8, le=2, ld=4).to(device)
    n_p = sum(p.numel() for p in model.parameters())
    B, M, H = 4, 32, 48
    b = {
        'ts': torch.full((B,), 1790000000, dtype=torch.long, device=device),
        'dom': torch.tensor([0.05, 0.9, 0.1, 0.8], device=device),
        'order_w': torch.ones(B, device=device),
        'cx': torch.randn(B, M, 128, device=device),
        'hx': torch.randn(B, H, 128, device=device),
        'ue': torch.randn(B, 128, device=device),
        'cok': torch.ones(B, M, dtype=torch.bool, device=device),
        'hok': torch.ones(B, H, dtype=torch.bool, device=device),
        'ccat': torch.randint(1, 54, (B, M), device=device),
        'hcat': torch.randint(1, 54, (B, H), device=device),
        'het': torch.randint(1, 11, (B, H), device=device),
        'hes': torch.randint(0, 31, (B, H), device=device),
        'cf': torch.rand(B, M, 5, device=device),
        'x_union': torch.randn(B, M, N_UNION_DIM, device=device, dtype=torch.float16),
        'tgt': (torch.rand(B, M, device=device) < 0.1).float(),
        'pos': torch.arange(M, device=device).unsqueeze(0).expand(B, M),
        'cm': torch.ones(B, M, dtype=torch.bool, device=device),
        'hm': torch.ones(B, H, dtype=torch.bool, device=device),
    }
    b['tgt'][:, 0] = 1.0
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        logits, aux = model(b, return_aux=True)
        loss = ranking_loss(logits, aux['aux_cat'], aux['pal'], b)
    loss.backward()
    assert torch.isfinite(logits).all(), 'Non-finite logits!'
    assert torch.isfinite(loss), 'Non-finite loss!'

    model.eval()
    with torch.no_grad():
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            s1, _ = model(b, return_aux=False)
        perm = torch.randperm(M, device=device)
        b2 = dict(b)
        for k in ('cx', 'cok', 'ccat', 'cf', 'x_union', 'pos', 'cm'):
            b2[k] = b[k][:, perm]
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            s2, _ = model(b2, return_aux=False)
        diff = float((s1[:, perm] - s2).abs().max().item())
        assert diff < 5e-2, f'Permutation invariance violated: max_diff={diff}'
    log(f'PairEdge-V6-Union UNIT TEST PASSED! params={n_p / 1e6:.2f}M loss={loss.item():.4f} perm_diff={diff:.5f}')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--d', type=int, default=384)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--le', type=int, default=2)
    ap.add_argument('--ld', type=int, default=4)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--lr', type=float, default=4e-4)
    ap.add_argument('--seed', type=int, default=101)
    ap.add_argument('--out-dir', type=str, default='runs/prism_phase1/out/pairedge_v6')
    ap.add_argument('--unit-test', action='store_true')
    args = ap.parse_args()

    device = torch.device('cuda')
    if args.unit_test:
        run_unit_test(device)
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    run_unit_test(device)
    torch.cuda.empty_cache()

    log(f'Loading 3 val horizons (fresh, k4, k7) for multi-horizon evaluation...')
    val_shards = {
        'fresh': UnionShard(STORE_ROOT / 'val', 'val', horizon='fresh', is_train=False),
        'k4': UnionShard(STORE_ROOT / 'val', 'val', horizon='k4', is_train=False),
        'k7': UnionShard(STORE_ROOT / 'val', 'val', horizon='k7', is_train=False),
    }

    train_dirs = sorted(
        (Path(p) for p in glob.glob(str(STORE_ROOT / 'train_*'))), key=lambda p: int(p.name.split('_')[1])
    )
    model = PairEdgeV6Union(d=args.d, heads=args.heads, le=args.le, ld=args.ld, drop=0.08).to(device)
    ema = EMA(model, decay=0.999)
    n_params = sum(p.numel() for p in model.parameters())
    log(
        f'PairEdge-V6-Union initialized: d={args.d}, heads={args.heads}, le={args.le}, ld={args.ld}, params={n_params / 1e6:.2f}M'
    )

    est_steps_per_ep = int(3_151_208 // args.bs)
    total_steps = args.epochs * est_steps_per_ep
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))

    def lr_lambda(step: int) -> float:
        warm = 1500
        if step < warm:
            return (step + 1) / warm
        prog = min(1.0, (step - warm) / max(1, total_steps - warm))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    start_ep, start_sh_idx, global_step = 0, 0, 0
    best_k4k7 = -1.0
    history_log = []
    resume_p = out_dir / 'latest.pt'
    if resume_p.exists():
        ck = torch.load(resume_p, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        ema.shadow = ck['ema']
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        start_ep = ck['epoch']
        start_sh_idx = ck['next_shard_idx']
        global_step = ck['global_step']
        best_k4k7 = ck.get('best_k4k7', -1.0)
        history_log = ck.get('history', [])
        log(
            f'Resumed PairEdge-V6-Union from ep={start_ep} shard_idx={start_sh_idx} step={global_step} best_k4k7={best_k4k7:.5f}'
        )

    t0 = time.time()
    for ep in range(start_ep, args.epochs):
        rng = np.random.default_rng(args.seed + ep * 97)
        sh_order = rng.permutation(len(train_dirs))
        for si in range(start_sh_idx if ep == start_ep else 0, len(train_dirs)):
            sh_dir = train_dirs[int(sh_order[si])]
            t_sh = time.time()
            sh = UnionShard(sh_dir, 'train', horizon='train', is_train=True, seed=args.seed + ep * 1000 + si)
            model.train()
            loss_acc, n_b = 0.0, 0
            for b in sh.iter_batches(
                batch_size=args.bs,
                shuffle=True,
                hcap=192,
                mcap=256,
                seed=args.seed + ep * 10000 + si,
                fut_drop=0.35,
                cold_drop=0.35,
            ):
                bt = to_device(b, device)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    logits, aux = model(bt, return_aux=True)
                    loss = ranking_loss(logits, aux['aux_cat'], aux['pal'], bt, aux_cat_w=0.15)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                sched.step()
                ema.update(model)
                global_step += 1
                loss_acc += float(loss.item())
                n_b += 1

            del sh
            gc.collect()
            log(
                f'[PairEdgeV6] ep {ep + 1}/{args.epochs} shard {si + 1:2d}/16 ({sh_dir.name}) '
                f'step={global_step:,} loss={loss_acc / max(n_b, 1):.4f} lr={sched.get_last_lr()[0]:.2e} '
                f'sh_time={time.time() - t_sh:.1f}s tot={(time.time() - t0) / 60:.1f}m'
            )

            if (si + 1) % 4 == 0 or (si + 1) == len(train_dirs):
                bak = ema.apply_to(model)
                met, preds = eval_multi_horizon(model, val_shards, device)
                ema.restore(model, bak)
                met['step'] = global_step
                met['epoch'] = ep + 1
                met['shard'] = si + 1
                history_log.append(met)
                log(
                    f'  >>> VAL EMA [step {global_step:,}]: fresh={met["ndcg_fresh"]:.5f} '
                    f'k4={met["ndcg_k4"]:.5f} k7={met["ndcg_k7"]:.5f} mean_k4k7={met["ndcg_k4k7_mean"]:.5f}'
                )
                if met['ndcg_k4k7_mean'] > best_k4k7:
                    best_k4k7 = met['ndcg_k4k7_mean']
                    torch.save({'ema': ema.shadow, 'args': vars(args), 'best_metrics': met}, out_dir / 'best.pt')
                    for hk, pv in preds.items():
                        np.save(out_dir / f'val_{hk}.npy', pv)
                    (out_dir / 'progress.json').write_text(
                        json.dumps({'best_metrics': met, 'history': history_log}, indent=2)
                    )
                    log(f'  *** NEW BEST k4k7_mean={best_k4k7:.5f} saved! ***')
                    upload_p1_async(out_dir, 'pairedge_v6')

                next_ep, next_si = (ep + 1, 0) if (si + 1) == len(train_dirs) else (ep, si + 1)
                torch.save(
                    {
                        'model': model.state_dict(),
                        'ema': ema.shadow,
                        'opt': opt.state_dict(),
                        'sched': sched.state_dict(),
                        'epoch': next_ep,
                        'next_shard_idx': next_si,
                        'global_step': global_step,
                        'best_k4k7': best_k4k7,
                        'history': history_log,
                    },
                    resume_p,
                )
        start_sh_idx = 0

    log('Loading best PairEdge-V6-Union EMA weights for TEST inference...')
    best_ck = torch.load(out_dir / 'best.pt', map_location='cpu', weights_only=False)
    ema.shadow = best_ck['ema']
    ema.apply_to(model)
    test_sh = UnionShard(STORE_ROOT / 'test', 'test', horizon='test', is_train=False)
    test_pred = predict_shard(model, test_sh, device=device)
    np.save(out_dir / 'test.npy', test_pred)
    log(f'Saved test.npy: shape={test_pred.shape} finite={np.isfinite(test_pred).all()}')

    audit = {
        'model': 'PairEdge-V6-Union',
        'args': vars(args),
        'n_params': n_params,
        'best_metrics': best_ck['best_metrics'],
        'history': history_log,
        'total_minutes': round((time.time() - t0) / 60.0, 1),
    }
    (out_dir / 'audit.json').write_text(json.dumps(audit, indent=2))

    if resume_p.exists():
        resume_p.unlink()
    upload_p1(out_dir, 'pairedge_v6')
    log('PairEdge-V6-Union COMPLETE!')


if __name__ == '__main__':
    main()
