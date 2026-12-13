from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PYLIB = os.environ.get('PRISM_PYLIB', 'runs/prism_phase0/pylib')
if PYLIB not in sys.path:
    sys.path.insert(0, PYLIB)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from data_union import N_UNION_DIM, STORE_ROOT, UnionShard
from prism_physics import P0_OUT, exact_ndcg_pessimistic, log, predict_shard, safe_unit, upload_p1, upload_p1_async
from train_pairedge_v6 import PairEdgeV6Union

AVIBE_REPO = os.environ.get('AVIBE_MODEL_ID', '')
AVIBE_REV = '101f2ec423f0ae0ad069437b40407df1896f7cfd'
HF_TMP = Path('tmp/prism_avibe_hf')


EVENT_SHORT = {
    0: 'прочее',
    1: 'просм',
    2: 'фото',
    3: 'детали',
    4: 'избр',
    5: 'корз',
    6: 'дост',
    7: 'конт',
    8: 'заказ',
    9: 'звонок',
    10: 'сделка',
}


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, drop: float = 0.05):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        dev = base.weight.device
        self.scale = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        h = F.linear(self.drop(x), self.lora_A.to(x.dtype))
        return y + F.linear(h, self.lora_B.to(x.dtype)) * self.scale


def inject_lora(
    backbone: nn.Module, targets=('q_proj', 'k_proj', 'v_proj', 'o_proj'), r: int = 16, alpha: float = 32.0
) -> int:
    n_rep = 0
    for name, module in list(backbone.named_modules()):
        for t in targets:
            if hasattr(module, t) and isinstance(getattr(module, t), nn.Linear):
                setattr(module, t, LoRALinear(getattr(module, t), r=r, alpha=alpha))
                n_rep += 1
    return n_rep


class GroundedAvibeReranker(nn.Module):
    """configured model (Qwen3-8B) with LoRA + Grounded Soft Token Projector + Zero-Init Residual Head."""

    D_SOFT_IN = 128 + 16 + N_UNION_DIM + 5 + 3

    def __init__(self, model_path: str, r: int = 16):
        super().__init__()
        lm = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            attn_implementation='sdpa',
            use_kernels=False,
            local_files_only=True,
        )

        self.backbone = lm.model
        del lm
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        n_lora = inject_lora(self.backbone, r=r, alpha=2.0 * r)
        self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})

        D = int(self.backbone.config.hidden_size)
        self.D = D
        with torch.no_grad():
            emb_rms = float(self.backbone.embed_tokens.weight.float().pow(2).mean().sqrt().item())
        self.register_buffer('emb_rms', torch.tensor(emb_rms, dtype=torch.float32))

        self.soft_norm = nn.LayerNorm(self.D_SOFT_IN)
        self.soft_proj = nn.Sequential(
            nn.Linear(self.D_SOFT_IN, 1024),
            nn.GELU(),
            nn.Linear(1024, D),
        )
        self.soft_gain = nn.Parameter(torch.tensor(0.5))

        self.head_norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.res_gate = nn.Parameter(torch.tensor(0.20))
        log(f'GroundedAvibeReranker ready: D={D}, LoRA modules={n_lora}, emb_rms={emb_rms:.4f}')

    def forward(
        self,
        input_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        attn_mask_4d: torch.Tensor,
        soft_pos: torch.Tensor,
        soft_valid: torch.Tensor,
        soft_feats: torch.Tensor,
        base_logits: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L = input_ids.shape
        K = soft_pos.shape[1]
        embeds = self.backbone.embed_tokens(input_ids).clone()

        sf = self.soft_proj(self.soft_norm(soft_feats.float()))
        sf_rms = sf.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-6).sqrt()
        sf = (sf / sf_rms) * (self.emb_rms * self.soft_gain.clamp(0.05, 3.0))
        sf = sf.to(embeds.dtype)

        b_idx = torch.arange(B, device=embeds.device).unsqueeze(1).expand(B, K)
        v_m = soft_valid
        if v_m.any():
            embeds[b_idx[v_m], soft_pos[v_m]] = sf[v_m]

        out = self.backbone(
            inputs_embeds=embeds,
            attention_mask=attn_mask_4d.to(embeds.dtype),
            position_ids=pos_ids,
            use_cache=False,
        )
        hs = out.last_hidden_state
        cand_h = hs[b_idx, soft_pos]
        delta = self.head(self.head_norm(cand_h.float())).squeeze(-1)
        final = base_logits.float() + self.res_gate * delta
        return final, delta


def load_short_cat_names() -> Dict[int, str]:
    cats = json.loads((P0_OUT / 'taxonomy' / 'categories_53_decoded.json').read_text())
    out = {0: 'Неизвестно'}
    for k, v in cats.items():
        out[int(k)] = v['name']
    return out


def format_history_prefix(h_cat: np.ndarray, h_typ: np.ndarray, cat_names: Dict[int, str], max_runs: int = 16) -> str:
    """Compress chronological history (oldest->newest) into concise Russian runs."""
    if len(h_cat) == 0:
        return '<|im_start|>user\nИстория Авито пуста.\nКандидаты:\n'

    hc = h_cat[:64][::-1]
    ht = h_typ[:64][::-1]
    runs: List[Tuple[int, int, int]] = []
    for c, t in zip(hc, ht):
        ci, ti = int(c), int(t)
        if ci <= 0:
            continue
        if runs and runs[-1][0] == ci and runs[-1][1] == ti:
            runs[-1] = (ci, ti, runs[-1][2] + 1)
        else:
            runs.append((ci, ti, 1))
    runs = runs[-max_runs:]
    parts = [f'{cat_names.get(c, "?")}({EVENT_SHORT.get(t, "?")}' + (f'×{n})' if n > 1 else ')') for c, t, n in runs]
    return '<|im_start|>user\nИстория Авито: ' + '; '.join(parts) + '\nКандидаты:\n'


def build_top24_dataset(
    shard: UnionShard,
    base_scores: np.ndarray,
    basis: Dict[str, np.ndarray],
    knots: Dict[str, np.ndarray],
    cat_names: Dict[int, str],
    tokenizer,
    top_k: int = 24,
    only_clicked_in_top: bool = False,
    max_feeds: int = 0,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Build compact list of Top-24 candidate feeds with pre-tokenized prefix & candidate texts."""
    c_off = shard.c_off
    h_off = shard.h_off
    Qr16 = basis['Q_reg'][:, :16].astype(np.float32)
    cat_means = basis['cat_means'].astype(np.float32)
    sign_f4 = float(knots['sign'])
    z_knots = knots['z_knots']
    a_knots = knots['age_knots']

    tok_cache: Dict[str, List[int]] = {}

    def enc_cached(s: str) -> List[int]:
        if s not in tok_cache:
            tok_cache[s] = tokenizer(s, add_special_tokens=False)['input_ids']
        return tok_cache[s]

    rng = np.random.default_rng(seed)
    n_f = shard.n_feeds
    feed_list = np.arange(n_f, dtype=np.int32)
    if only_clicked_in_top and max_feeds > 0:
        order = np.argsort(-(shard.dom + rng.uniform(0, 0.35, size=n_f)))
        feed_list = feed_list[order]

    items: List[Dict[str, object]] = []
    for fi in feed_list:
        a, b = int(c_off[fi]), int(c_off[fi + 1])
        m = b - a
        if m < 2:
            continue
        sc = base_scores[a:b]

        sc_mu, sc_sd = float(sc.mean()), max(float(sc.std()), 1e-4)
        sc_z = (sc - sc_mu) / sc_sd

        k = min(top_k, m)
        top_loc = np.argpartition(-sc_z, k - 1)[:k]
        top_loc = top_loc[np.argsort(-sc_z[top_loc])]
        rows = a + top_loc
        y_top = (shard.c_tgt[rows] > 0).astype(np.float32)
        if only_clicked_in_top and y_top.sum() < 0.5:
            continue

        f2_f = shard.c_f[a:b, 1]
        pos_f2 = f2_f[f2_f > 0]
        home_q = -999999
        if len(pos_f2) >= 3:
            qf2 = np.round(pos_f2 * 10000.0).astype(np.int64)
            uv, cnts = np.unique(qf2, return_counts=True)
            home_q = int(uv[np.argmax(cnts)])

        ha, hb = int(h_off[fi]), int(h_off[fi + 1])
        h_cat_f = shard.h_cat[ha:hb]
        h_typ_f = shard.h_typ[ha:hb]
        u_hc = set(int(x) for x in np.unique(h_cat_f) if x > 0)

        pref_txt = format_history_prefix(h_cat_f, h_typ_f, cat_names, max_runs=16)
        pref_ids = tokenizer(pref_txt, add_special_tokens=False)['input_ids']

        emb_raw = shard.emb_table[shard.c_eidx[rows]].astype(np.float32)
        en = np.linalg.norm(emb_raw, axis=1, keepdims=True)
        valid_e = en[:, 0] > 1e-6
        e_u = np.divide(emb_raw, np.maximum(en, 1e-6))
        e_pure = e_u - (e_u @ Qr16) @ Qr16.T
        e_pure = np.divide(e_pure, np.maximum(np.linalg.norm(e_pure, axis=1, keepdims=True), 1e-6))
        e_pure[~valid_e] = 0.0
        cc_top = shard.c_cat[rows]
        e_reg = (e_u - cat_means[cc_top]) @ Qr16
        e_reg = np.divide(e_reg, np.maximum(np.linalg.norm(e_reg, axis=1, keepdims=True), 1e-6))
        e_reg[~valid_e] = 0.0

        xu_top = shard.X[rows].astype(np.float32)
        cf_top = shard.c_f[rows].astype(np.float32)
        age_s = np.interp(sign_f4 * cf_top[:, 3], z_knots, a_knots)
        bz_top = sc_z[top_loc].astype(np.float32)
        brk_top = np.linspace(1.0, 0.0, k, dtype=np.float32)
        is_cold = (xu_top[:, 200] < 0.01).astype(np.float32)

        soft_f = np.concatenate(
            [e_pure, e_reg, xu_top, cf_top, bz_top[:, None], brk_top[:, None], is_cold[:, None]],
            axis=1,
        ).astype(np.float16)

        cand_toks: List[List[int]] = []
        for j in range(k):
            cn = cat_names.get(int(cc_top[j]), '?')
            ag = age_s[j]
            atag = '<1ч' if ag < 3600 else ('<24ч' if ag < 86400 else ('<7д' if ag < 7 * 86400 else 'стар'))
            f2v = cf_top[j, 1]
            rtag = 'нет' if f2v <= 0 else ('дом' if int(round(f2v * 10000.0)) == home_q else 'др')
            htag = 'ист' if int(cc_top[j]) in u_hc else 'нов'
            cand_toks.append(enc_cached(f'{cn}|{atag}|{rtag}|{htag}:'))

        items.append(
            {
                'fi': int(fi),
                'rows': rows.astype(np.int32),
                'pref_ids': pref_ids,
                'cand_toks': cand_toks,
                'soft_f': soft_f,
                'base_z': bz_top,
                'y': y_top,
                'dom': float(shard.dom[fi]),
            }
        )
        if max_feeds > 0 and len(items) >= max_feeds:
            break
    return items


def collate_top24(
    batch: List[Dict[str, object]],
    pad_id: int,
    soft_placeholder_id: int,
    shuffle_cands: bool,
    rng: np.random.Generator,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Assemble custom permutation-invariant 4D attention mask + shared candidate position IDs."""
    B = len(batch)
    K = max(len(x['base_z']) for x in batch)
    seqs = []
    p_lens = []
    pos_lists = []
    soft_pos = np.zeros((B, K), dtype=np.int64)
    soft_valid = np.zeros((B, K), dtype=bool)
    soft_feats = np.zeros((B, K, GroundedAvibeReranker.D_SOFT_IN), dtype=np.float32)
    base_z = np.full((B, K), -1e4, dtype=np.float32)
    y_mat = np.zeros((B, K), dtype=np.float32)
    dom_v = np.zeros(B, dtype=np.float32)
    perms: List[np.ndarray] = []

    for i, it in enumerate(batch):
        k = len(it['base_z'])
        perm = rng.permutation(k) if shuffle_cands else np.arange(k)
        perms.append(perm)
        pref = it['pref_ids']
        P = len(pref)
        p_lens.append(P)
        seq = list(pref)
        pids = list(range(P))
        for j, oj in enumerate(perm):
            ct = it['cand_toks'][int(oj)]

            seq.extend(ct)
            seq.append(soft_placeholder_id)
            pids.extend(range(P, P + len(ct) + 1))
            soft_pos[i, j] = len(seq) - 1
            soft_valid[i, j] = True
            soft_feats[i, j] = it['soft_f'][int(oj)].astype(np.float32)
            base_z[i, j] = it['base_z'][int(oj)]
            y_mat[i, j] = it['y'][int(oj)]
        dom_v[i] = it['dom']
        seqs.append(seq)
        pos_lists.append(pids)

    L = max(len(s) for s in seqs)
    ids = np.full((B, L), pad_id, dtype=np.int64)
    pos_ids = np.zeros((B, L), dtype=np.int64)

    am = np.full((B, 1, L, L), -1e4, dtype=np.float32)
    for i, (seq, pids, P) in enumerate(zip(seqs, pos_lists, p_lens)):
        sl = len(seq)
        ids[i, :sl] = seq
        pos_ids[i, :sl] = pids

        tril = np.tril(np.ones((P, P), dtype=bool))
        am[i, 0, :P, :P] = np.where(tril, 0.0, -1e4)

        if sl > P:
            am[i, 0, P:sl, :sl] = 0.0

        if sl < L:
            for pp in range(sl, L):
                am[i, 0, pp, pp] = 0.0

    return {
        'input_ids': torch.from_numpy(ids).to(device),
        'pos_ids': torch.from_numpy(pos_ids).to(device),
        'attn_mask_4d': torch.from_numpy(am).to(device),
        'soft_pos': torch.from_numpy(soft_pos).to(device),
        'soft_valid': torch.from_numpy(soft_valid).to(device),
        'soft_feats': torch.from_numpy(soft_feats).to(device),
        'base_logits': torch.from_numpy(base_z).to(device),
        'y': torch.from_numpy(y_mat).to(device),
        'dom': torch.from_numpy(dom_v).to(device),
        'perms': perms,
    }


@torch.no_grad()
def eval_and_scatter_top24(
    model: GroundedAvibeReranker,
    items: List[Dict[str, object]],
    shard: UnionShard,
    base_scores: np.ndarray,
    pad_id: int,
    soft_id: int,
    device: torch.device,
    bs: int = 24,
) -> Tuple[np.ndarray, float, float]:
    """Predict residual scores for Top-24 candidates and splice cleanly back into full-feed base_scores."""
    model.eval()

    full = np.zeros_like(base_scores, dtype=np.float32)
    c_off = shard.c_off
    for f in range(shard.n_feeds):
        a, b = int(c_off[f]), int(c_off[f + 1])
        if b <= a:
            continue
        sc = base_scores[a:b]
        sd = max(float(sc.std()), 1e-4)
        full[a:b] = (sc - float(sc.mean())) / sd - 10.0

    rng = np.random.default_rng(0)

    order = np.argsort([len(x['pref_ids']) + sum(len(t) + 1 for t in x['cand_toks']) for x in items])
    for s in range(0, len(order), bs):
        batch_items = [items[int(i)] for i in order[s : s + bs]]
        bt = collate_top24(batch_items, pad_id, soft_id, shuffle_cands=False, rng=rng, device=device)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            fin, _ = model(
                bt['input_ids'],
                bt['pos_ids'],
                bt['attn_mask_4d'],
                bt['soft_pos'],
                bt['soft_valid'],
                bt['soft_feats'],
                bt['base_logits'],
            )
        fin_np = fin.float().cpu().numpy()
        for bi, it in enumerate(batch_items):
            rows = it['rows']
            full[rows] = fin_np[bi, : len(rows)] + 10.0

    ndcg_base = exact_ndcg_pessimistic(base_scores, shard.c_tgt, shard.c_off)
    ndcg_rerank = exact_ndcg_pessimistic(full, shard.c_tgt, shard.c_off)
    return full, ndcg_base, ndcg_rerank


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--pe-dir', type=str, default='runs/prism_phase1/out/pairedge_v6')
    ap.add_argument('--pc-dir', type=str, default='runs/prism_phase1/out/paretoconv')
    ap.add_argument('--out-dir', type=str, default='runs/prism_phase1/out/avibe_top24')
    ap.add_argument('--max-train-feeds', type=int, default=80000)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1.5e-4)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--lora-r', type=int, default=16)
    ap.add_argument('--seed', type=int, default=303)
    args = ap.parse_args()

    t0 = time.time()
    args.max_train_feeds = min(args.max_train_feeds, 36000)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    HF_TMP.mkdir(parents=True, exist_ok=True)
    os.environ['HF_HOME'] = str(HF_TMP)
    log(f'Ensuring {AVIBE_REPO}@{AVIBE_REV[:10]} in {HF_TMP}...')
    model_path = snapshot_download(AVIBE_REPO, revision=AVIBE_REV)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    soft_id = tok.eos_token_id

    basis = dict(np.load(P0_OUT / 'disentangle' / 'disentangle_basis.npz'))
    knots = dict(np.load(P0_OUT / 'disentangle' / 'f4_age_knots.npz'))
    cat_names = load_short_cat_names()

    pe_dir = Path(args.pe_dir)
    pc_dir = Path(args.pc_dir)

    def blend_base(name: str) -> np.ndarray:
        p1 = np.load(pe_dir / f'{name}.npy')
        if (pc_dir / f'{name}.npy').exists():
            p2 = np.load(pc_dir / f'{name}.npy')
            return (0.55 * p1 + 0.45 * p2).astype(np.float32)
        return p1.astype(np.float32)

    val_shards = {h: UnionShard(STORE_ROOT / 'val', 'val', horizon=h, is_train=False) for h in ('fresh', 'k4', 'k7')}
    val_base = {h: blend_base(f'val_{h}') for h in ('fresh', 'k4', 'k7')}
    val_items = {
        h: build_top24_dataset(
            val_shards[h], val_base[h], basis, knots, cat_names, tok, top_k=24, only_clicked_in_top=False
        )
        for h in ('fresh', 'k4', 'k7')
    }
    log(f'Built Top-24 val datasets: { {h: len(v) for h, v in val_items.items()} }')

    log('Scoring 3 recent train shards with frozen PairEdge-V6-Union for Top-24 training shortlists...')
    pe_ck = torch.load(pe_dir / 'best.pt', map_location='cpu', weights_only=False)
    pe_args = pe_ck['args']
    pe_model = PairEdgeV6Union(d=pe_args['d'], heads=pe_args['heads'], le=pe_args['le'], ld=pe_args['ld']).to(device)
    sd = pe_model.state_dict()
    for k, v in pe_ck['ema'].items():
        if k in sd:
            sd[k].copy_(v.to(sd[k].dtype))
    pe_model.eval()

    train_items: List[Dict[str, object]] = []
    per_shard_cap = args.max_train_feeds // 3 + 1
    for sh_name in ('train_416_448', 'train_448_480', 'train_480_512'):
        sh = UnionShard(STORE_ROOT / sh_name, 'train', horizon='train', is_train=True, seed=args.seed)
        sc = predict_shard(pe_model, sh, device=device, batch_size=128)
        its = build_top24_dataset(
            sh,
            sc,
            basis,
            knots,
            cat_names,
            tok,
            top_k=24,
            only_clicked_in_top=True,
            max_feeds=per_shard_cap,
            seed=args.seed,
        )
        train_items.extend(its)
        log(f'  {sh_name}: extracted {len(its):,} hard Top-24 training feeds (total={len(train_items):,})')
        del sh, sc
        gc.collect()
    del pe_model, pe_ck
    torch.cuda.empty_cache()

    model = GroundedAvibeReranker(model_path, r=args.lora_r).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in trainable)
    log(
        f'Trainable parameters (LoRA + grounded projector + residual head): {n_tr / 1e6:.2f}M | VRAM={torch.cuda.memory_allocated() / 1e9:.2f} GB'
    )

    _, b_k7, r_k7_0 = eval_and_scatter_top24(
        model, val_items['k7'], val_shards['k7'], val_base['k7'], pad_id, soft_id, device
    )
    log(f'Step 0 sanity check (val_k7): base={b_k7:.5f} | init_rerank={r_k7_0:.5f} (diff={r_k7_0 - b_k7:+.5f})')

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.02, betas=(0.9, 0.95))
    steps_per_ep = math.ceil(len(train_items) / args.bs)
    total_steps = args.epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.08, anneal_strategy='cos'
    )

    rng = np.random.default_rng(args.seed)
    best_k4k7 = -1.0
    best_state = None
    history = []
    global_step = 0

    for ep in range(args.epochs):
        order = rng.permutation(len(train_items))
        model.train()
        loss_acc, n_b = 0.0, 0
        for s in range(0, len(order), args.bs):
            b_items = [train_items[int(i)] for i in order[s : s + args.bs]]
            bt = collate_top24(b_items, pad_id, soft_id, shuffle_cands=True, rng=rng, device=device)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                fin, delta = model(
                    bt['input_ids'],
                    bt['pos_ids'],
                    bt['attn_mask_4d'],
                    bt['soft_pos'],
                    bt['soft_valid'],
                    bt['soft_feats'],
                    bt['base_logits'],
                )

            sv = bt['soft_valid']
            y = bt['y'] * sv.float()
            w_f = 1.0 + 2.5 * bt['dom']
            p_tgt = y / y.sum(dim=1, keepdim=True).clamp_min(1e-6)
            log_p = F.log_softmax(fin.float().masked_fill(~sv, -1e4), dim=-1)
            l_list = (-(p_tgt * log_p).sum(dim=-1) * w_f).sum() / w_f.sum().clamp_min(1.0)
            diff = fin.float().unsqueeze(2) - fin.float().unsqueeze(1)
            pm = (y.unsqueeze(2) > 0.5) & (y.unsqueeze(1) < 0.5) & sv.unsqueeze(2) & sv.unsqueeze(1)
            l_pair = (
                (F.softplus(-diff) * pm.float()).sum() / pm.float().sum().clamp_min(1.0) if pm.any() else l_list * 0.0
            )
            l_reg = 0.01 * (delta.float().pow(2) * sv.float()).sum() / sv.float().sum().clamp_min(1.0)
            loss = l_list + 0.35 * l_pair + l_reg

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            global_step += 1
            loss_acc += float(loss.item())
            n_b += 1

            if global_step % 500 == 0 or global_step == total_steps:
                log(
                    f'[AvibeTop24] step {global_step}/{total_steps} loss={loss_acc / max(n_b, 1):.4f} '
                    f'gate={float(model.res_gate.item()):.4f} gain={float(model.soft_gain.item()):.3f} '
                    f'lr={sched.get_last_lr()[0]:.2e} elapsed={(time.time() - t0) / 60:.1f}m'
                )
                loss_acc, n_b = 0.0, 0

            if global_step % 750 == 0 or global_step == total_steps:
                met = {'step': global_step}
                preds_cur = {}
                for hk in ('fresh', 'k4', 'k7'):
                    sc_r, nb, nr = eval_and_scatter_top24(
                        model, val_items[hk], val_shards[hk], val_base[hk], pad_id, soft_id, device
                    )
                    met[f'base_{hk}'] = round(nb, 5)
                    met[f'rerank_{hk}'] = round(nr, 5)
                    met[f'delta_{hk}'] = round(nr - nb, 5)
                    preds_cur[hk] = sc_r
                met['rerank_k4k7_mean'] = round(0.5 * (met['rerank_k4'] + met['rerank_k7']), 5)
                history.append(met)
                log(
                    f'  >>> VAL AvibeTop24 [step {global_step}]: '
                    f'fresh={met["rerank_fresh"]:.5f}({met["delta_fresh"]:+.5f}) '
                    f'k4={met["rerank_k4"]:.5f}({met["delta_k4"]:+.5f}) '
                    f'k7={met["rerank_k7"]:.5f}({met["delta_k7"]:+.5f})'
                )
                if met['rerank_k4k7_mean'] > best_k4k7:
                    best_k4k7 = met['rerank_k4k7_mean']
                    t_names = {n for n, p in model.named_parameters() if p.requires_grad}
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in t_names}
                    torch.save(
                        {'trainable': best_state, 'args': vars(args), 'best_metrics': met}, out_dir / 'best_lora.pt'
                    )
                    for hk, pv in preds_cur.items():
                        np.save(out_dir / f'val_{hk}.npy', pv)
                    (out_dir / 'progress.json').write_text(
                        json.dumps({'best_metrics': met, 'history': history}, indent=2)
                    )
                    log(f'  *** NEW BEST AvibeTop24 k4k7={best_k4k7:.5f} saved! ***')
                    upload_p1_async(out_dir, 'avibe_top24')
                model.train()

    log('Running Grounded AvibeTop24 TEST inference...')
    ck = torch.load(out_dir / 'best_lora.pt', map_location='cpu', weights_only=False)
    sd = model.state_dict()
    for k, v in ck['trainable'].items():
        sd[k].copy_(v.to(sd[k].dtype))
    test_sh = UnionShard(STORE_ROOT / 'test', 'test', horizon='test', is_train=False)
    test_base = blend_base('test')
    test_items = build_top24_dataset(
        test_sh, test_base, basis, knots, cat_names, tok, top_k=24, only_clicked_in_top=False
    )
    test_rerank, _, _ = eval_and_scatter_top24(model, test_items, test_sh, test_base, pad_id, soft_id, device)
    np.save(out_dir / 'test.npy', test_rerank)
    log(f'Saved AvibeTop24 test.npy: shape={test_rerank.shape} finite={np.isfinite(test_rerank).all()}')

    audit = {
        'model': 'Grounded-Hybrid-AvitoTech-avibe-8B-Top24',
        'args': vars(args),
        'n_train_feeds': len(train_items),
        'best_metrics': ck['best_metrics'],
        'history': history,
        'total_minutes': round((time.time() - t0) / 60.0, 1),
    }
    (out_dir / 'audit.json').write_text(json.dumps(audit, indent=2))
    upload_p1(out_dir, 'avibe_top24')

    shutil.rmtree(HF_TMP, ignore_errors=True)
    log('Grounded Hybrid configured model Top-24 COMPLETE & HF cache cleaned!')


if __name__ == '__main__':
    main()
