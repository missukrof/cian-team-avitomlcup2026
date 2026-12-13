from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from . import common as C
from .llm import TARGETS, LLMRanker, LoRALinear, load_ranker, lora_modules, save_ranker
from .model import Store


def svd_lora(m: LoRALinear) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B = m.lora_B.detach().float() * m.scale
    A = m.lora_A.detach().float()
    Qb, Rb = torch.linalg.qr(B)
    Qa, Ra = torch.linalg.qr(A.T)
    u, s, vh = torch.linalg.svd(Rb @ Ra.T)
    rs = s.sqrt()
    return (Qb @ u) * rs, rs.unsqueeze(1) * (vh @ Qa.T), s


def svd_delta(W: torch.Tensor, W0: torch.Tensor, kmax: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(B', A', s): top-kmax factors of W - W0 (float32) and its whole singular spectrum"""
    dW = W.detach().float() - W0.to(W.device).float()
    U, s, Vh = torch.linalg.svd(dW, full_matrices=False)
    k = min(kmax, len(s))
    rs = s[:k].sqrt()
    return U[:, :k] * rs, rs.unsqueeze(1) * Vh[:k], s


def install(model: LLMRanker, kmax: int, log=print) -> dict:
    spectra = {}
    for name, m in lora_modules(model).items():
        Bf, Af, s = svd_lora(m)
        m.lora_B = nn.Parameter(Bf.contiguous(), requires_grad=False)
        m.lora_A = nn.Parameter(Af.contiguous(), requires_grad=False)
        m.scale, m.r, m.rank = 1.0, len(s), len(s)
        spectra[name] = s.cpu()
    full_layers = sorted({int(k.split('.')[2]) for k in model.full_base})
    for i in full_layers:
        layer = model.backbone.layers[i]
        for sub in ('self_attn', 'mlp'):
            parent = getattr(layer, sub)
            for t in TARGETS:
                if not hasattr(parent, t):
                    continue
                lin = getattr(parent, t)
                W0 = model.full_base[f'backbone.layers.{i}.{sub}.{t}.weight']
                Bf, Af, s = svd_delta(lin.weight, W0, kmax)
                base = nn.Linear(
                    lin.in_features, lin.out_features, bias=False, device=lin.weight.device, dtype=torch.float32
                )
                with torch.no_grad():
                    base.weight.copy_(W0.float())
                new = LoRALinear.from_factors(base, Bf, Af)
                for p in new.parameters():
                    p.requires_grad_(False)
                setattr(parent, t, new)
                spectra[f'backbone.layers.{i}.{sub}.{t}'] = s.cpu()
    log(f'PHLoRA: {len(spectra)} matrices ({len(full_layers)} fully trained layers -> top {kmax})')
    return spectra


def set_rank(model: LLMRanker, k: int) -> None:
    for m in lora_modules(model).values():
        m.rank = min(k, m.r)


def energy_table(spectra: dict, ranks: list[int]) -> dict:
    """mean share of the squared singular values kept at each rank, per projection type"""
    out = {}
    for t in TARGETS:
        ss = [s for n, s in spectra.items() if n.endswith('.' + t)]
        if not ss:
            continue
        out[t] = {
            k: round(float(np.mean([float((s[:k] ** 2).sum() / (s**2).sum().clamp_min(1e-30)) for s in ss])), 4)
            for k in ranks
        }
    return out


def compressed_state(model: LLMRanker, k: int) -> dict:
    sd = {}
    full_layers = {int(n.split('.')[2]) for n in model.full_base}
    for name, v in model.state_dict().items():
        if not name.startswith('backbone.'):
            sd[name] = v.detach().cpu().clone()
        elif name.endswith('.lora_A') or name.endswith('.lora_B'):
            v = v.detach().float().cpu()
            kk = min(k, v.shape[0] if name.endswith('.lora_A') else v.shape[1])
            if name.endswith('.lora_A'):
                z = torch.zeros(k, v.shape[1])
                z[:kk] = v[:kk]
            else:
                z = torch.zeros(v.shape[0], k)
                z[:, :kk] = v[:, :kk]
            sd[name] = z
        elif name.startswith('backbone.layers.') and 'norm' in name and int(name.split('.')[2]) in full_layers:
            sd[name] = v.detach().cpu().clone()
    return sd


def main(argv=None) -> dict:
    from .llm_train import metrics, pick, score, store_for, write_member

    ap = argparse.ArgumentParser(
        prog='avito-ranker-v2 llm-phlora', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('tag', help='trained LLM ranker artifacts/llm_<tag>.pt')
    ap.add_argument('--ranks', default='1,2,4,8,16,32,64')
    ap.add_argument('--kmax', type=int, default=64, help='rank kept from the SVD of fully trained matrices')
    ap.add_argument('--tol', type=float, default=0.0003)
    ap.add_argument('--budget', type=int, default=32768, help='padded tokens per scoring batch')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--score_test', action='store_true')
    ap.add_argument('--bf16', action='store_true', help='score in the training precision (noisy, see above)')
    ap.add_argument('--no_tf32', action='store_true', help='full float32 matmuls (several times slower than TF32)')
    a = ap.parse_args(argv)
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f}s] {m}', flush=True)
    dev = pick(a.device)
    if a.no_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    dtype = torch.bfloat16 if a.bf16 else torch.float32
    model, cfg = load_ranker(C.ART / f'llm_{a.tag}.pt', dev, dtype=dtype)
    log(
        f'scoring precision: {"bf16" if a.bf16 else "float32" + (" (TF32 matmuls)" if dev.type == "cuda" and not a.no_tf32 else "")}'
    )
    va = store_for('val', cfg)
    kd = C.ART / 'key8_val.parquet'
    import polars as pl

    val_key = pl.read_parquet(kd) if kd.exists() else None
    S_full = score(model, va, dev, a.budget, a.workers)
    ref = metrics(va, S_full, val_key)
    log(f'uncompressed: {ref}')
    spectra = install(model, a.kmax, log)
    rmax = max(m.r for m in lora_modules(model).values())
    ranks = sorted({int(x) for x in a.ranks.split(',') if int(x) <= rmax} | {rmax})
    log('energy kept per rank: ' + json.dumps(energy_table(spectra, ranks)))
    rows = {}
    for k in ranks:
        set_rank(model, k)
        S = score(model, va, dev, a.budget, a.workers)
        r = metrics(va, S, val_key, ref_scores=S_full)
        rows[k] = r
        log(f'rank {k}: {r}')
    full = rows[rmax]
    noise = max(abs(full['A'] - ref['A']), abs(full['B'] - ref['B']))
    ctrl = noise <= 5e-4 and full['rho_ref'] >= 0.999
    log(
        f'CONTROL full rank {rmax}: dA {full["A"] - ref["A"]:+.5f}, dB {full["B"] - ref["B"]:+.5f}, rho {full["rho_ref"]} -> '
        f'{"PASS" if ctrl else "FAIL"}'
    )
    if not ctrl:
        raise SystemExit(
            'PHLoRA control failed: the full-rank model does not reproduce the uncompressed one (noise or a bug); '
            'rerun with --no_tf32'
        )
    if noise > a.tol / 2:
        log(
            f'note: precision noise {noise:.5f} is more than half of tol {a.tol} — near the boundary the rule compares rounding'
        )
    ok = [k for k in ranks if rows[k]['A'] >= ref['A'] - a.tol and rows[k]['B'] >= ref['B'] - a.tol]
    res = {'uncompressed': ref, 'ranks': rows, 'energy': energy_table(spectra, ranks), 'tol': a.tol}
    if not ok:
        log(f'RULE: no rank within {a.tol} of the uncompressed model on both halves -> no compression')
        res['chosen'] = None
        C.art(f'result_llm_{a.tag}_phlora.json').write_text(json.dumps(res, indent=1))
        return res
    k = min(ok)
    set_rank(model, k)
    n_ad = sum(m.lora_A[: m.rank].numel() + m.lora_B[:, : m.rank].numel() for m in lora_modules(model).values())
    cfg_k = dict(cfg, phlora=k, full_top=0, r=k, alpha=float(k), dropout=0.0)
    path = C.art(f'llm_{a.tag}_ph{k}.pt')
    torch.save({'state': compressed_state(model, k), 'cfg': cfg_k}, path)
    log(
        f'RULE: chosen rank {k} ({n_ad / 1e6:.2f} M adapter parameters) -> {path.name}; reloading it for the member files'
    )
    del model
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    model, cfg_k = load_ranker(path, dev, dtype=dtype)
    out = write_member(model, cfg_k, f'llm_{a.tag}_ph{k}', dev, a.budget, a.workers, val_key, a.score_test, log)
    res.update(chosen=k, adapter_params=n_ad, reloaded=out)
    C.art(f'result_llm_{a.tag}_phlora.json').write_text(json.dumps(res, indent=1))
    log('done')
    return res


if __name__ == '__main__':
    sys.exit(0 if main() is not None else 1)
