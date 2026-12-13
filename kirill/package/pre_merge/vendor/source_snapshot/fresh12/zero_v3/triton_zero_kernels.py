"""Custom Triton 3.8.0 fused kernels for Zero-V3 (etype/funnel 4D elimination + O(BM) pos/incat losses)."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor


try:
    import triton
    import triton.language as tlang

    HAS_TRITON = True
except ImportError:
    triton = None
    tlang = None
    HAS_TRITON = False


LN_DECAY_095 = math.log(0.95)
BLOCK_H_ETYPE = 64
BLOCK_M_LOSS = 64


if HAS_TRITON:

    @triton.jit
    def _etype_funnel_kernel(  # type: ignore[no-untyped-def]  # noqa: ANN202
        sim_ptr,  # noqa: ANN001
        cat_ptr,  # noqa: ANN001
        hx_ptr,  # noqa: ANN001
        hm_ptr,  # noqa: ANN001
        hv_ptr,  # noqa: ANN001
        ded_ptr,  # noqa: ANN001
        rep2_ptr,  # noqa: ANN001
        cm_ptr,  # noqa: ANN001
        et_max_ptr,  # noqa: ANN001
        et_cnt_ptr,  # noqa: ANN001
        funnel_ptr,  # noqa: ANN001
        n_cand,  # noqa: ANN001
        n_hist,  # noqa: ANN001
        block_h: tlang.constexpr,
        ln_decay: tlang.constexpr,
    ):
        b_idx, m_idx = tlang.program_id(0), tlang.program_id(1)
        bm_idx = b_idx * n_cand + m_idx
        et_offs = tlang.arange(0, 16)
        et_slot, et_ids = et_offs < 10, et_offs + 1
        is_valid = tlang.load(cm_ptr + bm_idx) != 0
        c_cat = tlang.load(cat_ptr + bm_idx)

        max_cos = tlang.full([16], -2.0, dtype=tlang.float32)
        has_et = tlang.zeros([16], dtype=tlang.int32)
        cat_cnt = tlang.zeros([16], dtype=tlang.float32)
        ded_dec_num, ded_dec_den, ded_sum, ded_cnt = 0.0, 0.0, 0.0, 0.0
        rep2_max, rep2_sum, rep2_cnt = -2.0, 0.0, 0.0

        sim_row, h_row = sim_ptr + bm_idx * n_hist, b_idx * n_hist
        for h_start in range(0, n_hist, block_h):
            h_offs = h_start + tlang.arange(0, block_h)
            in_h = h_offs < n_hist
            h_addr = h_row + h_offs

            sim = tlang.load(sim_row + h_offs, mask=in_h, other=0.0)
            packed = tlang.load(hx_ptr + h_addr, mask=in_h, other=0)
            hist_m = (tlang.load(hm_ptr + h_addr, mask=in_h, other=0) != 0) & in_h
            hist_v = (tlang.load(hv_ptr + h_addr, mask=in_h, other=0) != 0) & in_h
            ded = (tlang.load(ded_ptr + h_addr, mask=in_h, other=0) != 0) & in_h
            rep2 = (tlang.load(rep2_ptr + h_addr, mask=in_h, other=0) != 0) & in_h

            is_e = ((packed >> 8) & 255)[None, :] == et_ids[:, None]
            valid_e = is_e & hist_v[None, :]
            has_et = has_et | tlang.max(valid_e.to(tlang.int32), axis=1)
            max_cos = tlang.maximum(
                max_cos, tlang.max(tlang.where(valid_e, sim[None, :], -2.0), axis=1)
            )
            same_cat_e = is_e & hist_m[None, :] & ((packed & 255)[None, :] == c_cat)
            cat_cnt = cat_cnt + tlang.sum(same_cat_e.to(tlang.float32), axis=1)

            decay_w = tlang.where(
                ded, tlang.exp(h_offs.to(tlang.float32) * ln_decay), 0.0
            )
            ded_dec_num = ded_dec_num + tlang.sum(sim * decay_w, axis=0)
            ded_dec_den = ded_dec_den + tlang.sum(decay_w, axis=0)
            ded_f = ded.to(tlang.float32)
            ded_sum = ded_sum + tlang.sum(sim * ded_f, axis=0)
            ded_cnt = ded_cnt + tlang.sum(ded_f, axis=0)

            rep2_f = rep2.to(tlang.float32)
            rep2_max = tlang.maximum(
                rep2_max, tlang.max(tlang.where(rep2, sim, -2.0), axis=0)
            )
            rep2_sum = rep2_sum + tlang.sum(sim * rep2_f, axis=0)
            rep2_cnt = rep2_cnt + tlang.sum(rep2_f, axis=0)

        tlang.store(
            et_max_ptr + bm_idx * 10 + et_offs,
            tlang.where((has_et > 0) & is_valid, max_cos, 0.0),
            mask=et_slot,
        )
        tlang.store(
            et_cnt_ptr + bm_idx * 10 + et_offs,
            tlang.where(is_valid, tlang.log(1.0 + cat_cnt), 0.0),
            mask=et_slot,
        )

        f_base = funnel_ptr + bm_idx * 4
        tlang.store(
            f_base + 0,
            tlang.where(is_valid, ded_dec_num / tlang.maximum(ded_dec_den, 1e-6), 0.0),
        )
        tlang.store(
            f_base + 1,
            tlang.where(is_valid, ded_sum / tlang.maximum(ded_cnt, 1.0), 0.0),
        )
        tlang.store(f_base + 2, tlang.where(is_valid & (rep2_cnt > 0.5), rep2_max, 0.0))
        tlang.store(
            f_base + 3,
            tlang.where(is_valid, rep2_sum / tlang.maximum(rep2_cnt, 1.0), 0.0),
        )

    @triton.jit
    def _pairwise_pos_kernel(  # type: ignore[no-untyped-def]  # noqa: ANN202
        scores_ptr,  # noqa: ANN001
        pos_ptr,  # noqa: ANN001
        ok_ptr,  # noqa: ANN001
        loss_i_ptr,  # noqa: ANN001
        cnt_i_ptr,  # noqa: ANN001
        grad_i_ptr,  # noqa: ANN001
        n_cand,  # noqa: ANN001
        block_m: tlang.constexpr,
    ):
        b_idx = tlang.program_id(0)
        i_offs = tlang.program_id(1) * block_m + tlang.arange(0, block_m)
        in_i = i_offs < n_cand
        base = b_idx * n_cand

        z_i = tlang.load(scores_ptr + base + i_offs, mask=in_i, other=0.0)
        pos_i = tlang.load(pos_ptr + base + i_offs, mask=in_i, other=0.0)
        ok_i = (tlang.load(ok_ptr + base + i_offs, mask=in_i, other=0) != 0) & in_i

        loss_acc = tlang.zeros([block_m], dtype=tlang.float32)
        cnt_acc = tlang.zeros([block_m], dtype=tlang.float32)
        grad_acc = tlang.zeros([block_m], dtype=tlang.float32)

        for j_start in range(0, n_cand, block_m):
            j_offs = j_start + tlang.arange(0, block_m)
            in_j = j_offs < n_cand
            z_j = tlang.load(scores_ptr + base + j_offs, mask=in_j, other=0.0)
            pos_j = tlang.load(pos_ptr + base + j_offs, mask=in_j, other=0.0)
            ok_j = (tlang.load(ok_ptr + base + j_offs, mask=in_j, other=0) != 0) & in_j

            both_ok = ok_i[:, None] & ok_j[None, :]
            lt_mask = both_ok & (pos_i[:, None] < pos_j[None, :])
            gt_mask = both_ok & (pos_j[None, :] < pos_i[:, None])

            x_ij = z_j[None, :] - z_i[:, None]
            exp_neg_abs = tlang.exp(-tlang.abs(x_ij))
            sp_ij = tlang.maximum(x_ij, 0.0) + tlang.log(1.0 + exp_neg_abs)
            sig_pos = 1.0 / (1.0 + exp_neg_abs)
            sig_ij = tlang.where(x_ij >= 0.0, sig_pos, 1.0 - sig_pos)
            sig_ji = 1.0 - sig_ij

            loss_acc = loss_acc + tlang.sum(tlang.where(lt_mask, sp_ij, 0.0), axis=1)
            cnt_acc = cnt_acc + tlang.sum(lt_mask.to(tlang.float32), axis=1)
            grad_acc = grad_acc + tlang.sum(
                tlang.where(gt_mask, sig_ji, 0.0) - tlang.where(lt_mask, sig_ij, 0.0),
                axis=1,
            )

        tlang.store(loss_i_ptr + base + i_offs, loss_acc, mask=in_i)
        tlang.store(cnt_i_ptr + base + i_offs, cnt_acc, mask=in_i)
        tlang.store(grad_i_ptr + base + i_offs, grad_acc, mask=in_i)

    @triton.jit
    def _incat_pass1_kernel(  # type: ignore[no-untyped-def]  # noqa: ANN202
        scores_ptr,  # noqa: ANN001
        pos_ptr,  # noqa: ANN001
        cat_ptr,  # noqa: ANN001
        ok_ptr,  # noqa: ANN001
        cat_cnt_ptr,  # noqa: ANN001
        tgt_logit_ptr,  # noqa: ANN001
        lse_pred_ptr,  # noqa: ANN001
        n_cand,  # noqa: ANN001
        inv_temp,  # noqa: ANN001
        block_m: tlang.constexpr,
    ):
        b_idx = tlang.program_id(0)
        i_offs = tlang.program_id(1) * block_m + tlang.arange(0, block_m)
        in_i = i_offs < n_cand
        base = b_idx * n_cand

        pos_i = tlang.load(pos_ptr + base + i_offs, mask=in_i, other=0.0)
        cat_i = tlang.load(cat_ptr + base + i_offs, mask=in_i, other=0)
        ok_i = (tlang.load(ok_ptr + base + i_offs, mask=in_i, other=0) != 0) & in_i

        cnt_acc = tlang.zeros([block_m], dtype=tlang.float32)
        rank_acc = tlang.zeros([block_m], dtype=tlang.float32)
        max_pred = tlang.full([block_m], -1e30, dtype=tlang.float32)
        sum_exp = tlang.zeros([block_m], dtype=tlang.float32)

        for j_start in range(0, n_cand, block_m):
            j_offs = j_start + tlang.arange(0, block_m)
            in_j = j_offs < n_cand
            z_j = tlang.load(scores_ptr + base + j_offs, mask=in_j, other=0.0)
            pos_j = tlang.load(pos_ptr + base + j_offs, mask=in_j, other=0.0)
            cat_j = tlang.load(cat_ptr + base + j_offs, mask=in_j, other=0)
            ok_j = (tlang.load(ok_ptr + base + j_offs, mask=in_j, other=0) != 0) & in_j

            same = ok_i[:, None] & ok_j[None, :] & (cat_i[:, None] == cat_j[None, :])
            cnt_acc = cnt_acc + tlang.sum(same.to(tlang.float32), axis=1)
            rank_acc = rank_acc + tlang.sum(
                (same & (pos_j[None, :] < pos_i[:, None])).to(tlang.float32), axis=1
            )

            tile_vals = tlang.where(same, z_j[None, :], -1e30)
            tile_max = tlang.max(tile_vals, axis=1)
            new_max = tlang.maximum(max_pred, tile_max)
            sum_exp = sum_exp * tlang.exp(max_pred - new_max) + tlang.sum(
                tlang.where(same, tlang.exp(tile_vals - new_max[:, None]), 0.0), axis=1
            )
            max_pred = new_max

        lse_pred = max_pred + tlang.log(tlang.maximum(sum_exp, 1e-30))
        tlang.store(cat_cnt_ptr + base + i_offs, cnt_acc, mask=in_i)
        tlang.store(tgt_logit_ptr + base + i_offs, -rank_acc * inv_temp, mask=in_i)
        tlang.store(lse_pred_ptr + base + i_offs, lse_pred, mask=in_i)

    @triton.jit
    def _incat_pass2_kernel(  # type: ignore[no-untyped-def]  # noqa: ANN202
        scores_ptr,  # noqa: ANN001
        cat_ptr,  # noqa: ANN001
        ok_ptr,  # noqa: ANN001
        cat_cnt_ptr,  # noqa: ANN001
        tgt_logit_ptr,  # noqa: ANN001
        lse_pred_ptr,  # noqa: ANN001
        ce_i_ptr,  # noqa: ANN001
        grad_i_ptr,  # noqa: ANN001
        n_cand,  # noqa: ANN001
        block_m: tlang.constexpr,
    ):
        b_idx = tlang.program_id(0)
        i_offs = tlang.program_id(1) * block_m + tlang.arange(0, block_m)
        in_i = i_offs < n_cand
        base = b_idx * n_cand

        z_i = tlang.load(scores_ptr + base + i_offs, mask=in_i, other=0.0)
        cat_i = tlang.load(cat_ptr + base + i_offs, mask=in_i, other=0)
        ok_i = (tlang.load(ok_ptr + base + i_offs, mask=in_i, other=0) != 0) & in_i
        cat_cnt_i = tlang.load(cat_cnt_ptr + base + i_offs, mask=in_i, other=0.0)
        tgt_i = tlang.load(tgt_logit_ptr + base + i_offs, mask=in_i, other=0.0)
        lse_pred_i = tlang.load(lse_pred_ptr + base + i_offs, mask=in_i, other=0.0)

        max_tgt = tlang.full([block_m], -1e30, dtype=tlang.float32)
        sum_exp = tlang.zeros([block_m], dtype=tlang.float32)
        for j_start in range(0, n_cand, block_m):
            j_offs = j_start + tlang.arange(0, block_m)
            in_j = j_offs < n_cand
            cat_j = tlang.load(cat_ptr + base + j_offs, mask=in_j, other=0)
            ok_j = (tlang.load(ok_ptr + base + j_offs, mask=in_j, other=0) != 0) & in_j
            tgt_j = tlang.load(tgt_logit_ptr + base + j_offs, mask=in_j, other=0.0)

            same = ok_i[:, None] & ok_j[None, :] & (cat_i[:, None] == cat_j[None, :])
            tile_vals = tlang.where(same, tgt_j[None, :], -1e30)
            tile_max = tlang.max(tile_vals, axis=1)
            new_max = tlang.maximum(max_tgt, tile_max)
            sum_exp = sum_exp * tlang.exp(max_tgt - new_max) + tlang.sum(
                tlang.where(same, tlang.exp(tile_vals - new_max[:, None]), 0.0), axis=1
            )
            max_tgt = new_max

        lse_tgt = max_tgt + tlang.log(tlang.maximum(sum_exp, 1e-30))
        multi_i = ok_i & (cat_cnt_i >= 1.5)
        diff_tgt = tlang.minimum(tlang.maximum(tgt_i - lse_tgt, -80.0), 0.0)
        target_p = tlang.where(multi_i, tlang.exp(diff_tgt), 0.0)
        log_p = tlang.where(multi_i, z_i - lse_pred_i, 0.0)
        pred_p = tlang.where(
            multi_i, tlang.exp(tlang.minimum(z_i - lse_pred_i, 0.0)), 0.0
        )
        ce_i = -target_p * log_p
        grad_i = tlang.where(multi_i, pred_p - target_p, 0.0)

        tlang.store(ce_i_ptr + base + i_offs, ce_i, mask=in_i)
        tlang.store(grad_i_ptr + base + i_offs, grad_i, mask=in_i)


@torch.compiler.disable
def fused_etype_stats_triton(
    sim_ch: Tensor,
    cand_cat: Tensor,
    hist_packed: Tensor,
    hist_mask: Tensor,
    hist_valid: Tensor,
    is_dedup: Tensor,
    is_rep2: Tensor,
    cand_mask: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute (et_max_cos [B,M,10], et_cat_cnt [B,M,10], funnel4 [B,M,4]) in SRAM with 0 4D allocations."""
    if not HAS_TRITON or not sim_ch.is_cuda:
        raise RuntimeError("fused_etype_stats_triton requires CUDA and Triton")
    bsz, n_cand, n_hist = sim_ch.shape
    sim_f = sim_ch.float().contiguous()
    cat_i = cand_cat.long().contiguous()
    hx_i = hist_packed.long().contiguous()
    hm_b = hist_mask.to(torch.int8).contiguous()
    hv_b = hist_valid.to(torch.int8).contiguous()
    ded_b = is_dedup.to(torch.int8).contiguous()
    rep2_b = is_rep2.to(torch.int8).contiguous()
    cm_b = cand_mask.to(torch.int8).contiguous()

    et_max = torch.empty((bsz, n_cand, 10), device=sim_ch.device, dtype=torch.float32)
    et_cnt = torch.empty((bsz, n_cand, 10), device=sim_ch.device, dtype=torch.float32)
    funnel4 = torch.empty((bsz, n_cand, 4), device=sim_ch.device, dtype=torch.float32)

    _etype_funnel_kernel[(bsz, n_cand)](
        sim_f,
        cat_i,
        hx_i,
        hm_b,
        hv_b,
        ded_b,
        rep2_b,
        cm_b,
        et_max,
        et_cnt,
        funnel4,
        n_cand,
        n_hist,
        block_h=BLOCK_H_ETYPE,
        ln_decay=LN_DECAY_095,
    )
    return et_max, et_cnt, funnel4


class _PairwisePosLossFn(torch.autograd.Function):
    """SRAM-tiled O(BM) forward + O(BM) backward pairwise logistic loss over pos_i < pos_j."""

    @staticmethod
    def forward(
        ctx: Any,
        pos_scores: Tensor,
        positions: Tensor,
        mask: Tensor,
        prand: Tensor,
    ) -> Tensor:
        bsz, n_cand = pos_scores.shape
        scores_f = pos_scores.float().contiguous()
        pos_f = positions.float().contiguous()
        ok_b = (
            (mask & (positions >= 0) & (prand[:, None] < 0.5))
            .to(torch.int8)
            .contiguous()
        )

        loss_i = torch.empty(
            (bsz, n_cand), device=pos_scores.device, dtype=torch.float32
        )
        cnt_i = torch.empty(
            (bsz, n_cand), device=pos_scores.device, dtype=torch.float32
        )
        grad_i = torch.empty(
            (bsz, n_cand), device=pos_scores.device, dtype=torch.float32
        )

        grid = (bsz, triton.cdiv(n_cand, BLOCK_M_LOSS))
        _pairwise_pos_kernel[grid](
            scores_f, pos_f, ok_b, loss_i, cnt_i, grad_i, n_cand, block_m=BLOCK_M_LOSS
        )

        pair_cnt = cnt_i.sum(dim=1)
        valid_feed = (pair_cnt > 0.5).float()
        denom_feeds = valid_feed.sum().clamp_min(1.0)
        denom_pairs = pair_cnt.clamp_min(1.0)
        per_feed = loss_i.sum(dim=1) / denom_pairs
        loss = (per_feed * valid_feed).sum() / denom_feeds
        scale = valid_feed / (denom_pairs * denom_feeds)

        ctx.save_for_backward(grad_i, scale)
        ctx.in_dtype = pos_scores.dtype
        return loss

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None, None, None]:
        grad_i, scale = ctx.saved_tensors
        grad_scores = (grad_output.float() * grad_i * scale[:, None]).to(ctx.in_dtype)
        return grad_scores, None, None, None


class _IncatListwisePosLossFn(torch.autograd.Function):
    """SRAM-tiled 2-pass O(BM) forward + O(BM) backward within-category listwise pos loss."""

    @staticmethod
    def forward(
        ctx: Any,
        incat_scores: Tensor,
        positions: Tensor,
        categories: Tensor,
        mask: Tensor,
        prand: Tensor,
        temperature: float,
    ) -> Tensor:
        bsz, n_cand = incat_scores.shape
        scores_f = incat_scores.float().contiguous()
        pos_f = positions.float().contiguous()
        cat_i = categories.long().contiguous()
        ok = mask & (positions >= 0) & (prand[:, None] < 0.5)
        ok_b = ok.to(torch.int8).contiguous()

        cat_cnt = torch.empty(
            (bsz, n_cand), device=incat_scores.device, dtype=torch.float32
        )
        tgt_logit = torch.empty(
            (bsz, n_cand), device=incat_scores.device, dtype=torch.float32
        )
        lse_pred = torch.empty(
            (bsz, n_cand), device=incat_scores.device, dtype=torch.float32
        )
        ce_i = torch.empty(
            (bsz, n_cand), device=incat_scores.device, dtype=torch.float32
        )
        grad_i = torch.empty(
            (bsz, n_cand), device=incat_scores.device, dtype=torch.float32
        )

        grid = (bsz, triton.cdiv(n_cand, BLOCK_M_LOSS))
        inv_temp = 1.0 / float(temperature)
        _incat_pass1_kernel[grid](
            scores_f,
            pos_f,
            cat_i,
            ok_b,
            cat_cnt,
            tgt_logit,
            lse_pred,
            n_cand,
            inv_temp,
            block_m=BLOCK_M_LOSS,
        )
        _incat_pass2_kernel[grid](
            scores_f,
            cat_i,
            ok_b,
            cat_cnt,
            tgt_logit,
            lse_pred,
            ce_i,
            grad_i,
            n_cand,
            block_m=BLOCK_M_LOSS,
        )

        multi_f = (ok & (cat_cnt >= 1.5)).float()
        n_multi_cats = (multi_f / cat_cnt.clamp_min(1.0)).sum(dim=1)
        valid_feed = (prand < 0.5).float() * (n_multi_cats > 0.5).float()
        denom_feeds = valid_feed.sum().clamp_min(1.0)
        denom_cats = n_multi_cats.clamp_min(1.0)
        per_feed_ce = ce_i.sum(dim=1) / denom_cats
        loss = (per_feed_ce * valid_feed).sum() / denom_feeds
        scale = valid_feed / (denom_cats * denom_feeds)

        ctx.save_for_backward(grad_i, scale)
        ctx.in_dtype = incat_scores.dtype
        return loss

    @staticmethod
    def backward(
        ctx: Any, grad_output: Tensor
    ) -> tuple[Tensor, None, None, None, None, None]:
        grad_i, scale = ctx.saved_tensors
        grad_scores = (grad_output.float() * grad_i * scale[:, None]).to(ctx.in_dtype)
        return grad_scores, None, None, None, None, None


def fused_pairwise_pos_loss_triton(
    pos_scores: Tensor, positions: Tensor, mask: Tensor, prand: Tensor
) -> Tensor:
    """Fused Triton pairwise_pos_loss with exact O(BM) forward & backward and zero CPU-GPU sync."""
    if not HAS_TRITON or not pos_scores.is_cuda:
        raise RuntimeError("fused_pairwise_pos_loss_triton requires CUDA and Triton")
    out: Tensor = _PairwisePosLossFn.apply(pos_scores, positions, mask, prand)  # type: ignore[no-untyped-call]
    return out


def fused_incat_listwise_pos_loss_triton(
    incat_scores: Tensor,
    positions: Tensor,
    categories: Tensor,
    mask: Tensor,
    prand: Tensor,
    temperature: float = 3.0,
) -> Tensor:
    """Fused Triton incat_listwise_pos_loss with exact O(BM) forward & backward and zero CPU-GPU sync."""
    if not HAS_TRITON or not incat_scores.is_cuda:
        raise RuntimeError(
            "fused_incat_listwise_pos_loss_triton requires CUDA and Triton"
        )
    out: Tensor = _IncatListwisePosLossFn.apply(  # type: ignore[no-untyped-call]
        incat_scores, positions, categories, mask, prand, temperature
    )
    return out
