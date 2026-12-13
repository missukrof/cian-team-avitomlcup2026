from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple


PYLIB = os.environ.get('PRISM_PYLIB', 'runs/prism_phase0/pylib')
if PYLIB and PYLIB not in sys.path:
    sys.path.insert(0, PYLIB)
os.environ.setdefault('HF_HOME', 'runs/prism_phase0/hf_cache')

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (
    OUT_ROOT,
    STORE_ROOT,
    exact_feed_ndcg,
    load_split_store,
    log,
    upload_to_gdrive,
    within_feed_auc,
)

AVIBE_REPO = os.environ.get('AVIBE_MODEL_ID', '')
AVIBE_REV = '101f2ec423f0ae0ad069437b40407df1896f7cfd'


def cat_display_text(info: Dict[str, str]) -> str:
    """Rich concise Russian category phrase for configured model."""
    v = info['vertical']
    n = info['name']
    ex = info.get('examples', '')
    if ex:
        return f'{v} — {n} ({ex})'
    return f'{v} — {n}'


def cat_short_label(info: Dict[str, str]) -> str:
    return f'{info["vertical"]}: {info["name"]}'


@torch.no_grad()
def continuation_logprob_batched(
    model,
    tokenizer,
    prefix: str,
    continuations: List[str],
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    """Exact sum of log p(continuation_tokens | prefix) for a shared prefix and list of continuations."""
    pref_ids = tokenizer(prefix, add_special_tokens=False)['input_ids']
    cont_ids_list = [tokenizer(c, add_special_tokens=False)['input_ids'] for c in continuations]
    n = len(continuations)
    out = np.zeros(n, dtype=np.float64)
    p_len = len(pref_ids)

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        chunk_c = cont_ids_list[s:e]
        max_len = max(p_len + len(ci) for ci in chunk_c)
        B = len(chunk_c)
        ids = torch.zeros((B, max_len), dtype=torch.long, device=device)
        att = torch.zeros((B, max_len), dtype=torch.long, device=device)
        for r, ci in enumerate(chunk_c):
            seq = pref_ids + ci
            L = len(seq)
            ids[r, :L] = torch.tensor(seq, dtype=torch.long, device=device)
            att[r, :L] = 1
        logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits

        lp = torch.log_softmax(logits[:, p_len - 1 : -1].float(), dim=-1)
        tgt = ids[:, p_len:]
        gathered = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        for r, ci in enumerate(chunk_c):
            out[s + r] = float(gathered[r, : len(ci)].sum().item())
    return out


@torch.no_grad()
def extract_category_embeddings(
    model,
    tokenizer,
    cats: Dict[str, Dict[str, str]],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract centered L2-normalized category representations from last 4 hidden layers of avibe."""
    log('Extracting E_avibe category embeddings (53 categories, mean of last 4 layers)...')
    D = int(model.config.hidden_size)
    E_raw = np.zeros((54, D), dtype=np.float32)

    templates = [
        '<|im_start|>user\nКатегория объявлений на Авито: {desc}<|im_end|>\n<|im_start|>assistant\n',
        '<|im_start|>user\nОпиши интересы покупателя Авито в разделе: {desc}<|im_end|>\n<|im_start|>assistant\n',
    ]
    for c in range(1, 54):
        info = cats[str(c)]
        desc = cat_display_text(info)
        vecs = []
        for tpl in templates:
            txt = tpl.format(desc=desc)
            enc = tokenizer(txt, return_tensors='pt', add_special_tokens=False).to(device)
            out = model(**enc, output_hidden_states=True, use_cache=False)

            hs = torch.stack(out.hidden_states[-4:], dim=0).float().mean(dim=0)[0]
            v = 0.5 * hs.mean(dim=0) + 0.5 * hs[-1]
            v = v / v.norm().clamp_min(1e-6)
            vecs.append(v.cpu().numpy())
        v_avg = np.mean(vecs, axis=0)
        E_raw[c] = (v_avg / max(float(np.linalg.norm(v_avg)), 1e-6)).astype(np.float32)

    active = E_raw[1:54].astype(np.float64)
    mu = active.mean(axis=0, keepdims=True)
    ac = active - mu
    ac_n = ac / np.maximum(np.linalg.norm(ac, axis=1, keepdims=True), 1e-8)
    U, S, _ = np.linalg.svd(ac_n, full_matrices=False)
    E_64 = np.zeros((54, 64), dtype=np.float32)
    k = min(64, U.shape[1])
    proj = U[:, :k] * S[:k]
    proj = proj / np.maximum(np.linalg.norm(proj, axis=1, keepdims=True), 1e-8)
    E_64[1:54, :k] = proj.astype(np.float32)

    E_centered = np.zeros((54, D), dtype=np.float32)
    E_centered[1:54] = ac_n.astype(np.float32)
    return E_centered, E_64


@torch.no_grad()
def extract_transition_pmi(
    model,
    tokenizer,
    cats: Dict[str, Dict[str, str]],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract 54x54 asymmetric cross-need PMI matrices for browse and contact intents."""
    log('Extracting T_avibe_browse and T_avibe_contact (53x53 exact continuation_logprob PMI)...')
    t0 = time.time()
    cont_labels = [cat_short_label(cats[str(c)]) for c in range(1, 54)]

    browse_templates = [
        (
            '<|im_start|>user\nПользователь Авито недавно просматривал объявления в категории «{src}». '
            'В какую категорию объявлений он скорее всего перейдёт дальше?<|im_end|>\n<|im_start|>assistant\n',
            '<|im_start|>user\nВ какую категорию объявлений на Авито пользователь перейдёт дальше?<|im_end|>\n<|im_start|>assistant\n',
        ),
        (
            '<|im_start|>user\nИстория просмотров покупателя на Авито: {src_full}. '
            'Какой другой раздел Авито ему также интересен?<|im_end|>\n<|im_start|>assistant\n',
            '<|im_start|>user\nКакой раздел Авито интересен покупателю?<|im_end|>\n<|im_start|>assistant\n',
        ),
    ]
    contact_templates = [
        (
            '<|im_start|>user\nПользователь Авито только что написал продавцу или позвонил по объявлению из категории «{src}». '
            'Какая категория объявлений понадобится ему следующей?<|im_end|>\n<|im_start|>assistant\n',
            '<|im_start|>user\nКакая категория объявлений на Авито понадобится пользователю следующей?<|im_end|>\n<|im_start|>assistant\n',
        ),
        (
            '<|im_start|>user\nПокупатель Авито активно ищет и связывается с продавцами в категории: {src_full}. '
            'Какие сопутствующие объявления он откроет в ленте?<|im_end|>\n<|im_start|>assistant\n',
            '<|im_start|>user\nКакие объявления покупатель откроет в ленте Авито?<|im_end|>\n<|im_start|>assistant\n',
        ),
    ]

    def run_set(tpls, tag: str) -> np.ndarray:
        M = np.zeros((54, 54), dtype=np.float64)
        for ti, (ctx_t, neu_t) in enumerate(tpls):
            neu_lp = continuation_logprob_batched(model, tokenizer, neu_t, cont_labels, device, batch_size=53)
            for c_src in range(1, 54):
                info = cats[str(c_src)]
                pref = ctx_t.format(src=cat_short_label(info), src_full=cat_display_text(info))
                cond_lp = continuation_logprob_batched(model, tokenizer, pref, cont_labels, device, batch_size=53)

                M[c_src, 1:54] += (cond_lp - neu_lp) / len(tpls)
            log(f'  [{tag}] template {ti + 1}/{len(tpls)} done ({time.time() - t0:.1f}s)')
        return M.astype(np.float32)

    T_browse = run_set(browse_templates, 'T_browse')
    T_contact = run_set(contact_templates, 'T_contact')
    return T_browse, T_contact


@torch.no_grad()
def extract_satiation_and_priors(
    model,
    tokenizer,
    cats: Dict[str, Dict[str, str]],
    events: Dict[str, Dict[str, str]],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    log('Extracting S_avibe (54x11) and P_avibe (54x6) via exact yes/no log-odds...')
    yes_no = ['Да', 'Нет']

    S_avibe = np.zeros((54, 11), dtype=np.float32)
    s_tpls = [
        '<|im_start|>user\nПользователь Авито только что выполнил действие «{ev}» в категории «{cat}». '
        'Откроет ли он ещё объявления из этой же категории в ближайшей ленте? Ответь одним словом: Да или Нет.<|im_end|>\n<|im_start|>assistant\n',
        '<|im_start|>user\nНа Авито покупатель сделал «{ev}» для объявления из раздела {cat_full}. '
        'Сохранится ли у него интерес смотреть другие варианты в этой же категории? Ответь: Да или Нет.<|im_end|>\n<|im_start|>assistant\n',
    ]
    for c in range(1, 54):
        info = cats[str(c)]
        for t in range(1, 11):
            ev_desc = events[str(t)]['ru_name']
            val = 0.0
            for tpl in s_tpls:
                pref = tpl.format(ev=ev_desc, cat=cat_short_label(info), cat_full=cat_display_text(info))
                lp = continuation_logprob_batched(model, tokenizer, pref, yes_no, device, batch_size=2)
                val += (lp[0] - lp[1]) / len(s_tpls)
            S_avibe[c, t] = float(val)

    prior_questions = [
        (
            'delivery_friendly',
            'В категории Авито «{cat_full}» покупатели часто заказывают товары с Авито Доставкой из других городов и регионов? Ответь: Да или Нет.',
        ),
        (
            'freshness_sensitive',
            'В категории Авито «{cat_full}» выгодные объявления разбирают за первые часы после публикации, поэтому свежесть объявления критически важна? Ответь: Да или Нет.',
        ),
        (
            'single_purchase_closure',
            'В категории Авито «{cat_full}» пользователь обычно покупает один объект и после сделки надолго прекращает искать в этой категории? Ответь: Да или Нет.',
        ),
        (
            'high_comparison_browse',
            'В категории Авито «{cat_full}» покупатели обычно просматривают и сравнивают десятки разных объявлений перед выбором? Ответь: Да или Нет.',
        ),
        (
            'pro_seller_dense',
            'В категории Авито «{cat_full}» значительную долю объявлений размещают профессиональные продавцы, компании и магазины с десятками однотипных позиций? Ответь: Да или Нет.',
        ),
        (
            'local_inspection',
            'В категории Авито «{cat_full}» сделка почти всегда требует личной встречи или осмотра в своём городе? Ответь: Да или Нет.',
        ),
    ]
    P_avibe = np.zeros((54, len(prior_questions)), dtype=np.float32)
    for c in range(1, 54):
        cf = cat_display_text(cats[str(c)])
        for j, (_, q) in enumerate(prior_questions):
            pref = f'<|im_start|>user\n{q.format(cat_full=cf)}<|im_end|>\n<|im_start|>assistant\n'
            lp = continuation_logprob_batched(model, tokenizer, pref, yes_no, device, batch_size=2)
            P_avibe[c, j] = float(lp[0] - lp[1])
    return S_avibe, P_avibe


def build_split_avibe_features(
    split: str,
    store: Dict[str, np.ndarray],
    E_64: np.ndarray,
    T_browse: np.ndarray,
    T_contact: np.ndarray,
    S_avibe: np.ndarray,
    P_avibe: np.ndarray,
    T_emp_pmi: np.ndarray,
    deep_types: List[int],
) -> Tuple[np.ndarray, List[str]]:
    """Build 18 compact zero-leakage per-candidate semantic features from avibe offline tensors."""
    c_off = store['f_c_off']
    h_off = store['f_h_off']
    c_cat = np.clip(store['c_cat'], 0, 53).astype(np.int64)
    h_cat = np.clip(store['h_cat'], 0, 53).astype(np.int64)
    h_typ = np.clip(store['h_typ'], 0, 10).astype(np.int64)
    c_f = store['c_f']
    n_c = len(c_cat)
    n_f = len(c_off) - 1

    E_cos = (E_64 @ E_64.T).astype(np.float32)

    P_z = np.zeros_like(P_avibe)
    mu_p = P_avibe[1:54].mean(axis=0, keepdims=True)
    sd_p = np.maximum(P_avibe[1:54].std(axis=0, keepdims=True), 1e-6)
    P_z[1:54] = (P_avibe[1:54] - mu_p) / sd_p

    Tb_full = T_browse.copy()
    Tc_full = T_contact.copy()
    Tb_off = T_browse.copy()
    np.fill_diagonal(Tb_off, -10.0)
    Tc_off = T_contact.copy()
    np.fill_diagonal(Tc_off, -10.0)

    feat_names = [
        'avibe_Tb_max',
        'avibe_Tb_decay',
        'avibe_Tb_offdiag_max',
        'avibe_Tc_deep_max',
        'avibe_Tc_decay',
        'avibe_Ecos_max',
        'avibe_Ecos_decay',
        'avibe_S_cat_mean',
        'avibe_S_cat_min',
        'avibe_Tb_feed_z',
        'avibe_nohist_Tb_max',
        'avibe_hybrid_cross',
        'avibe_P_delivery',
        'avibe_P_freshness',
        'avibe_P_closure',
        'avibe_P_comparison',
        'avibe_P_deliv_x_f2zero',
        'avibe_P_fresh_x_f4',
    ]
    X = np.zeros((n_c, len(feat_names)), dtype=np.float32)

    mask_off = np.ones((54, 54), dtype=bool)
    np.fill_diagonal(mask_off, False)
    mask_off[0, :] = False
    mask_off[:, 0] = False
    T_hyb = np.zeros((54, 54), dtype=np.float32)
    emp_z = (T_emp_pmi - T_emp_pmi[mask_off].mean()) / max(float(T_emp_pmi[mask_off].std()), 1e-6)
    av_z = (T_browse - T_browse[mask_off].mean()) / max(float(T_browse[mask_off].std()), 1e-6)
    T_hyb = (0.5 * emp_z + 0.5 * av_z).astype(np.float32)

    decay_w = np.exp(-np.arange(256, dtype=np.float32) / 16.0)
    deep_set = np.zeros(11, dtype=bool)
    for dt in deep_types:
        if 0 <= dt <= 10:
            deep_set[dt] = True

    X[:, 12] = P_z[c_cat, 0]
    X[:, 13] = P_z[c_cat, 1]
    X[:, 14] = P_z[c_cat, 2]
    X[:, 15] = P_z[c_cat, 3]
    X[:, 16] = P_z[c_cat, 0] * (c_f[:, 1] == 0).astype(np.float32)
    X[:, 17] = P_z[c_cat, 1] * np.nan_to_num(c_f[:, 3], nan=0.0)

    for f in range(n_f):
        ca, cb = int(c_off[f]), int(c_off[f + 1])
        ha, hb = int(h_off[f]), int(h_off[f + 1])
        if cb <= ca or hb <= ha:
            continue
        cc = c_cat[ca:cb]
        hc = h_cat[ha:hb]
        ht = h_typ[ha:hb]
        valid_h = hc > 0
        if not valid_h.any():
            continue
        hv_idx = np.nonzero(valid_h)[0]
        hc_v = hc[hv_idx]
        ht_v = ht[hv_idx]
        w = decay_w[hv_idx]
        w_n = w / w.sum()

        u_hc = np.unique(hc_v)

        w_per_cat = np.zeros(54, dtype=np.float32)
        np.add.at(w_per_cat, hc_v, w_n)
        w_u = w_per_cat[u_hc]

        tb_sub = Tb_full[u_hc][:, cc]
        tc_sub = Tc_full[u_hc][:, cc]
        ec_sub = E_cos[u_hc][:, cc]
        hy_sub = T_hyb[u_hc][:, cc]

        X[ca:cb, 0] = tb_sub.max(axis=0)
        X[ca:cb, 1] = w_u @ tb_sub
        X[ca:cb, 2] = Tb_off[u_hc][:, cc].max(axis=0)
        X[ca:cb, 4] = w_u @ tc_sub
        X[ca:cb, 5] = ec_sub.max(axis=0)
        X[ca:cb, 6] = w_u @ ec_sub
        X[ca:cb, 11] = w_u @ hy_sub

        dm = deep_set[ht_v]
        if dm.any():
            u_deep_c = np.unique(hc_v[dm])
            X[ca:cb, 3] = Tc_full[u_deep_c][:, cc].max(axis=0)

        v1 = X[ca:cb, 1]
        s1 = float(v1.std())
        if s1 > 1e-6:
            X[ca:cb, 9] = (v1 - v1.mean()) / s1

        in_h = np.isin(cc, u_hc)
        X[ca:cb, 10] = np.where(~in_h, X[ca:cb, 2], 0.0)

        if in_h.any():
            for uc in np.intersect1d(np.unique(cc), u_hc):
                typs_uc = ht_v[hc_v == uc]
                sv = S_avibe[uc, typs_uc]
                m_c = cc == uc
                X[ca:cb, 7][m_c] = float(sv.mean())
                X[ca:cb, 8][m_c] = float(sv.min())

    log(f'  Built M3 avibe features for {split}: shape={X.shape}')
    return X, feat_names


def main() -> None:
    t0 = time.time()
    tax_dir = OUT_ROOT / 'taxonomy'
    out_dir = OUT_ROOT / 'avibe'
    out_dir.mkdir(parents=True, exist_ok=True)

    cats = json.loads((tax_dir / 'categories_53_decoded.json').read_text())
    events = json.loads((tax_dir / 'events_10_decoded.json').read_text())
    emp = dict(np.load(tax_dir / 'taxonomy_empirical.npz'))

    deep_types = [int(k) for k, v in events.items() if v.get('is_deep', False)]
    log(f'Loaded 53 decoded categories & 10 decoded events (deep_types={deep_types})')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log(f'Loading {AVIBE_REPO}@{AVIBE_REV[:10]} in bf16 on {device}...')
    tok = AutoTokenizer.from_pretrained(AVIBE_REPO, revision=AVIBE_REV, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            AVIBE_REPO,
            revision=AVIBE_REV,
            dtype=torch.bfloat16,
            attn_implementation='sdpa',
            use_kernels=False,
            local_files_only=True,
        )
        .to(device)
        .eval()
    )
    log(f'Model loaded on {device} (VRAM={torch.cuda.memory_allocated() / 1e9:.2f} GB)')

    E_raw, E_64 = extract_category_embeddings(model, tok, cats, device)
    T_browse, T_contact = extract_transition_pmi(model, tok, cats, device)
    S_avibe, P_avibe = extract_satiation_and_priors(model, tok, cats, events, device)

    del model
    torch.cuda.empty_cache()

    np.save(out_dir / 'E_avibe_raw.npy', E_raw)
    np.save(out_dir / 'E_avibe_64.npy', E_64)
    np.save(out_dir / 'T_avibe_browse.npy', T_browse)
    np.save(out_dir / 'T_avibe_contact.npy', T_contact)
    np.save(out_dir / 'S_avibe.npy', S_avibe)
    np.save(out_dir / 'P_avibe.npy', P_avibe)

    mask_off = np.ones((54, 54), dtype=bool)
    np.fill_diagonal(mask_off, False)
    mask_off[0, :] = False
    mask_off[:, 0] = False
    valid_pairs = mask_off & (emp['T_adj'] >= 500)
    rare_pairs = mask_off & (emp['T_adj'] >= 50) & (emp['T_adj'] < 500)
    E_cos = E_64 @ E_64.T

    corr_audit = {
        'T_browse_vs_T_pmi_spearman': round(
            float(spearmanr(T_browse[valid_pairs], emp['T_pmi'][valid_pairs]).statistic), 4
        ),
        'T_browse_vs_T_pmi_pearson': round(
            float(pearsonr(T_browse[valid_pairs], emp['T_pmi'][valid_pairs]).statistic), 4
        ),
        'T_contact_vs_T_pmi_spearman': round(
            float(spearmanr(T_contact[valid_pairs], emp['T_pmi'][valid_pairs]).statistic), 4
        ),
        'T_browse_vs_Click_nohist_spearman': round(
            float(spearmanr(T_browse[valid_pairs], emp['Click_nohist_loglift'][valid_pairs]).statistic), 4
        ),
        'T_browse_vs_T_pmi_rare_spearman': round(
            float(spearmanr(T_browse[rare_pairs], emp['T_pmi'][rare_pairs]).statistic), 4
        )
        if rare_pairs.sum() > 20
        else None,
        'E_avibe_cos_vs_128D_centroid_cos_spearman': round(
            float(spearmanr(E_cos[mask_off], emp['Cos_cat'][mask_off]).statistic), 4
        ),
        'P_delivery_vs_1minus_f2home_spearman': round(
            float(spearmanr(P_avibe[1:54, 0], 1.0 - emp['f2_home_rate'][1:54]).statistic), 4
        ),
        'P_freshness_vs_neg_log_age_spearman': round(
            float(spearmanr(P_avibe[1:54, 1], -np.log1p(emp['age_q_hours'][1:54, 2])).statistic), 4
        ),
        'P_local_vs_f2home_spearman': round(float(spearmanr(P_avibe[1:54, 5], emp['f2_home_rate'][1:54]).statistic), 4),
    }
    log(f'Avibe vs 583M-History Ground-Truth Alignment Audit: {json.dumps(corr_audit, indent=2)}')

    val_store = load_split_store(STORE_ROOT / 'val', load_hist=True)
    X_val, feat_names = build_split_avibe_features(
        'val', val_store, E_64, T_browse, T_contact, S_avibe, P_avibe, emp['T_pmi'], deep_types
    )
    np.save(out_dir / 'prism_m3_avibe_val.npy', X_val)
    (out_dir / 'feature_names.json').write_text(json.dumps(feat_names, indent=2))

    c_off = val_store['f_c_off']
    h_off = val_store['f_h_off']
    c_cat = val_store['c_cat']
    h_cat = val_store['h_cat']
    tgt = val_store['c_tgt']
    nohist_row_mask = np.zeros(len(c_cat), dtype=bool)
    nohist_clk_feed_mask = np.zeros(len(c_off) - 1, dtype=bool)
    for f in range(len(c_off) - 1):
        ca, cb = int(c_off[f]), int(c_off[f + 1])
        ha, hb = int(h_off[f]), int(h_off[f + 1])
        u_hc = np.unique(h_cat[ha:hb])
        nh = ~np.isin(c_cat[ca:cb], u_hc)
        nohist_row_mask[ca:cb] = nh
        if (tgt[ca:cb][nh] > 0).any():
            nohist_clk_feed_mask[f] = True

    emp_dec = np.zeros(len(c_cat), dtype=np.float32)
    decay_w = np.exp(-np.arange(256, dtype=np.float32) / 16.0)
    T_emp = emp['T_pmi']
    for f in range(len(c_off) - 1):
        ca, cb = int(c_off[f]), int(c_off[f + 1])
        ha, hb = int(h_off[f]), int(h_off[f + 1])
        hc = h_cat[ha:hb]
        vh = hc > 0
        if not vh.any():
            continue
        hv_i = np.nonzero(vh)[0]
        w = decay_w[hv_i]
        w /= w.sum()
        wp = np.zeros(54, dtype=np.float32)
        np.add.at(wp, hc[hv_i], w)
        uh = np.unique(hc[hv_i])
        emp_dec[ca:cb] = wp[uh] @ T_emp[uh][:, np.clip(c_cat[ca:cb], 0, 53)]

    val_audit = {
        'nohist_clicked_feeds': int(nohist_clk_feed_mask.sum()),
        'nohist_clicked_feed_pct': round(100.0 * float(nohist_clk_feed_mask.mean()), 2),
        'all_feeds': {
            'avibe_Tb_decay_wfAUC': round(within_feed_auc(X_val[:, 1], tgt, c_off)[0], 5),
            'avibe_Ecos_decay_wfAUC': round(within_feed_auc(X_val[:, 6], tgt, c_off)[0], 5),
            'emp_Tpmi_decay_wfAUC': round(within_feed_auc(emp_dec, tgt, c_off)[0], 5),
            'hybrid_cross_wfAUC': round(within_feed_auc(X_val[:, 11], tgt, c_off)[0], 5),
        },
        'zero_history_rows_only': {
            'avibe_Tb_max_wfAUC': round(within_feed_auc(X_val[:, 0], tgt, c_off, mask=nohist_row_mask)[0], 5),
            'avibe_Tb_decay_wfAUC': round(within_feed_auc(X_val[:, 1], tgt, c_off, mask=nohist_row_mask)[0], 5),
            'avibe_Tc_decay_wfAUC': round(within_feed_auc(X_val[:, 4], tgt, c_off, mask=nohist_row_mask)[0], 5),
            'avibe_Ecos_decay_wfAUC': round(within_feed_auc(X_val[:, 6], tgt, c_off, mask=nohist_row_mask)[0], 5),
            'emp_Tpmi_decay_wfAUC': round(within_feed_auc(emp_dec, tgt, c_off, mask=nohist_row_mask)[0], 5),
            'hybrid_cross_wfAUC': round(within_feed_auc(X_val[:, 11], tgt, c_off, mask=nohist_row_mask)[0], 5),
        },
    }
    log(f'VAL Zero-History-Category Precheck: {json.dumps(val_audit, indent=2)}')

    test_store = load_split_store(STORE_ROOT / 'test', load_hist=True)
    X_test, _ = build_split_avibe_features(
        'test', test_store, E_64, T_browse, T_contact, S_avibe, P_avibe, emp['T_pmi'], deep_types
    )
    np.save(out_dir / 'prism_m3_avibe_test.npy', X_test)

    audit = {
        'model': f'{AVIBE_REPO}@{AVIBE_REV}',
        'corr_audit': corr_audit,
        'val_audit': val_audit,
        'elapsed_sec': round(time.time() - t0, 1),
    }
    (out_dir / 'm3_audit.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False))
    log(f'Module 3 complete in {audit["elapsed_sec"]}s! Uploading to Google Drive...')
    upload_to_gdrive(out_dir, 'avibe')


if __name__ == '__main__':
    main()
