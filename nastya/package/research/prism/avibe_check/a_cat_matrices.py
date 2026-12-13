import glob
import json
import os
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out_a')
os.makedirs(OUT, exist_ok=True)
cats = json.load(open(os.path.join(HERE, 'categories_53_decoded.json')))
codes = sorted(int(k) for k in cats)
name = {int(k): v['name'] for k, v in cats.items()}
ex = {int(k): v.get('examples', '') for k, v in cats.items()}
PRE_H = 'Пользователь сайта объявлений Авито недавно смотрел объявления в категории «{h}» ({e}). Следующее объявление, которое он откроет, — из категории «'
PRE_0 = 'Пользователь сайта объявлений Авито откроет объявление из категории «'


def snap(repo):
    p = glob.glob(os.path.join(HERE, 'hf', 'hub', 'models--' + repo.replace('/', '--'), 'snapshots', '*'))
    assert p, repo
    return p[0]


@torch.no_grad()
def score(model, tok, prefixes, conts, bs=32):
    """sum log-prob of each continuation given its prefix (pairs)."""
    out = np.zeros(len(prefixes))
    for i in range(0, len(prefixes), bs):
        P, Cc = prefixes[i : i + bs], conts[i : i + bs]
        ids, lab = [], []
        for p, c in zip(P, Cc):
            a = tok(p, add_special_tokens=False)['input_ids']
            b = tok(c, add_special_tokens=False)['input_ids']
            if tok.bos_token_id is not None:
                a = [tok.bos_token_id] + a
            ids.append(a + b)
            lab.append([-100] * len(a) + b)
        L = max(map(len, ids))
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        x = torch.tensor([s + [pad] * (L - len(s)) for s in ids], device='cuda')
        y = torch.tensor([s + [-100] * (L - len(s)) for s in lab], device='cuda')
        att = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in ids], device='cuda')
        hs = model.model(input_ids=x, attention_mask=att).last_hidden_state[:, :-1]
        tgt = y[:, 1:]
        m = tgt != -100
        rows, cols = m.nonzero(as_tuple=True)
        lg = model.lm_head(hs[rows, cols]).float()
        g = torch.log_softmax(lg, -1).gather(-1, tgt[rows, cols].unsqueeze(-1)).squeeze(-1)
        tot = torch.zeros(len(P), device='cuda').index_add_(0, rows, g)
        out[i : i + len(P)] = tot.cpu().numpy()
    return out


res = {}
for tag, repo in (('avibe', os.environ.get('AVIBE_MODEL_ID', '')), ('qwen3', 'Qwen/Qwen3-8B-Base')):
    t0 = time.time()
    path = snap(repo)
    tok = AutoTokenizer.from_pretrained(path)
    model = (
        AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to('cuda').eval()
    )
    conts = [name[c] + '».' for c in codes]
    prior = score(model, tok, [PRE_0] * len(codes), conts)
    pre, con, hh, cc = [], [], [], []
    for h in codes:
        for c in codes:
            pre.append(PRE_H.format(h=name[h], e=ex[h]))
            con.append(name[c] + '».')
            hh.append(h)
            cc.append(c)
    cond = score(model, tok, pre, con)
    C = np.zeros((54, 54))
    C[np.array(hh), np.array(cc)] = cond
    lse = lambda v: v - np.log(np.exp(v - v.max()).sum()) - v.max()
    q0 = np.zeros(54)
    q0[codes] = lse(prior)
    Q = np.zeros((54, 54))
    for h in codes:
        Q[h, codes] = lse(C[h, codes])
    PMI = np.zeros((54, 54))
    PMI[np.ix_(codes, codes)] = Q[np.ix_(codes, codes)] - q0[codes][None, :]
    np.save(f'{OUT}/T_{tag}_cond.npy', Q)
    np.save(f'{OUT}/T_{tag}_pmi.npy', PMI)
    np.save(f'{OUT}/prior_{tag}.npy', q0)
    diag = float(np.mean([PMI[h, h] for h in codes]))
    off = float(np.mean([PMI[h, c] for h in codes for c in codes if c != h]))
    top = {name[h]: [name[c] for c in sorted(codes, key=lambda c: -PMI[h, c]) if c != h][:3] for h in codes[:8]}
    res[tag] = dict(seconds=round(time.time() - t0), pmi_diag_mean=diag, pmi_off_mean=off, top3_examples=top)
    print(tag, json.dumps(res[tag], ensure_ascii=False)[:900], flush=True)
    del model
    torch.cuda.empty_cache()
Pa, Pq = np.load(f'{OUT}/T_avibe_pmi.npy'), np.load(f'{OUT}/T_qwen3_pmi.npy')
D = Pa - Pq
np.save(f'{OUT}/T_delta_pmi.npy', D)
ix = np.ix_(codes, codes)
off = ~np.eye(len(codes), dtype=bool)
res['corr_pmi_avibe_qwen_offdiag'] = float(np.corrcoef(Pa[ix][off], Pq[ix][off])[0, 1])
Tb = (
    np.load(os.path.join(HERE, 'T_avibe_browse.npy'))
    if os.path.exists(os.path.join(HERE, 'T_avibe_browse.npy'))
    else None
)
if Tb is not None:
    res['corr_new_avibe_vs_module3_Tb_offdiag'] = float(np.corrcoef(Pa[ix][off], Tb[ix][off])[0, 1])
    res['corr_delta_vs_module3_Tb_offdiag'] = float(np.corrcoef(D[ix][off], Tb[ix][off])[0, 1])
json.dump(res, open(os.path.join(HERE, 'a_cat_matrices.json'), 'w'), ensure_ascii=False, indent=1)
print('SAVED', json.dumps({k: v for k, v in res.items() if k.startswith('corr')}), flush=True)
