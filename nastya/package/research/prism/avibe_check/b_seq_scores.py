import os
import glob, json, os, sys, time
import numpy as np, polars as pl, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
split = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else os.environ.get('AVIBE_MODEL_ID', '')
tag = 'avibe' if 'avibe' in repo else 'qwen3'
OUT = os.path.join(HERE, 'out_b')
os.makedirs(OUT, exist_ok=True)
C3 = os.path.join(os.environ['CUP3_DATA_DIR'], split)
ld = lambda k: np.load(f'{C3}/{k}.npy')
cl = ld('c_len').astype(np.int64)
hl = ld('h_len').astype(np.int64)
ccat = ld('c_cat').astype(np.int64)
hcat = ld('h_cat').astype(np.int64)
het = ld('h_et').astype(np.int64)
fid = ld('feed_id').astype(np.int64)
coff = np.r_[0, np.cumsum(cl)]
hoff = np.r_[0, np.cumsum(hl)]
cats = json.load(open(f'{HERE}/categories_53_decoded.json'))
name = {int(k): v['name'] for k, v in cats.items()}
name[0] = 'без категории'
ACT = {
    1: 'просмотр',
    2: 'изучение карточки',
    3: 'изучение карточки',
    4: 'в избранное',
    5: 'доставка',
    6: 'доставка',
    7: 'открыл контакты',
    8: 'заказ с доставкой',
    9: 'звонок или сообщение',
    10: 'сделка',
}


def prompt(f):
    h0, h1 = hoff[f], hoff[f + 1]
    ev = list(zip(hcat[h0:h1][:12][::-1].tolist(), het[h0:h1][:12][::-1].tolist()))
    lines = []
    for c, t in ev:
        s = f'{name.get(c, "без категории")}: {ACT.get(t, "действие")}'
        if lines and lines[-1][0] == s:
            lines[-1][1] += 1
        else:
            lines.append([s, 1])
    hist = '\n'.join(f'- {s}' + (f' ×{n}' if n > 1 else '') for s, n in lines) if lines else '- (история пуста)'
    return f'История действий пользователя на Авито (от старых к новым):\n{hist}\nСледующее объявление, которое он откроет, — из категории «'


path = glob.glob(os.path.join(HERE, 'hf', 'hub', 'models--' + repo.replace('/', '--'), 'snapshots', '*'))[0]
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to('cuda').eval()
cont_ids = {c: tok(name[c] + '».', add_special_tokens=False)['input_ids'] for c in name}
rows_f, rows_c, rows_v = [], [], []
t0 = time.time()
nfv = len(cl)
with torch.no_grad():
    for f in range(nfv):
        cs = np.unique(ccat[coff[f] : coff[f + 1]]).tolist()
        p = tok(prompt(f), add_special_tokens=False)['input_ids']
        if tok.bos_token_id is not None:
            p = [tok.bos_token_id] + p
        o = model(input_ids=torch.tensor([p], device='cuda'), use_cache=True)
        last = torch.log_softmax(o.logits[0, -1].float(), -1)
        pkv = o.past_key_values
        n = len(cs)
        pkv.batch_repeat_interleave(n)
        seqs = [cont_ids[c] for c in cs]
        L = max(map(len, seqs))
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        x = torch.tensor([s + [pad] * (L - len(s)) for s in seqs], device='cuda')
        att = torch.cat(
            [
                torch.ones(n, len(p), device='cuda', dtype=torch.long),
                torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device='cuda'),
            ],
            1,
        )
        o2 = model(input_ids=x, attention_mask=att, past_key_values=pkv, use_cache=False)
        lp = torch.log_softmax(o2.logits[:, :-1].float(), -1)
        for j, (c, s) in enumerate(zip(cs, seqs)):
            v = float(last[s[0]])
            if len(s) > 1:
                v += float(lp[j, torch.arange(len(s) - 1, device='cuda'), torch.tensor(s[1:], device='cuda')].sum())
            rows_f.append(int(fid[f]))
            rows_c.append(int(c))
            rows_v.append(v)
        if f % 1000 == 0:
            print(f'[{time.time() - t0:.0f}s] {f}/{nfv}', flush=True)
pl.DataFrame({'feed_id': rows_f, 'cat': rows_c, 'logp': rows_v}).write_parquet(f'{OUT}/{split}_seq_{tag}.parquet')
print('SAVED', len(rows_v), f'{time.time() - t0:.0f}s', flush=True)
