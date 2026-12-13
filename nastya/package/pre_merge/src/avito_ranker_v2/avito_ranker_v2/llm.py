from __future__ import annotations

import math
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import N_SIM, sim_features, unit

AVIBE = os.environ.get('AVIBE_MODEL_ID', '')
AVIBE_REV = '101f2ec423f0ae0ad069437b40407df1896f7cfd'
TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
PROMPTS = {
    'ru': (
        '<|im_start|>user\nПрофиль пользователя Авито:',
        '\nОбъявления, которые он смотрел, от старых к новым:',
        '\nЛента объявлений. Какие из них он откроет?<|im_end|>\n<|im_start|>assistant\n',
    ),
    'none': ('', '', ''),
}
N_H_IN = 128 + 1 + 16 + 8 + 8 + 8
N_U_IN = 128


def n_c_in(n_x: int) -> int:
    return 128 + 1 + 16 + n_x + N_SIM + 1


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        dev = base.weight.device
        self.r, self.rank, self.scale = r, r, alpha / max(r, 1)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    @classmethod
    def from_factors(cls, base: nn.Linear, B: torch.Tensor, A: torch.Tensor) -> 'LoRALinear':
        """delta = B @ A exactly (scale 1)"""
        m = cls(base, A.shape[0], float(A.shape[0]))
        with torch.no_grad():
            m.lora_A.copy_(A)
            m.lora_B.copy_(B)
        m.scale = 1.0
        return m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        k = self.rank
        if k <= 0:
            return y
        h = F.linear(self.drop(x), self.lora_A[:k].to(x.dtype))
        return y + F.linear(h, self.lora_B[:, :k].to(h.dtype)) * self.scale

    def delta(self) -> torch.Tensor:
        """the active weight delta (out x in, float32)"""
        k = self.rank
        return (self.lora_B[:, :k].float() @ self.lora_A[:k].float()) * self.scale


def adapt(backbone: nn.Module, r: int, alpha: float, dropout: float, full_top: int) -> dict:
    for p in backbone.parameters():
        p.requires_grad_(False)
    n = len(backbone.layers)
    full_base = {}
    for i, layer in enumerate(backbone.layers):
        if i >= n - full_top:
            for name, p in layer.named_parameters():
                full_base[f'layers.{i}.{name}'] = p.detach().to('cpu', copy=True)
            layer.float()
            for p in layer.parameters():
                p.requires_grad_(True)
            continue
        if r > 0:
            for parent in (layer.self_attn, layer.mlp):
                for name in TARGETS:
                    if hasattr(parent, name):
                        setattr(parent, name, LoRALinear(getattr(parent, name), r, alpha, dropout))
    return full_base


def lora_modules(model: nn.Module) -> dict:
    return {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}


def fetch(src: str = AVIBE, revision: str = AVIBE_REV, log=print) -> str:
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        src, revision=revision, allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', '*.jinja']
    )
    size = sum(f.stat().st_size for f in Path(path).iterdir() if f.is_file())
    log(f'{src}@{revision[:10]}: {path} ({size / 1e9:.1f} GB)')
    return path


def local_path(src: str, revision: str | None) -> str:
    if Path(src).is_dir():
        return src
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(src, revision=revision, local_files_only=True)
    except Exception as e:
        raise FileNotFoundError(
            f'{src}@{revision}: not in the Hugging Face cache — run `avito-ranker-v2 llm-fetch` first ({e})'
        )


def load_backbone(src: str = AVIBE, revision: str | None = AVIBE_REV, dtype=torch.bfloat16) -> nn.Module:
    """Qwen3Model (no LM head) in bf16 with SDPA attention; on CPU first, the caller moves it"""
    from transformers import AutoModel

    m = AutoModel.from_pretrained(local_path(src, revision), dtype=dtype, attn_implementation='sdpa')
    m.config.use_cache = False
    return m


def tiny_backbone(seed: int = 0) -> nn.Module:
    """a random two-layer Qwen3 (tests and dry runs without the 16 GB download)"""
    from transformers import Qwen3Config, Qwen3Model

    cfg = Qwen3Config(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=2048,
        use_cache=False,
    )
    cfg._attn_implementation = 'sdpa'
    g = torch.random.get_rng_state()
    torch.manual_seed(seed)
    m = Qwen3Model(cfg)
    torch.random.set_rng_state(g)
    return m.float()


def prompt_ids(kind: str, src: str = AVIBE, revision: str = AVIBE_REV, tiny: bool = False) -> list[list[int]]:
    """token ids of the three text pieces of PROMPTS[kind] (tiny: fixed small ids, no tokenizer)"""
    if kind == 'none':
        return [[], [], []]
    if tiny:
        return [[1, 2, 3], [4, 5], [6, 7, 8, 9]]
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(local_path(src, revision))
    ids = [tok(t, add_special_tokens=False)['input_ids'] for t in PROMPTS[kind]]
    im = tok.convert_tokens_to_ids('<|im_start|>')
    assert im is not None and ids[0][0] == im, f'<|im_start|> is not one special token of this tokenizer: {ids[0][:5]}'
    return ids


def embedding_rms(backbone: nn.Module) -> float:
    w = backbone.embed_tokens.weight.detach()
    acc = 0.0
    for k in range(0, w.shape[0], 8192):
        acc += float(w[k : k + 8192].float().pow(2).sum())
    return math.sqrt(acc / w.numel())


class Projector(nn.Module):
    def __init__(self, n_in: int, D: int, rms: float, hidden: int = 1024):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Linear(hidden, D))
        self.register_buffer('rms', torch.tensor(float(rms)))
        self.gain = nn.Parameter(torch.ones(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x).float()
        return z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + 1e-6) * (self.rms * self.gain)


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


class LLMRanker(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        prompt: list[list[int]],
        n_x: int,
        cand_attn: str = 'all',
        token_budget: int = 16384,
        emb_rms: float | None = None,
        proj_hidden: int = 1024,
    ):
        super().__init__()
        assert backbone.config._attn_implementation == 'sdpa', 'the custom 4D boolean mask needs SDPA attention'
        assert cand_attn in ('all', 'self')
        self.backbone = backbone
        self.D = backbone.config.hidden_size
        self.cand_attn, self.token_budget = cand_attn, token_budget
        emb = backbone.embed_tokens
        for i, ids in enumerate(prompt):
            p = torch.tensor(ids, dtype=torch.long)
            self.register_buffer(f'p{i}', p, persistent=False)
            with torch.no_grad():
                t = emb(p.to(emb.weight.device)).detach()
            self.register_buffer(f't{i}', t, persistent=False)
        self.upcast = False
        self._fp32_hooks, self._fp32_params = [], []
        self.n_p = [len(x) for x in prompt]
        self.n_text = sum(self.n_p)
        rms = embedding_rms(backbone) if emb_rms is None else emb_rms
        self.cat = nn.Embedding(64, 16)
        self.typ = nn.Embedding(16, 8)
        self.src = nn.Embedding(32, 8)
        self.rec = nn.Embedding(9, 8)
        self.h_proj = Projector(N_H_IN, self.D, rms, proj_hidden)
        self.u_proj = Projector(N_U_IN, self.D, rms, proj_hidden)
        self.c_proj = Projector(n_c_in(n_x), self.D, rms, proj_hidden)
        self.head = nn.Linear(self.D, 1)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.zeros_(self.head.bias)
        self.pos = nn.Embedding(300, 1)
        nn.init.zeros_(self.pos.weight)
        self.full_base: dict = {}

    @property
    def bb_dtype(self) -> torch.dtype:
        return self.backbone.embed_tokens.weight.dtype

    def offload_embeddings(self) -> None:
        self.backbone.embed_tokens.to('cpu')

    def set_fp32(self, on: bool = True) -> None:
        for h in self._fp32_hooks:
            h.remove()
        for ps in self._fp32_params:
            for p in ps:
                p.data = p.data.to(torch.bfloat16)
        self._fp32_hooks, self._fp32_params, self.upcast = [], [], False
        if not on or self.bb_dtype != torch.bfloat16:
            return
        for layer in self.backbone.layers:
            ps = [p for p in layer.parameters() if p.dtype == torch.bfloat16]

            def pre(mod, args, ps=ps):
                assert not torch.is_grad_enabled(), 'float32 upcast is for inference only'
                for p in ps:
                    p.data = p.data.float()

            def post(mod, args, out, ps=ps):
                for p in ps:
                    p.data = p.data.to(torch.bfloat16)

            self._fp32_hooks += [layer.register_forward_pre_hook(pre), layer.register_forward_hook(post)]
            self._fp32_params.append(ps)
        self.upcast = True

    @property
    def act_dtype(self) -> torch.dtype:
        """dtype of the input sequence"""
        return torch.float32 if self.upcast else self.bb_dtype

    def n_tokens(self, M, L):
        """sequence length of a feed with M candidates and L (<= lmax) history events"""
        return self.n_text + 1 + L + M

    def assemble(self, b: dict):
        cv, hany, hv = b['c_valid'], b['h_any'], b['h_valid']
        dev = cv.device
        Bn, Lm = cv.shape[0], hany.shape[1]
        he = unit(b['h_emb']) * hv.unsqueeze(-1)
        ce = unit(b['c_emb']) * b['c_has'].unsqueeze(-1)
        u = unit(b['u'])
        rec = torch.clamp(torch.log2(torch.arange(Lm, device=dev).float() + 1).long(), max=8)
        hx = torch.cat(
            [
                he,
                hv.unsqueeze(-1).float(),
                self.cat(b['h_cat']),
                self.typ(b['h_typ']),
                self.src(b['h_src']),
                self.rec(rec).expand(Bn, Lm, -1),
            ],
            -1,
        )
        S = torch.einsum('bmd,bld->bml', ce, he)
        same_cat = b['c_cat'].unsqueeze(-1) == b['h_cat'].unsqueeze(1)
        sf = sim_features(S, hv.unsqueeze(1), same_cat, (b['h_typ'] == 1).unsqueeze(1))
        cos_u = (ce * u.unsqueeze(1)).sum(-1, keepdim=True)
        cx = torch.cat([ce, b['c_has'].unsqueeze(-1).float(), self.cat(b['c_cat']), symlog(b['xc']), sf, cos_u], -1)
        dt = self.act_dtype
        H, U, Cc = self.h_proj(hx).to(dt), self.u_proj(u).to(dt), self.c_proj(cx).to(dt)

        n0, n1, n2 = self.n_p
        Lh, M = hany.sum(1), cv.sum(1)
        pre = n0 + 1 + n1 + Lh + n2
        tot = pre + M
        T = int(tot.max())
        E = torch.zeros(Bn, T, self.D, device=dev, dtype=dt)
        if n0:
            E[:, :n0] = self.t0.to(dt)
        E[:, n0] = U
        if n1:
            E[:, n0 + 1 : n0 + 1 + n1] = self.t1.to(dt)
        bh, kh = hany.nonzero(as_tuple=True)
        E[bh, n0 + 1 + n1 + Lh[bh] - 1 - kh] = H[bh, kh]
        if n2:
            idx = (n0 + 1 + n1 + Lh).unsqueeze(1) + torch.arange(n2, device=dev).unsqueeze(0)
            E[torch.arange(Bn, device=dev).unsqueeze(1), idx] = self.t2.to(dt).unsqueeze(0).expand(Bn, -1, -1)
        bc, jc = cv.nonzero(as_tuple=True)
        cpos = pre[bc] + jc
        E[bc, cpos] = Cc[bc, jc]

        q = torch.arange(T, device=dev)
        qq, kk = q.view(1, T, 1), q.view(1, 1, T)
        P, TT = pre.view(-1, 1, 1), tot.view(-1, 1, 1)
        q_pre, k_pre = qq < P, kk < P
        q_c, k_c = (qq >= P) & (qq < TT), (kk >= P) & (kk < TT)
        allow = (q_pre & k_pre & (kk <= qq)) | (q_c & k_pre)
        allow = allow | (q_c & k_c) if self.cand_attn == 'all' else allow | (q_c & (kk == qq))
        allow = allow | ((qq >= TT) & (kk == qq))
        pos_ids = torch.minimum(q.view(1, T), pre.view(-1, 1))
        return E, allow, pos_ids, bc, jc, cpos, pre

    def hidden(self, E, allow, pos_ids) -> torch.Tensor:
        on = E.device.type == 'cuda' and self.bb_dtype == torch.bfloat16 and not self.upcast
        with torch.autocast(E.device.type, dtype=torch.bfloat16, enabled=on):
            return self.backbone(
                inputs_embeds=E, attention_mask=allow.unsqueeze(1), position_ids=pos_ids, use_cache=False
            ).last_hidden_state

    @torch.no_grad()
    def item_states(
        self, emb, has, cat, typ: int, src: int, chunk: int = 2048, proj_only: bool = False
    ) -> torch.Tensor:
        dev = self.head.weight.device
        dt = self.act_dtype
        n0, n1, _ = self.n_p
        U = self.u_proj(torch.zeros(1, N_U_IN, device=dev)).to(dt)
        prefix = torch.cat([self.t0.to(dt), U, self.t1.to(dt)], 0)
        P = prefix.shape[0]
        out = []
        for k in range(0, len(emb), chunk):
            e = torch.as_tensor(emb[k : k + chunk], device=dev).float()
            h = torch.as_tensor(has[k : k + chunk], device=dev).bool()
            c = torch.as_tensor(cat[k : k + chunk], device=dev).long()
            K = len(e)
            full = lambda v: torch.full((K,), v, dtype=torch.long, device=dev)
            hx = torch.cat(
                [
                    unit(e) * h.unsqueeze(-1),
                    h.unsqueeze(-1).float(),
                    self.cat(c),
                    self.typ(full(typ)),
                    self.src(full(src)),
                    self.rec(full(0)),
                ],
                -1,
            )
            H = self.h_proj(hx).to(dt)
            if proj_only:
                out.append(H.float())
                continue
            q = torch.arange(P + K, device=dev)
            qq, kk = q.view(-1, 1), q.view(1, -1)
            allow = ((qq < P) & (kk <= qq)) | ((qq >= P) & ((kk < P) | (kk == qq)))
            hs = self.hidden(
                torch.cat([prefix, H], 0).unsqueeze(0), allow.unsqueeze(0), torch.clamp(q, max=P).unsqueeze(0)
            )
            out.append(hs[0, P:].float())
        return torch.cat(out) if out else torch.zeros(0, self.D)

    def _score(self, b: dict) -> torch.Tensor:
        cv = b['c_valid']
        E, allow, pos_ids, bc, jc, cpos, _ = self.assemble(b)
        hs = self.hidden(E, allow, pos_ids)
        with torch.autocast(E.device.type, enabled=False):
            sc = self.head(hs[bc, cpos].float()).squeeze(-1)
        s = torch.full(cv.shape, -1e4, device=cv.device, dtype=torch.float32)
        s = s.index_put((bc, jc), sc)
        return s

    def forward(self, b: dict, use_pos: bool = False) -> torch.Tensor:
        cv = b['c_valid']
        Bn = cv.shape[0]
        if torch.is_grad_enabled() or Bn == 1:
            s = self._score(b)
        else:
            T = self.n_tokens(cv.sum(1), b['h_any'].sum(1)).tolist()
            parts, i = [], 0
            while i < Bn:
                j, mx = i, 0
                while j < Bn and (j - i + 1) * max(mx, T[j]) <= self.token_budget:
                    mx = max(mx, T[j])
                    j += 1
                j = max(j, i + 1)
                parts.append(self._score({k: v[i:j] for k, v in b.items()}))
                i = j
            s = torch.cat(parts, 0)
        if use_pos:
            s = s + self.pos(b['pos']).squeeze(-1)
        return s.masked_fill(~cv, -1e4)


def default_cfg(n_x: int, **kw) -> dict:
    cfg = dict(
        base=AVIBE,
        revision=AVIBE_REV,
        tiny=False,
        r=16,
        alpha=32.0,
        dropout=0.05,
        full_top=0,
        n_x=n_x,
        n_sim=N_SIM,
        lmax=64,
        stats=False,
        cand_attn='all',
        token_budget=16384,
        prompt='ru',
        prompt_ids=None,
        emb_rms=None,
        proj_hidden=1024,
        phlora=None,
    )
    cfg.update(kw)
    return cfg


def build_ranker(cfg: dict, device, backbone: nn.Module | None = None, dtype=torch.bfloat16) -> LLMRanker:
    assert cfg.get('n_sim', N_SIM) == N_SIM, (
        f'model built with {cfg["n_sim"]} similarity features, this code computes {N_SIM}'
    )
    if backbone is None:
        backbone = tiny_backbone() if cfg['tiny'] else load_backbone(cfg['base'], cfg['revision'], dtype)
    if cfg.get('prompt_ids') is None:
        cfg['prompt_ids'] = prompt_ids(cfg['prompt'], cfg['base'], cfg['revision'], tiny=cfg['tiny'])
    if cfg.get('emb_rms') is None:
        cfg['emb_rms'] = embedding_rms(backbone)
    if cfg.get('phlora'):
        k = int(cfg['phlora'])
        full_base = adapt(backbone, k, float(k), 0.0, 0)
    else:
        full_base = adapt(backbone, cfg['r'], cfg['alpha'], cfg['dropout'], cfg['full_top'])
    model = LLMRanker(
        backbone,
        cfg['prompt_ids'],
        cfg['n_x'],
        cfg['cand_attn'],
        cfg['token_budget'],
        cfg['emb_rms'],
        cfg['proj_hidden'],
    )
    model.full_base = {f'backbone.{k}': v for k, v in full_base.items()}
    model = model.to(device)
    if torch.device(device).type == 'cuda':
        model.offload_embeddings()
    return model


def ranker_state(model: LLMRanker) -> dict:
    sd = {}
    for k, v in model.state_dict().items():
        if not k.startswith('backbone.') or '.lora_' in k:
            sd[k] = v.detach().cpu().clone()
    for k, base in model.full_base.items():
        sd['delta::' + k] = (model.get_parameter(k).detach().float().cpu() - base.float()).to(torch.bfloat16)
    return sd


def apply_state(model: LLMRanker, sd: dict) -> None:
    deltas = {k[len('delta::') :]: v for k, v in sd.items() if k.startswith('delta::')}
    rest = {k: v for k, v in sd.items() if not k.startswith('delta::')}
    missing, unexpected = model.load_state_dict(rest, strict=False)
    assert not unexpected, f'unexpected keys: {unexpected[:5]}'
    full = set(model.full_base)
    bad = [k for k in missing if (not k.startswith('backbone.') or '.lora_' in k) and k not in full]
    assert not bad, f'missing keys: {bad[:5]}'
    assert set(deltas) == full, 'fully trained layers of the file and of the configuration differ'
    with torch.no_grad():
        for k, d in deltas.items():
            p = model.get_parameter(k)
            p.copy_(model.full_base[k].to(p.device, torch.float32) + d.to(p.device, torch.float32))


def save_ranker(model: LLMRanker, cfg: dict, path) -> None:
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    torch.save({'state': ranker_state(model), 'cfg': cfg}, tmp)
    os.replace(tmp, path)


def load_ranker(path, device, backbone: nn.Module | None = None, dtype=torch.bfloat16) -> tuple[LLMRanker, dict]:
    obj = torch.load(path, map_location='cpu', weights_only=False)
    cfg = obj['cfg']
    model = build_ranker(cfg, device, backbone, dtype)
    apply_state(model, obj['state'])
    return model, cfg
