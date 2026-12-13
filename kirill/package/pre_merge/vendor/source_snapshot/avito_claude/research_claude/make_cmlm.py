import os

os.chdir(os.path.expanduser("~/avito_claude"))
NET_OUT, TR_OUT = (
    "research_claude/cl_train_nn_v11m_cmlm.py",
    "research_claude/cl_overnight3p_cmlm.py",
)
for p in (NET_OUT, TR_OUT):
    assert not os.path.exists(p), p
net = open("cl_train_nn_v11m.py").read()


def rep(s, a, b, cnt=1):
    assert s.count(a) == cnt, (a[:60], s.count(a))
    return s.replace(a, b)


net = rep(
    net,
    '"""claude copy of fable_train_nn_v11.py:',
    '"""research_claude copy with set-MLM over candidates (cmlm: in SSL-only val/test batches 15% of candidate tokens are replaced by a learned mask, the net reconstructs their category and content embedding from history and the other candidates).\nclaude copy of fable_train_nn_v11.py:',
)
net = rep(
    net,
    "cut_set=False, nce_excl=0, nce_win=0):\n        super().__init__()",
    "cut_set=False, nce_excl=0, nce_win=0, cmlm=0.0):\n        super().__init__()\n        self.cmlm = cmlm\n        self.last_cmlm = None",
)
# new params created after all existing ones -> init RNG of existing params unchanged
net = rep(
    net,
    "            nn.init.normal_(l.ff.w3.weight, std=0.02 / math.sqrt(2 * layers))\n\n    def forward(self, bt):",
    "            nn.init.normal_(l.ff.w3.weight, std=0.02 / math.sqrt(2 * layers))\n        if cmlm > 0:\n            self.cmask = nn.Parameter(torch.zeros(d))\n            self.cmlm_cat = nn.Linear(d, 64)\n            self.cmlm_emb = nn.Linear(d, 128)\n\n    def forward(self, bt):",
)
net = rep(
    net,
    "             + self.typ.weight[2])\n        rec = torch.arange(H, device=dev).clamp(max=256)",
    "             + self.typ.weight[2])\n        self.last_cmlm = None\n        cpos = None\n        if self.training and self.cmlm > 0 and self.ssl_only:\n            cpos = (torch.rand(cm.shape, device=dev) < 0.15) & cm\n            c = torch.where(cpos[:, :, None], (self.cmask + self.typ.weight[2]).to(c.dtype).expand_as(c), c)\n        rec = torch.arange(H, device=dev).clamp(max=256)",
)
net = rep(
    net,
    "        hz = torch.cat([z, feats.to(z.dtype)], -1)\n        self.last_aux",
    '        if cpos is not None:\n            xc = z.float()\n            wc = cpos.float()\n            ce_c = F.cross_entropy(self.cmlm_cat(xc).flatten(0, 1), bt["c_cat"].clamp(0, 63).flatten(), reduction="none")\n            cos_c = (F.normalize(self.cmlm_emb(xc), dim=-1) * F.normalize(bt["c_emb"].float(), dim=-1)).sum(-1)\n            wce = wc * (~bt["c_miss"]).float()\n            self.last_cmlm = (ce_c.view_as(wc) * wc).sum() / wc.sum().clamp(min=1.0) + ((1 - cos_c) * wce).sum() / wce.sum().clamp(min=1.0)\n        hz = torch.cat([z, feats.to(z.dtype)], -1)\n        self.last_aux',
)
net = rep(
    net,
    'nce_excl=a.get("nce_excl", 0), nce_win=a.get("nce_win", 0))',
    'nce_excl=a.get("nce_excl", 0), nce_win=a.get("nce_win", 0), cmlm=a.get("cmlm", 0.0))',
)
tr = open("cl_overnight3p.py").read()
tr = rep(
    tr,
    '"""claude copy of fable_overnight3p.py',
    '"""research_claude copy of cl_overnight3p.py with --cmlm (set-MLM over candidates in SSL-only batches, net cl_train_nn_v11m_cmlm).\nclaude copy of fable_overnight3p.py',
)
tr = rep(
    tr,
    "import cl_train_nn_v11m as T",
    "import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\nimport cl_train_nn_v11m_cmlm as T",
)
tr = rep(
    tr,
    '    ap.add_argument("--heads", type=int, default=8)\n',
    '    ap.add_argument("--heads", type=int, default=8)\n    ap.add_argument("--cmlm", type=float, default=0.0, help="weight of set-MLM over candidates in SSL-only batches")\n',
)
tr = rep(
    tr,
    "nce_excl=args.nce_excl, nce_win=args.nce_win)\n",
    "nce_excl=args.nce_excl, nce_win=args.nce_win, cmlm=args.cmlm)\n",
)
tr = rep(
    tr,
    "        if mlm_w:\n            l = l + mlm_w * model.last_mlm\n        return l",
    "        if mlm_w:\n            l = l + mlm_w * model.last_mlm\n        if args.cmlm and model.last_cmlm is not None:\n            l = l + args.cmlm * model.last_cmlm\n            cm_acc[0] += float(model.last_cmlm.detach()); cm_acc[1] += 1\n        return l",
)
tr = rep(
    tr,
    "    xit = ssl_stream() if args.ssl_extra else None\n",
    "    cm_acc = [0.0, 0]\n    xit = ssl_stream() if args.ssl_extra else None\n",
)
tr = rep(
    tr,
    "                    nce_extra=round(float(run_x) * args.ssl_every / max(run_n, 1), 4), sec=round(time.time() - t0))\n                run_loss, run_n",
    "                    nce_extra=round(float(run_x) * args.ssl_every / max(run_n, 1), 4), cmlm=round(cm_acc[0] / max(cm_acc[1], 1), 4), sec=round(time.time() - t0))\n                cm_acc[0], cm_acc[1] = 0.0, 0\n                run_loss, run_n",
)
open(NET_OUT, "w").write(net)
open(TR_OUT, "w").write(tr)
print("ok")
