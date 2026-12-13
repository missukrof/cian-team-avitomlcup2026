"""09.11 claude: copies of cl_train_nn_v11m.py / cl_overnight3p.py with switches for the literature probes:
--posdrop p (drop the train position bias per candidate with prob p; >= 1 = no position bias), --lossv sm|negonly|rcr,
--nclust K --clust-path P (content cluster embedding added to candidate and history tokens), --gnorm (per-group RMSNorm gains:
user / history / candidates). All switches off = the cl_overnight3p.py recipe."""

import os

os.chdir(os.path.expanduser("~/avito_claude"))
NET_OUT, TR_OUT = (
    "research_claude/cl_train_nn_v11x.py",
    "research_claude/xp_overnight3p.py",
)
for p in (NET_OUT, TR_OUT):
    assert not os.path.exists(p), p


def rep(s, a, b, cnt=1):
    assert s.count(a) == cnt, (a[:70], s.count(a))
    return s.replace(a, b)


net = open("cl_train_nn_v11m.py").read()
net = rep(
    net,
    '"""claude copy of fable_train_nn_v11.py:',
    '"""research_claude/cl_train_nn_v11x.py: cl_train_nn_v11m.py + nclust (content cluster token embedding) and gnorm (per-group RMSNorm gains), see make_xp.py.\nclaude copy of fable_train_nn_v11.py:',
)
# ULayer: optional per-group gains on both norms
net = rep(
    net,
    "    def forward(self, x, mask):\n        B, L, D = x.shape\n        q, k, v = self.qkv(self.n1(x))",
    "    def forward(self, x, mask, g=None):\n        B, L, D = x.shape\n        a = self.n1(x) if g is None else self.n1(x) * self.gw1[g].to(x.dtype)\n        q, k, v = self.qkv(a)",
)
net = rep(
    net,
    "        return x + self.drop(self.ff(self.n2(x)))\n",
    "        return x + self.drop(self.ff(self.n2(x) if g is None else self.n2(x) * self.gw2[g].to(x.dtype)))\n",
)
net = rep(
    net,
    "cut_set=False, nce_excl=0, nce_win=0):\n        super().__init__()",
    'cut_set=False, nce_excl=0, nce_win=0, nclust=0, clust_path="", gnorm=False):\n        super().__init__()',
)
net = rep(
    net,
    "            nn.init.normal_(l.ff.w3.weight, std=0.02 / math.sqrt(2 * layers))\n\n    def forward(self, bt):",
    "            nn.init.normal_(l.ff.w3.weight, std=0.02 / math.sqrt(2 * layers))\n"
    "        self.nclust, self.gnorm = int(nclust), bool(gnorm)\n"
    "        if self.nclust > 0:\n"
    "            cent = torch.from_numpy(np.load(clust_path)).float()\n"
    "            assert cent.shape[0] == self.nclust, cent.shape\n"
    '            self.register_buffer("cent", F.normalize(cent, dim=-1), persistent=False)\n'
    "            self.clu = nn.Embedding(self.nclust + 1, d)\n"
    "        if self.gnorm:\n"
    "            for l in self.layers:\n"
    "                l.gw1 = nn.Parameter(torch.ones(3, d))\n"
    "                l.gw2 = nn.Parameter(torch.ones(3, d))\n\n"
    "    def _clu(self, e):\n"
    "        idx = (F.normalize(e.float(), dim=-1) @ self.cent.T).argmax(-1)\n"
    "        return torch.where(e.abs().sum(-1) == 0, torch.full_like(idx, self.nclust), idx)\n\n"
    "    def forward(self, bt):",
)
net = rep(
    net,
    "             + self.typ.weight[2])\n        rec = torch.arange(H, device=dev).clamp(max=256)",
    '             + self.typ.weight[2])\n        if self.nclust > 0:\n            c = c + self.clu(self._clu(bt["c_emb"])).to(c.dtype)\n        rec = torch.arange(H, device=dev).clamp(max=256)',
)
net = rep(
    net,
    '                     + self.src(bt["h_src"].clamp(0, 31)))\n        mpos = None',
    '                     + self.src(bt["h_src"].clamp(0, 31)))\n        if self.nclust > 0:\n            h_content = h_content + self.clu(self._clu(bt["h_emb"])).to(h_content.dtype)\n        mpos = None',
)
net = rep(
    net,
    "        for layer in self.layers:\n            x = layer(x, mask)\n",
    "        gsel = None\n        if self.gnorm:\n            gsel = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), torch.ones(H, dtype=torch.long, device=dev),\n                              torch.full((N,), 2, dtype=torch.long, device=dev)])\n"
    "        for layer in self.layers:\n            x = layer(x, mask) if gsel is None else layer(x, mask, gsel)\n",
)
net = rep(
    net,
    'nce_excl=a.get("nce_excl", 0), nce_win=a.get("nce_win", 0))',
    'nce_excl=a.get("nce_excl", 0), nce_win=a.get("nce_win", 0), nclust=a.get("nclust", 0), clust_path=a.get("clust_path", ""),\n                    gnorm=a.get("gnorm", False))',
)
net = rep(
    net,
    "def masked_bce(logits, y, mask):",
    "def negonly_loss(logits, y, mask):\n"
    '    """Each positive against the negatives of its feed only (other positives out of the denominator)."""\n'
    "    lg = logits.float().masked_fill(~mask, -1e4)\n"
    "    neg = mask & (y < 0.5)\n"
    "    lse = torch.logsumexp(lg.masked_fill(~neg, -1e4), 1, keepdim=True)\n"
    "    lp = lg - torch.logaddexp(lg, lse)\n"
    "    npos = y.sum(1)\n"
    "    w = (npos > 0).float()\n"
    "    l = -(y * lp).sum(1) / npos.clamp(min=1.0)\n"
    "    return (l * w).sum() / w.sum().clamp(min=1.0)\n\n\n"
    "def rcr_loss(logits, y, mask):\n"
    '    """ListCE over sigmoid scores (RCR, arXiv 2211.01494): p_i = sigmoid(s_i) / sum_j sigmoid(s_j)."""\n'
    "    sg = torch.sigmoid(logits.float()) * mask.float()\n"
    "    lp = torch.log(sg.clamp(min=1e-12)) - torch.log(sg.sum(1, keepdim=True).clamp(min=1e-12))\n"
    "    npos = y.sum(1)\n"
    "    w = (npos > 0).float()\n"
    "    l = -(y * lp).sum(1) / npos.clamp(min=1.0)\n"
    "    return (l * w).sum() / w.sum().clamp(min=1.0)\n\n\n"
    "def masked_bce(logits, y, mask):",
)

tr = open("cl_overnight3p.py").read()
tr = rep(
    tr,
    '"""claude copy of fable_overnight3p.py',
    '"""research_claude/xp_overnight3p.py: cl_overnight3p.py with --posdrop, --lossv, --nclust/--clust-path, --gnorm (net cl_train_nn_v11x), see make_xp.py.\nclaude copy of fable_overnight3p.py',
)
tr = rep(
    tr,
    "import cl_train_nn_v11m as T",
    "import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\nimport cl_train_nn_v11x as T",
)
tr = rep(
    tr,
    '    ap.add_argument("--heads", type=int, default=8)\n',
    '    ap.add_argument("--heads", type=int, default=8)\n'
    '    ap.add_argument("--posdrop", type=float, default=0.0, help="drop the train position bias per candidate with this prob (>= 1: no bias)")\n'
    '    ap.add_argument("--lossv", default="sm", choices=["sm", "negonly", "rcr"])\n'
    '    ap.add_argument("--nclust", type=int, default=0)\n'
    '    ap.add_argument("--clust-path", default="")\n'
    '    ap.add_argument("--gnorm", action="store_true")\n',
)
tr = rep(
    tr,
    "nce_excl=args.nce_excl, nce_win=args.nce_win)\n",
    "nce_excl=args.nce_excl, nce_win=args.nce_win, nclust=args.nclust, clust_path=args.clust_path, gnorm=args.gnorm)\n",
)
tr = rep(
    tr,
    '            logits = s + model.bias(bt["c_pos"])\n            loss = T.listwise_loss(logits, bt["c_y"], bt["c_mask"])\n',
    '            pb = model.bias(bt["c_pos"])\n'
    "            if args.posdrop >= 1:\n                pb = torch.zeros_like(pb)\n"
    "            elif args.posdrop > 0:\n                pb = pb * (torch.rand_like(pb) >= args.posdrop).to(pb.dtype)\n"
    "            logits = s + pb\n"
    '            loss = {"sm": T.listwise_loss, "negonly": T.negonly_loss, "rcr": T.rcr_loss}[args.lossv](logits, bt["c_y"], bt["c_mask"])\n',
)
open(NET_OUT, "w").write(net)
open(TR_OUT, "w").write(tr)
print("ok")
