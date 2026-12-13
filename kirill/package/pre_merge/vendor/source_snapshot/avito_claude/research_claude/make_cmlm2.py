import os

os.chdir(os.path.expanduser("~/avito_claude"))
NET_OUT, TR_OUT = (
    "research_claude/cl_train_nn_v11m_cmlm2.py",
    "research_claude/cmlm2_overnight3p.py",
)
for p in (NET_OUT, TR_OUT):
    assert not os.path.exists(p), p
net = open("research_claude/cl_train_nn_v11m_cmlm.py").read()


def rep(s, a, b, cnt=1):
    assert s.count(a) == cnt, (a[:60], s.count(a))
    return s.replace(a, b)


net = rep(
    net,
    '"""research_claude copy with set-MLM over candidates (cmlm:',
    '"""research_claude/cl_train_nn_v11m_cmlm2.py: content-only candidate mask. In SSL-only batches 15% of candidates that have an embedding get c_emb = 0, c_miss = 1 before numeric_features (derived features are recomputed as for a candidate without embedding; category, f1-f5 and stats stay visible, so masked candidates stay distinct); the net reconstructs the original c_emb (cosine). Based on cl_train_nn_v11m_cmlm.py.\nresearch_claude copy with set-MLM over candidates (cmlm:',
)
net = rep(
    net,
    '        if cmlm > 0:\n            self.cmask = nn.Parameter(torch.zeros(d))\n            self.cmlm_cat = nn.Linear(d, 64)\n            self.cmlm_emb = nn.Linear(d, 128)\n\n    def forward(self, bt):\n        with torch.autocast("cuda", enabled=False):\n            feats = numeric_features(bt)',
    '        if cmlm > 0:\n            self.cmlm_emb = nn.Linear(d, 128)\n\n    def forward(self, bt):\n        self.last_cmlm = None\n        cpos = None\n        if self.training and self.cmlm > 0 and self.ssl_only:\n            cpos = (torch.rand(bt["c_mask"].shape, device=bt["c_mask"].device) < 0.15) & bt["c_mask"] & ~bt["c_miss"]\n            c_tgt = bt["c_emb"]\n            bt = dict(bt)\n            bt["c_emb"] = c_tgt.masked_fill(cpos[:, :, None], 0)\n            bt["c_miss"] = bt["c_miss"] | cpos\n        with torch.autocast("cuda", enabled=False):\n            feats = numeric_features(bt)',
)
net = rep(
    net,
    "        self.last_cmlm = None\n        cpos = None\n        if self.training and self.cmlm > 0 and self.ssl_only:\n            cpos = (torch.rand(cm.shape, device=dev) < 0.15) & cm\n            c = torch.where(cpos[:, :, None], (self.cmask + self.typ.weight[2]).to(c.dtype).expand_as(c), c)\n",
    "",
)
net = rep(
    net,
    '            ce_c = F.cross_entropy(self.cmlm_cat(xc).flatten(0, 1), bt["c_cat"].clamp(0, 63).flatten(), reduction="none")\n            cos_c = (F.normalize(self.cmlm_emb(xc), dim=-1) * F.normalize(bt["c_emb"].float(), dim=-1)).sum(-1)\n            wce = wc * (~bt["c_miss"]).float()\n            self.last_cmlm = (ce_c.view_as(wc) * wc).sum() / wc.sum().clamp(min=1.0) + ((1 - cos_c) * wce).sum() / wce.sum().clamp(min=1.0)\n',
    "            cos_c = (F.normalize(self.cmlm_emb(xc), dim=-1) * F.normalize(c_tgt.float(), dim=-1)).sum(-1)\n            self.last_cmlm = ((1 - cos_c) * wc).sum() / wc.sum().clamp(min=1.0)\n",
)
assert "cmask" not in net and "cmlm_cat" not in net
tr = open("research_claude/cmlm_overnight3p.py").read()
tr = rep(
    tr,
    '"""research_claude/cmlm_overnight3p.py:',
    '"""research_claude/cmlm2_overnight3p.py: cmlm_overnight3p.py with the content-only candidate mask net cl_train_nn_v11m_cmlm2.\nresearch_claude/cmlm_overnight3p.py:',
)
tr = rep(tr, "import cl_train_nn_v11m_cmlm as T", "import cl_train_nn_v11m_cmlm2 as T")
open(NET_OUT, "w").write(net)
open(TR_OUT, "w").write(tr)
print("ok")
