"""09.11 claude: research_claude/xp2_overnight3p.py = xp_overnight3p.py + a second forward pass on a corrupted copy of the batch (same weights):
--aldi w: listwise KL(teacher || student), teacher = scores of the clean pass (detached), student = scores with item stats (c_st) zeroed for
a random --aldi-p share of candidates (ALDI-style self-distillation "full features -> cold").
--ccl w: InfoNCE between candidate representations z of the clean and the corrupted pass (stats dropped as above, content embedding masked
for 15% of candidates, 15% of f1-f5 values replaced by another candidate's of the same feed), up to 4096 candidates per batch, tau --ccl-tau."""

import os

os.chdir(os.path.expanduser("~/avito_claude"))
SRC, OUT = "research_claude/xp_overnight3p.py", "research_claude/xp2_overnight3p.py"
assert not os.path.exists(OUT), OUT


def rep(s, a, b, cnt=1):
    assert s.count(a) == cnt, (a[:70], s.count(a))
    return s.replace(a, b)


tr = open(SRC).read()
tr = rep(
    tr,
    '"""research_claude/xp_overnight3p.py:',
    '"""research_claude/xp2_overnight3p.py: xp_overnight3p.py + --aldi / --ccl (second pass on a corrupted batch), see make_xp2.py.\nresearch_claude/xp_overnight3p.py:',
)
tr = rep(
    tr,
    '    ap.add_argument("--gnorm", action="store_true")\n',
    '    ap.add_argument("--gnorm", action="store_true")\n'
    '    ap.add_argument("--aldi", type=float, default=0.0)\n'
    '    ap.add_argument("--aldi-p", type=float, default=0.5)\n'
    '    ap.add_argument("--ccl", type=float, default=0.0)\n'
    '    ap.add_argument("--ccl-tau", type=float, default=0.1)\n',
)
tr = rep(
    tr,
    '            with autocast():\n                s = model(bt)\n            pb = model.bias(bt["c_pos"])\n',
    '            if args.ccl and "hook" not in CAP:\n'
    '                CAP["hook"] = model.head.register_forward_pre_hook(lambda m, a: CAP.__setitem__("z", a[0]))\n'
    '            with autocast():\n                s = model(bt)\n            z1 = CAP.get("z")\n            pb = model.bias(bt["c_pos"])\n',
)
tr = rep(
    tr,
    "                run_nce += model.last_nce.detach()\n            if not torch.isfinite(loss):\n",
    "                run_nce += model.last_nce.detach()\n"
    "            if args.aldi or args.ccl:\n"
    '                cm = bt["c_mask"]; bt2 = dict(bt)\n'
    "                drop = (torch.rand(cm.shape, device=cm.device) < args.aldi_p) & cm\n"
    '                bt2["c_st"] = bt["c_st"].masked_fill(drop[:, :, None], 0.0)\n'
    "                if args.ccl:\n"
    "                    em = (torch.rand(cm.shape, device=cm.device) < 0.15) & cm\n"
    '                    bt2["c_emb"] = bt["c_emb"].masked_fill(em[:, :, None], 0); bt2["c_miss"] = bt["c_miss"] | em\n'
    "                    nc = cm.sum(1, keepdim=True).clamp(min=1)\n"
    "                    j = (torch.rand(cm.shape, device=cm.device) * nc).long().clamp(max=cm.shape[1] - 1)\n"
    '                    other = torch.gather(bt["c_f"], 1, j[:, :, None].expand_as(bt["c_f"]))\n'
    '                    fm = (torch.rand(bt["c_f"].shape, device=cm.device) < 0.15) & cm[:, :, None]\n'
    '                    bt2["c_f"] = torch.where(fm, other, bt["c_f"])\n'
    "                with autocast():\n                    s2 = model(bt2)\n"
    "                if args.aldi:\n"
    "                    lt = torch.log_softmax(s.detach().float().masked_fill(~cm, -1e4), 1)\n"
    "                    ls = torch.log_softmax(s2.float().masked_fill(~cm, -1e4), 1)\n"
    "                    xl = ((lt.exp() * (lt - ls)) * cm.float()).sum(1).mean()\n"
    '                    loss = loss + args.aldi * xl; CAP["xs"] = CAP.get("xs", 0) + xl.detach(); CAP["xn"] = CAP.get("xn", 0) + 1\n'
    "                if args.ccl:\n"
    "                    d = args.d\n"
    '                    a1 = F.normalize(z1[..., :d][cm].float(), dim=-1); a2 = F.normalize(CAP["z"][..., :d][cm].float(), dim=-1)\n'
    "                    if len(a1) > 4096:\n"
    "                        ii = torch.randperm(len(a1), device=a1.device)[:4096]; a1, a2 = a1[ii], a2[ii]\n"
    "                    lg = a1 @ a2.T / args.ccl_tau; lab = torch.arange(len(a1), device=a1.device)\n"
    "                    xc = (F.cross_entropy(lg, lab) + F.cross_entropy(lg.T, lab)) / 2\n"
    '                    loss = loss + args.ccl * xc; CAP["xs"] = CAP.get("xs", 0) + xc.detach(); CAP["xn"] = CAP.get("xn", 0) + 1\n'
    "            if not torch.isfinite(loss):\n",
)
tr = rep(
    tr, "import cl_train_nn_v11x as T\n", "import cl_train_nn_v11x as T\nCAP = {}\n"
)
tr = rep(
    tr,
    "nce_extra=round(float(run_x) * args.ssl_every / max(run_n, 1), 4), sec=",
    'nce_extra=round(float(run_x) * args.ssl_every / max(run_n, 1), 4), xaux=round(float(CAP.get("xs", 0)) / max(CAP.get("xn", 1), 1), 4), sec=',
)
tr = rep(
    tr,
    "                run_nce, run_x = torch.zeros((), device=dev), torch.zeros((), device=dev)\n",
    '                run_nce, run_x = torch.zeros((), device=dev), torch.zeros((), device=dev); CAP["xs"] = 0; CAP["xn"] = 0\n',
)
open(OUT, "w").write(tr)
print("ok")
