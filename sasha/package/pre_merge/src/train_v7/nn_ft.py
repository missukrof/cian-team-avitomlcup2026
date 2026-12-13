# Fine-tune a train-pretrained v7 NN on VAL by folds (GroupKFold by user, same folds as GBDT) -> OOF val + test (mean over folds).
# Usage: python nn_ft.py --src <pretrain dir with model.pt> --tag f1 [--epochs 8 --lr 2e-4]
import os, sys, time, json, argparse
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nnlib
from nnlib import load_part, make_batches, gather, Net, ndcg_feeds, load, dev

ap = argparse.ArgumentParser()
ap.add_argument('--src', required=True)
ap.add_argument('--tag', required=True)
ap.add_argument('--epochs', type=int, default=8)
ap.add_argument('--lr', type=float, default=2e-4)
ap.add_argument('--wd', type=float, default=0.01)
ap.add_argument('--d', type=int, default=128)
ap.add_argument('--heads', type=int, default=4)
ap.add_argument('--tok', type=int, default=24576)
ap.add_argument('--maxb', type=int, default=256)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--scratch', type=int, default=0)
ap.add_argument('--out', default=os.environ.get('CUP7_OUT', './runs_pre_merge/v7n3'))
ap.add_argument('--iid', type=int, default=0)
ap.add_argument('--cset', type=int, default=0)
ap.add_argument('--xf', type=int, default=0)
ap.add_argument('--istat', type=int, default=0)
ap.add_argument('--fxn', type=int, default=0)
ap.add_argument('--sims2', type=int, default=0)
ap.add_argument('--headx', type=int, default=0)
ap.add_argument('--ctx', type=int, default=0)
ap.add_argument('--hstat', type=int, default=0)
ap.add_argument('--frec', type=float, default=0.0)
ap.add_argument('--ssl', type=float, default=0.0)
ap.add_argument('--popaux', type=float, default=0.0)
ap.add_argument('--aux_ord', type=float, default=0.0)
ap.add_argument('--ft_head', type=int, default=0)
ap.add_argument('--ca2', type=int, default=0)
ap.add_argument('--drop', type=float, default=0.0)
ap.add_argument('--arch', default='v7')
ap.add_argument('--nh', type=int, default=2)
ap.add_argument('--nc', type=int, default=2)
ap.add_argument('--ffn', type=int, default=2)
ap.add_argument('--hself', type=int, default=0)
ap.add_argument('--amp', default='bf16')
ap.add_argument('--store', default='cuda')
ap.add_argument('--tab_store', default='cuda')
ap.add_argument('--d_id', type=int, default=24)
ap.add_argument('--cf', type=int, default=0)
ap.add_argument('--xneg_w', type=float, default=0.0)
ap.add_argument('--new_lr', type=float, default=0.0)
ap.add_argument('--no_test', type=int, default=0)  # sweep mode: out-of-fold val only, no test predictions
ap.add_argument('--sched', default='const')  # const | cos (cosine to 10% with a short warm-up)
ap.add_argument('--warm', type=int, default=30)
ap.add_argument('--ft_mode', default='all')  # all | dec (candidate decoder + output head only) | head
ap.add_argument('--l2sp', type=float, default=0.0)  # pull to the pretrained weights: l2sp * sum (w - w0)^2
ap.add_argument(
    '--pl_test', default=''
)  # teacher scores for test rows (npy): soft pseudo-labels on test feeds during the fine-tune
ap.add_argument(
    '--pl_val', default=''
)  # teacher scores for val rows: soft labels on the HELD-OUT fold feeds too (unlabelled use)
ap.add_argument('--pl_w', type=float, default=1.0)
ap.add_argument('--pl_T', type=float, default=1.0)
ap.add_argument(
    '--pl_ratio', type=float, default=1.0
)  # pseudo-labelled batches per labelled batch   # lr of modules absent in the checkpoint (e.g. a new input block)
args = ap.parse_args()
nnlib.args.tok = args.tok
nnlib.args.maxb = args.maxb
nnlib.STORE['data'] = args.store
nnlib.STORE['tab'] = args.tab_store
nnlib.XF['on'] = bool(args.xf)
nnlib.IS['on'] = bool(args.istat)
nnlib.FXN['on'] = bool(args.fxn)
nnlib.HS['on'] = int(args.hstat)
nnlib.CF['on'] = bool(args.cf)
AMP = torch.bfloat16 if args.amp == 'bf16' else torch.float16
scaler = torch.cuda.amp.GradScaler(enabled=(args.amp == 'fp16'))
torch.manual_seed(args.seed)
OUT = f'{args.out}/ft_{args.tag}'
os.makedirs(OUT, exist_ok=True)
log = open(f'{OUT}/log.txt', 'a')


def P(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + '\n')
    log.flush()


P('args', vars(args))
t0 = time.time()
va = load_part('val', with_ids=bool(args.iid))
te = load_part('test', with_ids=bool(args.iid))
n_ids = 0
if args.iid:
    idmap = torch.from_numpy(np.load(f'{args.src}/idmap.npy')).to(dev)
    n_ids = (
        int(json.load(open(f'{args.src}/meta.json'))['n_ids'])
        if os.path.exists(f'{args.src}/meta.json')
        else int(idmap.max()) + 1
    )
    for g in (va, te):
        g['idmap'] = idmap
        g['n_ids'] = n_ids
vd = load('val', ['c_off', 'c_tgt', 'ts', 'user_id'], mmap=False)
off = vd['c_off']
y = vd['c_tgt']
F = len(off) - 1
fi_rows = np.repeat(np.arange(F), np.diff(off))
# folds identical to gbdt_v1.py
uid = vd['user_id'].astype(np.int64)
gkey = np.where(uid > 0, uid, -(np.arange(F) + 1))
_, ginv = np.unique(gkey, return_inverse=True)
fold = np.random.default_rng(12345).permutation(ginv.max() + 1)[ginv] % 5
vday = (((vd['ts'].astype(np.int64) + 3 * 3600) // 86400) != ((vd['ts'].min() + 3 * 3600) // 86400)).astype(int)
rng = np.random.default_rng(args.seed)
tb = make_batches(te, np.arange(te['F']), False, rng)


def predict(model, g, batches, n):
    model.eval()
    out = torch.zeros(n, device=dev)
    with torch.no_grad(), torch.autocast('cuda', dtype=AMP):
        for fb in batches:
            b = gather(g, fb, False)
            s = model(b).float()
            out[b['ci'][b['cm']]] = s[b['cm']]
    model.train()
    return out.cpu().numpy()


PL = None
if args.pl_test:

    def _zs(x, off_):
        fi_ = np.repeat(np.arange(len(off_) - 1), np.diff(off_))
        c_ = np.diff(off_).astype(np.float64)
        x = x.astype(np.float64)
        mu_ = np.bincount(fi_, weights=x, minlength=len(c_)) / c_
        sd_ = np.sqrt(np.maximum(np.bincount(fi_, weights=x * x, minlength=len(c_)) / c_ - mu_**2, 1e-12))
        return ((x - mu_[fi_]) / sd_[fi_]).astype(np.float32)

    PL = torch.from_numpy(_zs(np.load(args.pl_test), te['c_off'].cpu().numpy())).to(dev)
    PLV = torch.from_numpy(_zs(np.load(args.pl_val), off)).to(dev) if args.pl_val else None
    P('pseudo-labels: test rows', PL.shape[0], '| val teacher', bool(args.pl_val))
oof = np.zeros((args.epochs + 1, len(y)), np.float32)
test_acc = np.zeros((args.epochs + 1, int(te['c_off'][-1])), np.float64)
for k in range(5):
    model = (
        nnlib.Net2(
            args.d,
            args.heads,
            drop=args.drop,
            nh=args.nh,
            nc=args.nc,
            ffn=args.ffn,
            istat=args.istat,
            xf=args.xf,
            fx=13 if args.fxn else 0,
            headx=args.headx,
            n_ids=n_ids,
            d_id=args.d_id,
            ctx=args.ctx,
            ordh=int(args.aux_ord > 0),
            hstat=args.hstat,
            frec=int(args.frec > 0),
            ssl=int(args.ssl > 0),
            popaux=int(args.popaux > 0),
            xh=int(args.xneg_w > 0),
            cf=nnlib.CF['n'] if args.cf else 0,
            cf_zero=1,
        )
        if args.arch == 'v8'
        else Net(
            args.d,
            args.heads,
            n_ids=n_ids,
            d_id=args.d_id,
            cset=args.cset,
            hself=args.hself,
            xf=args.xf,
            istat=args.istat,
            fx=13 if args.fxn else 0,
            sims2=args.sims2,
            ca2=args.ca2,
            drop=args.drop,
            cf=nnlib.CF['n'] if args.cf else 0,
            cf_zero=1,
            hstat=args.hstat,
            ordh=int(args.aux_ord > 0),
        )
    ).to(dev)
    if not args.scratch:
        sd = torch.load(f'{args.src}/model.pt', map_location=dev)
        r_ = model.load_state_dict(sd, strict=False)
        new_keys = set(r_.missing_keys)
        if k == 0 and (r_.missing_keys or r_.unexpected_keys):
            P('new modules (missing in checkpoint):', sorted(new_keys), '| unexpected:', list(r_.unexpected_keys))
    else:
        new_keys = set()
    if args.ft_head:
        for n_, p_ in model.named_parameters():
            p_.requires_grad = n_.startswith(('head.', 'sim_mlp.', 'sim2_mlp.', 'fm.', 'ism.', 'fxm.'))
    if args.ft_mode == 'dec':
        for n_, p_ in model.named_parameters():
            p_.requires_grad = n_.startswith(('dec.', 'head.', 'oln.'))
    elif args.ft_mode == 'head':
        for n_, p_ in model.named_parameters():
            p_.requires_grad = n_.startswith('head.')
    base_p = [p_ for n_, p_ in model.named_parameters() if p_.requires_grad and n_ not in new_keys]
    new_p = [p_ for n_, p_ in model.named_parameters() if p_.requires_grad and n_ in new_keys]
    opt = torch.optim.AdamW(
        [{'params': base_p, 'lr': args.lr}] + ([{'params': new_p, 'lr': args.new_lr or args.lr}] if new_p else []),
        weight_decay=args.wd,
        betas=(0.9, 0.98),
    )
    trf = np.flatnonzero(fold != k)
    vaf = np.flatnonzero(fold == k)
    _lr0 = [g_['lr'] for g_ in opt.param_groups]
    _nb = len(make_batches(va, trf, True, np.random.default_rng(0)))
    _T = max(_nb * args.epochs, 1)
    _st = 0
    _p0 = [(p_, p_.detach().clone()) for p_ in model.parameters() if p_.requires_grad] if args.l2sp > 0 else []
    vbk = make_batches(va, vaf, False, rng)
    rows_k = np.flatnonzero(fold[fi_rows] == k)
    nV = int(va['c_off'][-1])
    nT = int(te['c_off'][-1])
    p = predict(model, va, vbk, nV)
    oof[0, rows_k] = p[rows_k]
    if not args.no_test:
        test_acc[0] += predict(model, te, tb, nT)
    for ep in range(args.epochs):
        for fb in make_batches(va, trf, True, rng):
            b = gather(va, fb, False)
            tg = va['c_tgt'][b['ci']].float() * b['cm'].float()
            with torch.autocast('cuda', dtype=AMP):
                s = model(b).float()
            s = s.masked_fill(~b['cm'], -1e4)
            lp = torch.log_softmax(s, 1)
            nc = tg.sum(1)
            ok = nc > 0
            loss = (-(lp * tg).sum(1)[ok] / nc[ok]).mean()
            if _p0:
                loss = loss + args.l2sp * sum(((p_ - q_) ** 2).sum() for p_, q_ in _p0)
            if args.sched == 'cos':
                import math

                fac = min(1.0, (_st + 1) / max(args.warm, 1)) * (
                    0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(_st, _T) / _T))
                )
                for g_, l0 in zip(opt.param_groups, _lr0):
                    g_['lr'] = l0 * fac
            _st += 1
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            if PL is not None:
                npl = int(args.pl_ratio) + (1 if rng.random() < args.pl_ratio - int(args.pl_ratio) else 0)
                for _ in range(npl):
                    use_val = PLV is not None and rng.random() < len(vaf) / (len(vaf) + te['F'])
                    gsrc, tch, pool = (va, PLV, vaf) if use_val else (te, PL, None)
                    fbp = rng.choice(pool, 96, replace=False) if use_val else rng.choice(te['F'], 96, replace=False)
                    fbp = fbp[np.argsort(gsrc['L'][torch.as_tensor(fbp, device=gsrc['L'].device)].cpu().numpy())]
                    bp = gather(gsrc, fbp, False)
                    with torch.autocast('cuda', dtype=AMP):
                        sp_ = model(bp).float()
                    sp_ = sp_.masked_fill(~bp['cm'], -1e4)
                    lps = torch.log_softmax(sp_, 1)
                    tt = (tch[bp['ci']] * args.pl_T).masked_fill(~bp['cm'], -1e4)
                    tp_ = torch.softmax(tt, 1)
                    lpl = args.pl_w * (-(tp_ * lps).sum(1)).mean()
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(lpl).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
        p = predict(model, va, vbk, nV)
        oof[ep + 1, rows_k] = p[rows_k]
        if not args.no_test:
            test_acc[ep + 1] += predict(model, te, tb, nT)
    P(f'fold {k} done t={time.time() - t0:.0f}s')
res = []
for e in range(args.epochs + 1):
    per = ndcg_feeds(oof[e], y, off, return_per_feed=True)
    res.append(float(np.nanmean(per)))
    P(
        f'epoch {e}: OOF NDCG {np.nanmean(per):.5f} d1 {np.nanmean(per[vday == 0]):.5f} d2 {np.nanmean(per[vday == 1]):.5f}'
    )
be = int(np.argmax(res))
P('best epoch', be, res[be])
for e in range(args.epochs + 1):
    np.save(f'{OUT}/val_e{e}.npy', oof[e])
    if not args.no_test:
        np.save(f'{OUT}/test_e{e}.npy', (test_acc[e] / 5).astype(np.float32))
json.dump(dict(args=vars(args), curve=res, best_epoch=be), open(f'{OUT}/meta.json', 'w'))
P('done', round(time.time() - t0, 1))
