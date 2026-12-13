# v7 NN: candidate -> history target attention + explicit cosine sims; listwise softmax on TRAIN feeds,
# train-only nuisance (prod position bucket, distance-to-end bucket) added to the logit and dropped at inference.
# GPU-resident data. Usage: python nn_v7.py --tag a1 [--epochs 1] ...
import os, sys, time, json, math, argparse
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, EMB, EMB_N, ndcg_feeds, feed_index
import nnlib
from nnlib import load_part, make_batches, gather, Net

ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True)
ap.add_argument('--epochs', type=float, default=1.0)
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--wd', type=float, default=0.01)
ap.add_argument('--d', type=int, default=128)
ap.add_argument('--heads', type=int, default=4)
ap.add_argument('--tok', type=int, default=49152)
ap.add_argument('--maxb', type=int, default=768)
ap.add_argument('--hmax', type=int, default=256)
ap.add_argument('--eval_every', type=int, default=1500)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--nuis', type=int, default=1)
ap.add_argument('--drop_last_click', type=int, default=0)
ap.add_argument('--out', default=os.environ.get('CUP7_OUT', './runs_pre_merge/v7n3'))
ap.add_argument('--max_feeds', type=int, default=0)
ap.add_argument('--iid', type=int, default=0)
ap.add_argument('--minc', type=int, default=5)
ap.add_argument('--d_id', type=int, default=24)
ap.add_argument('--id_drop', type=float, default=0.3)
ap.add_argument('--store', default='cuda' if torch.cuda.is_available() else 'cpu')
ap.add_argument('--tab_store', default='cuda' if torch.cuda.is_available() else 'cpu')
ap.add_argument('--amp', default='bf16')
ap.add_argument('--cset', type=int, default=0)
ap.add_argument('--xf', type=int, default=0)
ap.add_argument('--istat', type=int, default=0)
ap.add_argument('--fxn', type=int, default=0)
ap.add_argument('--min_after', type=int, default=-1)
ap.add_argument('--aux_pos', type=float, default=0.0)
ap.add_argument('--fdrop', type=float, default=0.0)
ap.add_argument('--drop', type=float, default=0.0)
ap.add_argument('--cdrop', type=float, default=0.0)
ap.add_argument('--ls', type=float, default=1.0)
ap.add_argument('--sims2', type=int, default=0)
ap.add_argument('--headx', type=int, default=0)
ap.add_argument('--ctx', type=int, default=0)
ap.add_argument('--hstat', type=int, default=0)
ap.add_argument('--frec', type=float, default=0.0)
ap.add_argument('--ssl', type=float, default=0.0)
ap.add_argument('--popaux', type=float, default=0.0)
ap.add_argument('--ssl_p', type=float, default=0.15)
ap.add_argument('--frec_p', type=float, default=0.3)
ap.add_argument('--hdrop', type=float, default=0.0)
ap.add_argument('--fnorm', default='mean')
ap.add_argument('--gce_q', type=float, default=0.0)
ap.add_argument('--rdrop', type=float, default=0.0)
ap.add_argument('--top_w', type=float, default=0.0)
ap.add_argument('--aux_ord', type=float, default=0.0)
ap.add_argument('--ord_tau', type=float, default=10.0)
ap.add_argument('--ord_skipclk', type=int, default=1)
ap.add_argument('--ord_mode', default='all')
ap.add_argument('--w_within', type=float, default=0.0)
ap.add_argument('--nuis_pos', type=int, default=1)
ap.add_argument('--nuis_end', type=int, default=1)
ap.add_argument('--ca2', type=int, default=0)
ap.add_argument('--swa', type=float, default=0.0)
ap.add_argument('--arch', default='v7')
ap.add_argument('--nh', type=int, default=2)
ap.add_argument('--nc', type=int, default=2)
ap.add_argument('--ffn', type=int, default=2)
ap.add_argument('--joint_fold', type=int, default=-1)
ap.add_argument('--joint_p', type=float, default=0.1)
ap.add_argument('--joint_w', type=float, default=1.0)
ap.add_argument('--loss', default='softmax')
ap.add_argument('--hself', type=int, default=0)
ap.add_argument('--cf', type=int, default=0)  # collaborative features (cf_score2.py), 15 cols
ap.add_argument(
    '--init', default=''
)  # start from a checkpoint (new modules keep their init; --cf input starts at zero)
ap.add_argument(
    '--hpop', type=int, default=0
)  # popularity of history items as an input of history tokens (feat_hpop.py), v8 only
ap.add_argument(
    '--aux_f5', type=float, default=0.0
)  # weight of the auxiliary target "f5 rises by the next appearance" (feat_auxf5.py), v8 only
ap.add_argument(
    '--aux_ctr', type=float, default=0.0
)  # weight of the auxiliary target "click rate of the item in other feeds in the next 6 h" (feat_auxctr.py), v8 only
ap.add_argument(
    '--aux_pool', type=float, default=0.0
)  # probability of an extra step on a val/test POOL batch with the f5 target only (needs --aux_f5): the only dense supervision in the pool regime, no labels used
ap.add_argument('--aux_pool_w', type=float, default=0.5)
ap.add_argument(
    '--aux_f3', type=float, default=0.0
)  # weight of the auxiliary target "personal category score f3 rises by the user's next feed" (feat_auxf3.py)
ap.add_argument(
    '--aux_du', type=float, default=0.0
)  # weight of the auxiliary target "cos(candidate, shift of the user embedding to the user's next feed)" (feat_auxdu.py)
ap.add_argument(
    '--simproj', type=int, default=0
)  # K learnable similarity projections candidate <-> history event as attention bias (v8)
ap.add_argument(
    '--itower', type=int, default=0
)  # nonlinear item tower (2-layer MLP instead of a linear projection), v8
ap.add_argument(
    '--sp_x', type=int, default=0
)  # with --simproj: extra similarity summaries (non-view events, events of the candidate's category)
ap.add_argument(
    '--sp_cnt', type=int, default=0
)  # with --simproj: soft count of history events closer than a learnable threshold
ap.add_argument(
    '--sp_gate', type=int, default=0
)  # with --simproj: similarity weights conditioned on the history event (type, recency, content)
ap.add_argument(
    '--sp_mlp', type=int, default=0
)  # with --simproj (v8): width of a shared nonlinear tower under the projections (e.g. 256); 0 = linear projections of the raw vector
ap.add_argument(
    '--sp_cc', type=int, default=0
)  # with --simproj (v8): K projections for candidate <-> candidate similarity (summaries + bias of the candidate self-attention)
ap.add_argument(
    '--sp_z', type=int, default=0
)  # with --simproj (v8): similarity summaries also centred and scaled within the feed
ap.add_argument(
    '--sp_sh', type=int, default=0
)  # with --simproj (v8): one shared projection for the candidate and the history event
ap.add_argument(
    '--sp_cu', type=int, default=0
)  # with --simproj (v8): K learned projections for candidate <-> user-vector similarity (features, raw and centred within the feed)
ap.add_argument(
    '--sp_bx', type=int, default=0
)  # with --simproj (v8): attention-bias input extended with the raw cosine, the same-category flag and their product, output x4
ap.add_argument(
    '--blk_drop', type=float, default=0.0
)  # share of candidate rows whose collaborative (cfk) and other-showings (fx) blocks are hidden during training, each block independently
ap.add_argument('--sp_nobias', type=int, default=0)  # with --simproj: ablation, summaries only (no attention bias)
ap.add_argument('--sp_nofeat', type=int, default=0)  # with --simproj: ablation, attention bias only (no summaries)
ap.add_argument(
    '--ema', type=float, default=0.0
)  # EMA of the weights (e.g. 0.9996); the EMA model is scored at the end next to the raw one
ap.add_argument(
    '--ema2', type=float, default=-1.0
)  # second, longer EMA scored next to the first one (val_ema2.npy / test_ema2.npy); -1 = 0.9999 whenever --ema is on, 0 = off
ap.add_argument(
    '--cnt_drop', type=float, default=0.0
)  # share of candidate rows whose train-table counters (istat, hstat) are hidden during training
ap.add_argument(
    '--cnt2', type=int, default=0
)  # item counters by user halves (feat_cnt2.py, CUP7_CN2): train rows get the other half's tables, val/test are scored with both sets and averaged (v8)
ap.add_argument(
    '--finx', type=int, default=0
)  # extra candidate inputs: f1-f5 centred within the feed, harmonics of f, log(number of candidates) (v8)
ap.add_argument('--umem', type=int, default=0)  # the user vector as a separate token of the encoder memory (v8)
ap.add_argument(
    '--feed_mask', default=''
)  # bool per train feed: train only on feeds with True (applied after --max_feeds, so the base sample stays the same)
ap.add_argument(
    '--vsub', type=int, default=0
)  # val-like pseudo-feeds: only train feeds with >= vsub candidates, random subset of each (see below)
ap.add_argument(
    '--vsub_pos', default='all'
)  # all: every clicked row stays; one: one random clicked row is forced in, the others are sampled like the rest
ap.add_argument(
    '--vsub_mode', default='val'
)  # val: subset sizes follow the val feed lengths; full: long feeds as they are
ap.add_argument('--xneg', type=int, default=0)  # swapped negatives per feed
ap.add_argument('--xneg_f2', type=int, default=0)
ap.add_argument('--xneg_w', type=float, default=0.0)  # weight of the real-vs-swapped head
ap.add_argument('--xneg_click', type=int, default=1)  # swapped items take part in the click softmax
ap.add_argument('--warm', type=int, default=300)
ap.add_argument('--lr_floor', type=float, default=0.1)
ap.add_argument(
    '--dump_train', type=int, default=0
)  # with --init and --epochs 0: score all train rows with the main head (train_score.npy; 2 = also the order head, train_ord.npy) and exit
ap.add_argument(
    '--distill', type=float, default=0.0
)  # weight w of the teacher in the listwise target: (1-w) * clicks / n_clicks + w * softmax(teacher logits)  (CUP7_TCH)
ap.add_argument(
    '--ord_prand', type=int, default=0
)  # weight the order-head loss of a feed by 1 - p(random order)  (CUP7_PRND)
ap.add_argument('--dom', type=int, default=0)  # domain embedding production order / random order (v8); needs CUP7_PRND
ap.add_argument(
    '--ft_val', type=int, default=0
)  # with --init and --epochs 0: fine-tune the net on VAL by 5 folds of users (folds of nn_ft.py), this many epochs; out-of-fold val + test = mean of the fold models
ap.add_argument('--ft_lr', type=float, default=5e-5)
ap.add_argument('--ft_notest', type=int, default=0)  # ft_val sweep: no test predictions
ap.add_argument(
    '--fxg', type=int, default=0
)  # v8: per-feed geometry of the other-showings block as an extra input of that block (needs <CUP7_FXN>/<part>_fxg.npy, feat_fx_anch.py)
ap.add_argument(
    '--opt', default='adamw'
)  # muon: Muon on the hidden matrices (nn.Linear weights, q/k/v blocks of attention) + AdamW on the rest, one shared LR
ap.add_argument(
    '--sched', default='cos'
)  # cool: linear warmup, constant LR, then cooldown over the last --cool_frac of the steps: lr * (floor + (1-floor) * (1 - sqrt(p)))
ap.add_argument('--cool_frac', type=float, default=0.2)
args = ap.parse_args()
torch.manual_seed(args.seed)
np.random.seed(args.seed)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
nnlib.args.tok = args.tok
nnlib.args.maxb = args.maxb
nnlib.args.hmax = args.hmax
nnlib.CN2['on'] = bool(args.cnt2)
nnlib.TCH['on'] = args.distill > 0
nnlib.PRND['on'] = bool(args.ord_prand or args.dom)
nnlib.STORE['data'] = args.store
nnlib.STORE['tab'] = args.tab_store
nnlib.XF['on'] = bool(args.xf)
nnlib.IS['on'] = bool(args.istat)
nnlib.FXN['on'] = bool(args.fxn)
nnlib.FXG['on'] = bool(args.fxg)
nnlib.HS['on'] = int(args.hstat)
nnlib.CF['on'] = bool(args.cf)
nnlib.HP['on'] = bool(args.hpop)
nnlib.A5['on'] = int(args.aux_f5 > 0) + 2 * int(args.aux_ctr > 0) + 4 * int(args.aux_f3 > 0) + 8 * int(args.aux_du > 0)
from nnlib import prefetch

AMP = torch.bfloat16 if args.amp == 'bf16' else torch.float16
scaler = torch.amp.GradScaler('cuda', enabled=(args.amp == 'fp16' and dev.type == 'cuda'))
OUT = f'{args.out}/nn_{args.tag}'
os.makedirs(OUT, exist_ok=True)
log = open(f'{OUT}/log.txt', 'a')


def P(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + '\n')
    log.flush()


P('args', vars(args))
t0 = time.time()


tr = load_part('train', with_ids=bool(args.iid))
P(
    'train on gpu',
    round(time.time() - t0, 1),
    's, mem',
    (torch.cuda.memory_allocated() // 2**20 if dev.type == 'cuda' else 0),
    'MiB',
)
va = load_part('val', with_ids=bool(args.iid))
te = load_part('test', with_ids=bool(args.iid))
P(
    'val/test on gpu',
    round(time.time() - t0, 1),
    'mem',
    (torch.cuda.memory_allocated() // 2**20 if dev.type == 'cuda' else 0),
)

# nuisance buckets for train: pos bucket, distance-to-end (by pos rank within feed)
with torch.no_grad():
    sdv = tr['c_off'].device
    fi = torch.repeat_interleave(torch.arange(tr['F'], device=sdv), tr['L'])
    key = fi * 4096 + tr['c_pos'].to(torch.int64).clamp(0, 4095)
    order = torch.argsort(key)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(len(order), device=sdv) - torch.repeat_interleave(tr['c_off'][:-1], tr['L'])
    endd = (tr['L'][fi] - 1 - rank).clamp(0, 31).to(torch.uint8)
    p = tr['c_pos'].to(torch.float32)
    pb = torch.where(p < 32, p, 32 + torch.floor(torch.log2(p.clamp(min=32) / 32) * 8)).clamp(0, 63).to(torch.uint8)
    tr['endb'] = endd
    tr['posb'] = pb
    if args.aux_ord > 0:
        tr['rk'] = rank.clamp(max=32000).to(torch.int16)
    if args.aux_pos > 0:
        tr['relpos'] = (rank.float() / (tr['L'][fi] - 1).clamp(min=1).float()).to(torch.float16)
    if args.min_after >= 0:
        tgk = tr['c_tgt'].to(torch.int64)
        e_full = tr['L'][fi] - 1 - rank
        ea = torch.where(tgk > 0, e_full, torch.full_like(e_full, 1 << 30))
        after = torch.full((tr['F'],), 1 << 30, device=sdv, dtype=torch.int64).scatter_reduce(0, fi, ea, 'amin')
        keep_feed_mask = (after >= args.min_after) & (after < (1 << 30))
        P('min_after', args.min_after, 'keeps feeds', int(keep_feed_mask.sum()), 'of', tr['F'])
        KEEP_FEEDS = torch.nonzero(keep_feed_mask).squeeze(1).cpu().numpy()
    if args.drop_last_click:
        # mark last click in feed (max pos among clicked) -> excluded from positives
        tg = tr['c_tgt'].to(torch.int64)
        kc = torch.where(tg > 0, rank, torch.full_like(rank, -1))
        mx = torch.full((tr['F'],), -1, device=sdv, dtype=torch.int64).scatter_reduce(0, fi, kc, 'amax')
        is_last = (tg > 0) & (rank == mx[fi])
        tr['c_tgt_eff'] = torch.where(is_last, torch.zeros_like(tr['c_tgt']), tr['c_tgt'])
    del fi, key, order, rank, p
(torch.cuda.empty_cache() if dev.type == 'cuda' else None)
P('nuisance ready', round(time.time() - t0, 1))


n_ids = 0
if args.iid:
    with torch.no_grad():
        NI = (
            int(
                max(
                    tr['c_item'].max(),
                    tr['h_item'].max(),
                    va['c_item'].max(),
                    va['h_item'].max(),
                    te['c_item'].max(),
                    te['h_item'].max(),
                )
            )
            + 1
        )
        cnt = torch.bincount(tr['c_item'].long(), minlength=NI)
        keep = cnt >= args.minc
        n_ids = int(keep.sum())
        idmap = torch.where(keep, torch.cumsum(keep.int(), 0) - 1, torch.full_like(cnt, -1)).to(torch.int32)
        del cnt, keep
    for g in (tr, va, te):
        g['idmap'] = idmap
        g['n_ids'] = n_ids
    np.save(f'{OUT}/idmap.npy', idmap.cpu().numpy())
    P('item ids', n_ids, 'NI', NI)

HP_N = (
    int(np.load(f'{nnlib.HP["dir"]}/val_hpop.npy', mmap_mode='r').shape[1]) if args.hpop else 0
)  # 3: popularity; 6: + mean f1 / f4 / f5 of the item (feat_hattr.py)
model = (
    nnlib.Net2(
        args.d,
        args.heads,
        fxg=args.fxg,
        sp=args.simproj,
        sp_x=args.sp_x,
        sp_cnt=args.sp_cnt,
        sp_gate=args.sp_gate,
        sp_mlp=args.sp_mlp,
        sp_cc=args.sp_cc,
        sp_z=args.sp_z,
        sp_bx=args.sp_bx,
        sp_sh=args.sp_sh,
        sp_cu=args.sp_cu,
        cnt2=args.cnt2,
        finx=args.finx,
        umem=args.umem,
        dom=args.dom,
        sp_nobias=args.sp_nobias,
        sp_nofeat=args.sp_nofeat,
        itower=args.itower,
        hpop=HP_N,
        a5=int(args.aux_f5 > 0),
        a6=int(args.aux_ctr > 0),
        a7=int(args.aux_f3 > 0),
        a9=int(args.aux_du > 0),
        nh=args.nh,
        nc=args.nc,
        ffn=args.ffn,
        istat=args.istat,
        xf=args.xf,
        drop=args.drop,
        ls=args.ls,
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
        cf_zero=int(bool(args.init)),
        xf_zero=int(bool(args.init)),
    )
    if args.arch == 'v8'
    else Net(
        args.d,
        args.heads,
        sp=args.simproj,
        sp_x=args.sp_x,
        n_ids=n_ids,
        d_id=args.d_id,
        cset=args.cset,
        hself=args.hself,
        xf=args.xf,
        dom=int(args.joint_fold >= 0),
        istat=args.istat,
        aux=int(args.aux_pos > 0),
        drop=args.drop,
        fx=13 if args.fxn else 0,
        sims2=args.sims2,
        ca2=args.ca2,
        cf=nnlib.CF['n'] if args.cf else 0,
        cf_zero=int(bool(args.init)),
        hstat=args.hstat,
        ordh=int(args.aux_ord > 0),
        xf_zero=int(bool(args.init)),
        a5=int(args.aux_f5 > 0),
        a6=int(args.aux_ctr > 0),
        a7=int(args.aux_f3 > 0),
        a9=int(args.aux_du > 0),
    )
).to(dev)
P('params', sum(p.numel() for p in model.parameters()))
if args.init:
    _sd = torch.load(args.init, map_location=dev)
    _r = model.load_state_dict(_sd, strict=False)
    P('init from', args.init, '| missing', list(_r.missing_keys), '| unexpected', list(_r.unexpected_keys))
if args.xneg > 0:
    nnlib.build_xpool(tr)
    nnlib.args.xneg = args.xneg
    nnlib.args.xneg_f2 = args.xneg_f2
    P('xneg pool ready', round(time.time() - t0, 1))
rng = np.random.default_rng(args.seed)
all_feeds = KEEP_FEEDS if args.min_after >= 0 else np.arange(tr['F'])
if args.max_feeds:
    all_feeds = rng.choice(all_feeds, args.max_feeds, replace=False)
if args.feed_mask:
    _fm = np.load(args.feed_mask)
    all_feeds = all_feeds[_fm[all_feeds]]
    P('feed_mask keeps', len(all_feeds))
trv = tr
if args.vsub > 0:
    # val / test lists are a random part of what was served (shown shuffled), train lists are the top of it in prod order.
    # Use only long train feeds and cut each of them, anew every epoch, to a random subset (clicked rows always stay) whose size follows the val lengths.
    _Lf = tr['L'].cpu().numpy().astype(np.int64)
    _of = tr['c_off'].cpu().numpy().astype(np.int64)
    all_feeds = np.sort(all_feeds[_Lf[all_feeds] >= args.vsub])
    _vl = va['L'].cpu().numpy().astype(np.int64)
    _st = _of[all_feeds]
    _ln = _Lf[all_feeds]
    _cum = np.zeros(len(all_feeds) + 1, np.int64)
    np.cumsum(_ln, out=_cum[1:])
    _fi = np.repeat(np.arange(len(all_feeds), dtype=np.int32), _ln)
    _row = (np.repeat(_st - _cum[:-1], _ln) + np.arange(_cum[-1])).astype(np.int32)
    _pos = (tr['c_tgt'][torch.as_tensor(_row.astype(np.int64), device=tr['c_tgt'].device)] > 0).cpu().numpy()

    def vsub_make():
        m = _ln.copy() if args.vsub_mode == 'full' else np.minimum(rng.choice(_vl, len(all_feeds)), _ln)
        key = rng.random(int(_cum[-1]), dtype=np.float32)
        if args.vsub_pos == 'all':
            key[_pos] = -1.0
        else:
            pi = np.flatnonzero(_pos)
            fpi = _fi[pi]
            o_ = np.lexsort((rng.random(len(pi), dtype=np.float32), fpi))
            first = np.ones(len(pi), bool)
            first[1:] = fpi[o_][1:] != fpi[o_][:-1]
            key[pi[o_][first]] = -1.0
        o = np.lexsort((key, _fi))  # feeds keep their blocks, rows inside a block go clicked first, then random
        keep = (np.arange(_cum[-1]) - _cum[:-1][_fi]) < m[_fi]
        perm = _row[o][keep]
        fi2 = _fi[keep]
        perm = perm[np.lexsort((rng.random(len(perm), dtype=np.float32), fi2))]  # random order inside the pseudo-feed
        vl = np.zeros(tr['F'], np.int64)
        vl[all_feeds] = m
        co = np.zeros(tr['F'] + 1, np.int64)
        np.cumsum(vl, out=co[1:])
        g2 = dict(tr)
        sd_ = tr['c_off'].device
        g2['c_perm'] = torch.as_tensor(perm.astype(np.int64), device=sd_)
        g2['c_off'] = torch.as_tensor(co, device=sd_)
        g2['L'] = torch.as_tensor(vl, device=sd_).to(tr['L'].dtype)
        return g2

    trv = vsub_make()
    P(
        'vsub',
        args.vsub,
        args.vsub_mode,
        'feeds',
        len(all_feeds),
        'rows',
        int(_cum[-1]),
        '-> pseudo rows',
        int(trv['c_off'][-1]),
        round(time.time() - t0, 1),
    )
ep_batches = make_batches(trv, all_feeds, True, rng)
steps_per_ep = len(ep_batches)
total = int(steps_per_ep * args.epochs)
P('steps/epoch', steps_per_ep, 'total', total)
warm = args.warm


def lr_mult(st):
    if args.sched == 'cool':
        c0_ = round((1 - args.cool_frac) * total)
        if st < warm:
            return (st + 1) / warm
        if st < c0_:
            return 1.0
        return args.lr_floor + (1 - args.lr_floor) * (1 - math.sqrt(min((st - c0_) / max(1, total - c0_), 1.0)))
    return min(1.0, (st + 1) / warm) * (
        args.lr_floor + (1 - args.lr_floor) * 0.5 * (1 + math.cos(math.pi * min(st, total) / max(total, 1)))
    )


opt2 = None
if args.opt == 'muon':
    lin_w_ = {id(m_.weight) for m_ in model.modules() if isinstance(m_, torch.nn.Linear) and min(m_.weight.shape) > 1}
    mu_p, ad_dec, ad_nod = [], [], []
    for n_, p_ in model.named_parameters():
        if id(p_) in lin_w_:
            mu_p.append(p_)
        elif n_.endswith('in_proj_weight') and p_.ndim == 2:
            p_._muon_chunks = 3
            mu_p.append(p_)
        elif p_.ndim >= 2:
            ad_dec.append(p_)
        else:
            ad_nod.append(p_)
    opt = torch.optim.AdamW(
        [dict(params=ad_dec, weight_decay=args.wd), dict(params=ad_nod, weight_decay=0.0)],
        lr=args.lr,
        betas=(0.9, 0.98),
    )
    opt2 = nnlib.Muon(mu_p, lr=args.lr, weight_decay=args.wd, momentum=0.95, nesterov=True)
    P(
        'muon: matrices',
        len(mu_p),
        'params',
        sum(p_.numel() for p_ in mu_p),
        '| adamw with decay',
        sum(p_.numel() for p_ in ad_dec),
        'without',
        sum(p_.numel() for p_ in ad_nod),
    )
    sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lr_mult)
else:
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)

vfeeds = np.arange(va['F'])
tfeeds = np.arange(te['F'])
vb = make_batches(va, vfeeds, False, rng)
tb = make_batches(te, tfeeds, False, rng)
vd = load('val', ['c_off', 'c_tgt', 'ts', 'user_id'], mmap=False)
_uid = vd['user_id'].astype(np.int64)
_F = len(vd['c_off']) - 1
_g = np.where(_uid > 0, _uid, -(np.arange(_F) + 1))
_, _gi = np.unique(_g, return_inverse=True)
vfold = np.random.default_rng(12345).permutation(_gi.max() + 1)[_gi] % 5
if args.joint_fold >= 0:
    jtr = np.flatnonzero(vfold != args.joint_fold)
    jho = np.flatnonzero(vfold == args.joint_fold)
    vb = make_batches(va, jho, False, rng)  # evaluate on held-out fold only
    _jrng = np.random.default_rng(args.seed + 99)

    def _val_batches():
        while True:
            for fb in make_batches(va, jtr, True, _jrng):
                yield fb

    jit = _val_batches()
    va_t = va['c_tgt']
    P('joint mode: val train feeds', len(jtr), 'held-out', len(jho))
vday = (((vd['ts'].astype(np.int64) + 3 * 3600) // 86400) != ((vd['ts'].min() + 3 * 3600) // 86400)).astype(int)


def predict(g, batches):
    model.eval()
    out = torch.zeros(int(g['c_off'][-1]), device=dev)
    with torch.no_grad(), torch.autocast('cuda', dtype=AMP, enabled=(dev.type == 'cuda')):
        for fb, b in prefetch(g, batches, False):
            s = model(b).float()
            if 'cnt2b' in b:  # counters by user halves: the second set of tables, scores averaged
                b2 = dict(b)
                b2['cnt2'] = b['cnt2b']
                s = 0.5 * (s + model(b2).float())
            out[b['ci'][b['cm']]] = s[b['cm']]
    model.train()
    return out.cpu().numpy()


def predict_ord(g, batches):
    model.eval()
    out = torch.zeros(int(g['c_off'][-1]), device=dev)
    with torch.no_grad(), torch.autocast('cuda', dtype=AMP, enabled=(dev.type == 'cuda')):
        for fb, b in prefetch(g, batches, False):
            model(b)
            o = model.ohead(model.last_feat).squeeze(-1).float()
            out[b['ci'][b['cm']]] = o[b['cm']]
    model.train()
    return out.cpu().numpy()


def _zf(x, off):
    fi_ = np.repeat(np.arange(len(off) - 1), np.diff(off))
    c_ = np.diff(off).astype(np.float64)
    mu = np.bincount(fi_, weights=x, minlength=len(c_)) / c_
    sd = np.sqrt(np.maximum(np.bincount(fi_, weights=x * x, minlength=len(c_)) / c_ - mu**2, 1e-12))
    return (x - mu[fi_]) / sd[fi_]


def evaluate(tagx):
    sv = predict(va, vb)
    if args.aux_ord > 0 and args.arch == 'v8':
        ov = predict_ord(va, vb).astype(np.float64)
        zo = _zf(ov, vd['c_off'])
        zs = _zf(sv.astype(np.float64), vd['c_off'])
        P(
            f'[ord {tagx}] order head alone {ndcg_feeds(ov, vd["c_tgt"], vd["c_off"]):.5f} | click {ndcg_feeds(zs, vd["c_tgt"], vd["c_off"]):.5f} | click+0.25*ord {ndcg_feeds(zs + 0.25 * zo, vd["c_tgt"], vd["c_off"]):.5f} | +0.5 {ndcg_feeds(zs + 0.5 * zo, vd["c_tgt"], vd["c_off"]):.5f} | -0.25 {ndcg_feeds(zs - 0.25 * zo, vd["c_tgt"], vd["c_off"]):.5f}'
        )
    per = ndcg_feeds(sv, vd['c_tgt'], vd['c_off'], return_per_feed=True)
    if args.joint_fold >= 0:
        per = np.where(vfold == args.joint_fold, per, np.nan)
    P(
        f'[eval {tagx}] val NDCG {np.nanmean(per):.5f} d1 {np.nanmean(per[vday == 0]):.5f} d2 {np.nanmean(per[vday == 1]):.5f}  t={time.time() - t0:.0f}s'
    )
    return sv, float(np.nanmean(per))


POOL = None
if args.aux_pool > 0:
    assert args.aux_f5 > 0 and args.fxn

    def _pool_setup(g):
        fx = g['fxn'].to(dev).float()
        has = (fx[:, 11] >= 0) & (fx[:, 11] <= 3.22)
        d5 = fx[:, 9]  # a next appearance within 24 h (col 11 = log1p hours)
        cls = torch.zeros(len(d5), dtype=torch.long, device=dev)
        cls[has] = 2
        cls[has & (d5 > 1e-4)] = 3
        cls[has & (d5 < -1e-4)] = 1
        gapv = torch.where(has, fx[:, 11], torch.zeros_like(d5))

        def _it():
            while True:
                for fb_ in make_batches(g, np.arange(g['F']), True, rng):
                    yield fb_

        P(
            'pool rows',
            len(d5),
            'with a target',
            round(float(has.float().mean()), 4),
            'classes down/same/up',
            [round(float((cls[has] == k).float().mean()), 3) for k in (1, 2, 3)],
        )
        return (g, cls, gapv, _it())

    POOL = [_pool_setup(va), _pool_setup(te)]
    POOL_PT = te['F'] / (va['F'] + te['F'])
if args.dump_train:
    tball_ = make_batches(tr, np.sort(all_feeds), False, rng)
    P('dump_train: feeds', len(all_feeds), 'batches', len(tball_))
    st_ = predict(tr, tball_)
    np.save(f'{OUT}/train_score.npy', st_.astype(np.float32))
    P('dump_train: main scores saved', round(time.time() - t0, 1))
    if args.dump_train >= 2 and args.aux_ord > 0 and args.arch == 'v8':
        so_ = predict_ord(tr, tball_)
        np.save(f'{OUT}/train_ord.npy', so_.astype(np.float16))
        P('dump_train: order-head scores saved', round(time.time() - t0, 1))
    P('done', round(time.time() - t0, 1))
    sys.exit(0)
if args.ft_val > 0:
    # fine-tune on VAL by folds: every fold model starts from the --init weights, trains on the val feeds of the other 4 folds (listwise click loss only), predicts its own fold and test after every epoch
    import copy

    _sd0 = copy.deepcopy(model.state_dict())
    _vo = np.asarray(vd['c_off']).astype(np.int64)
    _Fv = len(_vo) - 1
    _uid = np.asarray(vd['user_id']).astype(np.int64)
    _gk = np.where(_uid > 0, _uid, -(np.arange(_Fv) + 1))
    _, _gi = np.unique(_gk, return_inverse=True)
    vfold5 = np.random.default_rng(12345).permutation(_gi.max() + 1)[_gi] % 5
    _fiv = np.repeat(np.arange(_Fv), np.diff(_vo))
    nV_ = int(va['c_off'][-1])
    nT_ = int(te['c_off'][-1])
    E_ = args.ft_val
    oof_ = np.zeros((E_ + 1, nV_), np.float32)
    tacc_ = np.zeros((E_ + 1, nT_), np.float64)
    for k_ in range(5):
        model.load_state_dict(_sd0)
        model.train()
        opt_f = torch.optim.AdamW(model.parameters(), lr=args.ft_lr, weight_decay=args.wd, betas=(0.9, 0.98))
        trf_ = np.flatnonzero(vfold5 != k_)
        vaf_ = np.flatnonzero(vfold5 == k_)
        rows_ = np.flatnonzero(vfold5[_fiv] == k_)
        vbk_ = make_batches(va, vaf_, False, rng)
        p_ = predict(va, vbk_)
        oof_[0, rows_] = p_[rows_]
        if not args.ft_notest:
            tacc_[0] += predict(te, tb)
        for e_ in range(E_):
            for fb, b in prefetch(va, make_batches(va, trf_, True, rng), True):
                with torch.autocast('cuda', dtype=AMP, enabled=(dev.type == 'cuda')):
                    s_ = model(b).float()
                tg_ = b['tgt']
                nc_ = tg_.sum(1)
                ok_ = nc_ > 0
                lp_ = torch.log_softmax(s_.masked_fill(~b['cm'], -1e4), 1)
                loss = (-(lp_ * tg_).sum(1)[ok_] / nc_[ok_]).mean()
                opt_f.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt_f)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt_f)
                scaler.update()
            p_ = predict(va, vbk_)
            oof_[e_ + 1, rows_] = p_[rows_]
            if not args.ft_notest:
                tacc_[e_ + 1] += predict(te, tb)
        P(f'ft_val fold {k_} done', round(time.time() - t0, 1))
    for e_ in range(E_ + 1):
        per = ndcg_feeds(oof_[e_], vd['c_tgt'], vd['c_off'], return_per_feed=True)
        P(
            f'[ft_val e{e_}] OOF val NDCG {np.nanmean(per):.5f} d1 {np.nanmean(per[vday == 0]):.5f} d2 {np.nanmean(per[vday == 1]):.5f}'
        )
        np.save(f'{OUT}/val_ft{e_}.npy', oof_[e_])
        if not args.ft_notest:
            np.save(f'{OUT}/test_ft{e_}.npy', (tacc_[e_] / 5).astype(np.float32))
    P('done', round(time.time() - t0, 1))
    sys.exit(0)
CNT_BLANK = {}
BLK_BLANK = {}
if args.blk_drop > 0:
    for k_, t_ in (('cfk', 'cfk'), ('fx', 'fxn')):
        if t_ in tr:
            xs_ = tr[t_][torch.randint(0, tr[t_].shape[0], (400000,))]
            u_, c_ = torch.unique(xs_, dim=0, return_counts=True)
            BLK_BLANK[k_] = u_[c_.argmax()].to(dev)
            P('blk_drop: blank row of', k_, 'covers', round(float(c_.max()) / 400000, 3), 'of train rows')
if args.cnt_drop > 0:
    if 'cnt2' in tr:
        CNT_BLANK['cnt2'] = torch.zeros(tr['cnt2'].shape[1], device=dev)
        P('cnt_drop: cnt2 rows are zeroed')
    for k_ in ('istat', 'hstat'):
        if k_ in tr:
            xs_ = tr[k_][torch.randint(0, tr[k_].shape[0], (400000,))]
            u_, c_ = torch.unique(xs_, dim=0, return_counts=True)
            CNT_BLANK[k_] = u_[c_.argmax()].to(dev)
            P('cnt_drop: blank row of', k_, 'covers', round(float(c_.max()) / 400000, 3), 'of train rows')
ema_sd = {n_: p_.detach().float().clone() for n_, p_ in model.named_parameters()} if args.ema > 0 else None
EMA2 = (0.9999 if args.ema > 0 else 0.0) if args.ema2 < 0 else args.ema2
ema2_sd = {n_: p_.detach().float().clone() for n_, p_ in model.named_parameters()} if EMA2 > 0 else None
step = 0
best = -1
swa_sd = {}
swa_n = 0
model.train()
ema = None
ep = 0
while step < total:
    if ep > 0:
        if args.vsub > 0:
            trv = vsub_make()
        ep_batches = make_batches(trv, all_feeds, True, rng)
    for fb, b in prefetch(trv, ep_batches, True):
        if step >= total:
            break
        if n_ids and args.id_drop > 0:
            b['cidx'] = torch.where(
                torch.rand(b['cidx'].shape, device=dev) < args.id_drop, torch.full_like(b['cidx'], n_ids), b['cidx']
            )
            b['hidx'] = torch.where(
                torch.rand(b['hidx'].shape, device=dev) < args.id_drop, torch.full_like(b['hidx'], n_ids), b['hidx']
            )
        b['domain'] = 0
        if args.hdrop > 0:
            b['hm'] = b['hm'] & (torch.rand(b['hm'].shape, device=dev) >= args.hdrop)
        if args.frec > 0:
            b['fmask'] = (torch.rand(b['cm'].shape, device=dev) < args.frec_p) & b['cm']
        if args.ssl > 0:
            b['hmsk'] = (torch.rand(b['hm'].shape, device=dev) < args.ssl_p) & b['hm']
        if args.cnt_drop > 0:
            cdm_ = (torch.rand(b['cm'].shape, device=dev) < args.cnt_drop)[..., None]
            for k_, bl_ in CNT_BLANK.items():
                b[k_] = torch.where(cdm_, bl_.to(b[k_].dtype)[None, None, :], b[k_])
        if args.blk_drop > 0:
            for k_, bl_ in BLK_BLANK.items():
                if k_ in b:
                    b[k_] = torch.where(
                        (torch.rand(b['cm'].shape, device=dev) < args.blk_drop)[..., None],
                        bl_.to(b[k_].dtype)[None, None, :],
                        b[k_],
                    )
        if args.cdrop > 0:
            dmask = (torch.rand(b['cm'].shape, device=dev) < args.cdrop) & (b['tgt'] == 0) & b['cm']
            b['cm'] = b['cm'] & ~dmask
        if args.fdrop > 0:
            dm = torch.rand(b['cf'].shape[0], 1, 1, device=dev) < args.fdrop
            b['cf'] = torch.where(dm, torch.zeros_like(b['cf']), b['cf'])
        with torch.autocast('cuda', dtype=AMP, enabled=(dev.type == 'cuda')):
            s = model(b).float()
        if args.nuis:
            if args.nuis_pos:
                s = s + model.posb(b['posb']).squeeze(-1)
            if args.nuis_end:
                s = s + model.endb(b['endb']).squeeze(-1)
        tg = b['tgt']
        nc = tg.sum(1)
        ok = nc > 0
        if args.loss in ('softmax', 'mix'):
            sm = s.masked_fill(~(b['cm'] & ~b['xsw']) if (args.xneg > 0 and not args.xneg_click) else ~b['cm'], -1e4)
            lp = torch.log_softmax(sm, 1)
            if args.gce_q > 0:
                # generalized cross-entropy (Zhang & Sabuncu 2018): (1 - p^q)/q per clicked item -> robust to unexplainable clicks
                pq = torch.exp(args.gce_q * lp)
                lf_ = (((1.0 - pq) / args.gce_q) * tg).sum(1)[ok] / nc[ok]
            elif args.distill > 0:
                # distillation: the target mixes the clicks with the teacher's distribution over the feed (the teacher = mean logits of ready nets, in-sample)
                tp_ = torch.softmax(b['tch'].float().masked_fill(~b['cm'], -1e4), 1)
                lf_ = -(lp * ((1 - args.distill) * tg / nc.clamp(min=1)[:, None] + args.distill * tp_)).sum(1)[ok]
            else:
                lf_ = -(lp * tg).sum(1)[ok] / nc[ok]
            if args.top_w > 0:
                # NDCG-like feed weight from the current (detached) rank of the best clicked item
                with torch.no_grad():
                    best = (sm.masked_fill(tg == 0, -1e9)).max(1).values
                    rk_ = (sm > best[:, None]).float().sum(1)
                    wf_ = (1.0 / torch.log2(rk_ + 2.0)) ** args.top_w
                    wf_ = wf_ / wf_[ok].mean().clamp(min=1e-6)
                lf_ = lf_ * wf_[ok]
            # fnorm feed: constant divisor = the feed cap of a batch, so every feed weighs the same (a batch mean weighs a feed of a long-feed batch several times more)
            loss = (
                lf_.mean()
                if args.fnorm == 'mean'
                else (lf_.sum() / float(args.maxb) if args.fnorm == 'feed' else lf_.sum() / 128.0)
            )
            if args.rdrop > 0:
                # R-Drop (Liang et al. 2021): second stochastic pass, CE on it + symmetric KL between the two feed distributions
                with torch.autocast('cuda', dtype=AMP, enabled=(dev.type == 'cuda')):
                    s2 = model(b).float()
                sm2 = s2.masked_fill(~b['cm'], -1e4)
                lp2 = torch.log_softmax(sm2, 1)
                l2_ = -(lp2 * tg).sum(1)[ok] / nc[ok]
                p1 = lp.exp()
                p2 = lp2.exp()
                kl = ((p1 * (lp - lp2)).sum(1) + (p2 * (lp2 - lp)).sum(1)) * 0.5
                loss = 0.5 * (loss + l2_.mean()) + args.rdrop * kl[ok].mean()
        if args.frec > 0:
            with torch.autocast('cuda', dtype=AMP, enabled=(dev.type == 'cuda')):
                fp_ = model.fhead(model.last_feat).float()
            fmk = b['fmask'].float()
            loss = loss + args.frec * (((fp_ - b['cf'].float()) ** 2).sum(-1) * fmk).sum() / fmk.sum().clamp(min=1)
        if args.ssl > 0:
            mk = b['hmsk']
            idx_ = mk.nonzero(as_tuple=False)
            if idx_.shape[0] > 8:
                if idx_.shape[0] > 1536:
                    idx_ = idx_[torch.randperm(idx_.shape[0], device=dev)[:1536]]
                with torch.autocast('cuda', dtype=AMP, enabled=(dev.type == 'cuda')):
                    hrep = model.last_mem[idx_[:, 0], idx_[:, 1] + 1]  # +1: null token at position 0
                    zi = model.ssl_item(hrep).float()
                    zc = model.ssl_cat(hrep).float()
                tgt_e = torch.nn.functional.normalize(b['hemb'][idx_[:, 0], idx_[:, 1]].float(), dim=-1)
                zi = torch.nn.functional.normalize(zi, dim=-1)
                lg_ = zi @ tgt_e.T / 0.07
                same_ = (tgt_e @ tgt_e.T) > 0.9999
                same_ = same_ & ~torch.eye(same_.shape[0], dtype=torch.bool, device=dev)
                lg_ = lg_.masked_fill(same_, -1e4)
                l_item = torch.nn.functional.cross_entropy(lg_, torch.arange(lg_.shape[0], device=dev))
                l_cat = torch.nn.functional.cross_entropy(zc, b['hcat'][idx_[:, 0], idx_[:, 1]])
                loss = loss + args.ssl * (l_item + 0.5 * l_cat)
        if args.popaux > 0:
            hs_ = b['hstat'].float()
            is_ = b['istat'].float()
            tgt_p = torch.stack(
                [hs_[..., 0], hs_[..., 1], is_[..., 0], is_[..., 2]], -1
            )  # log users, log group-1 users, log imp, ctr*40
            wm = ((hs_[..., -1] > 0) | (is_[..., 5] > 0)).float() * b['cm'].float()  # only items with any stats
            pl = ((model.last_pop.float() - tgt_p) ** 2).mean(-1)
            loss = loss + args.popaux * (pl * wm).sum() / wm.sum().clamp(min=1)
        if args.xneg > 0 and args.xneg_w > 0:
            with torch.autocast('cuda', dtype=AMP, enabled=(dev.type == 'cuda')):
                xo = model.xhead(model.last_feat).squeeze(-1).float()
            xsw_ = b['xsw']
            real_ = b['cm'] & ~xsw_
            wx_ = real_.float() * 0.5 / real_.float().sum(1, keepdim=True).clamp(
                min=1
            ) + xsw_.float() * 0.5 / xsw_.float().sum(1, keepdim=True).clamp(min=1)
            loss = (
                loss
                + args.xneg_w
                * (torch.nn.functional.binary_cross_entropy_with_logits(xo, real_.float(), reduction='none') * wx_)
                .sum(1)
                .mean()
            )
        if args.w_within > 0:
            Ms = (b['ccat'][:, :, None] == b['ccat'][:, None, :]) & b['cm'][:, None, :]
            negs = torch.where(Ms, torch.zeros((), device=dev), torch.full((), -1e4, device=dev))
            lzc = torch.logsumexp(s[:, None, :] + negs, -1)
            lw = -((s - lzc) * tg).sum(1)
            loss = loss + args.w_within * (lw[ok] / nc[ok]).mean()
        if args.aux_ord > 0:
            with torch.autocast('cuda', dtype=AMP, enabled=(dev.type == 'cuda')):
                oo = model.ohead(model.last_feat).squeeze(-1).float()
            valid = b['cm'] & ((b['tgt'] == 0) if args.ord_skipclk else b['cm'])
            okf = valid.any(1)
            if args.ord_mode in ('all', 'both'):
                tp = torch.where(valid, -b['rk'].float() / args.ord_tau, torch.full_like(oo, -1e4))
                tp = torch.softmax(tp, 1)
                lo = torch.log_softmax(oo.masked_fill(~valid, -1e4), 1)
                if args.ord_prand:
                    wo_ = (1.0 - b['prand'].float())[okf]
                    loss = loss + args.aux_ord * ((-(tp * lo).sum(1)[okf]) * wo_).sum() / wo_.sum().clamp(min=1e-6)
                else:
                    loss = loss + args.aux_ord * (-(tp * lo).sum(1)[okf]).mean()
            if args.ord_mode in ('cat', 'both'):
                Mc = (b['ccat'][:, :, None] == b['ccat'][:, None, :]) & valid[:, None, :] & valid[:, :, None]
                rkf = b['rk'].float()
                wr = (Mc & (rkf[:, None, :] < rkf[:, :, None])).float().sum(-1)  # within-category rank among valid
                tl = -wr / args.ord_tau
                negm = torch.where(Mc, torch.zeros((), device=dev), torch.full((), -1e4, device=dev))
                lzt = torch.logsumexp(tl[:, None, :] + negm, -1)
                lzo = torch.logsumexp(oo[:, None, :] + negm, -1)
                gsz = Mc.float().sum(-1).clamp(min=1)
                vm_ = valid & (gsz > 1)
                term = torch.where(vm_, torch.exp((tl - lzt).clamp(max=0.0)) * (oo - lzo), torch.zeros((), device=dev))
                ngrp = (valid.float() * (gsz > 1).float() / gsz).sum(1).clamp(min=1)
                loss = loss + args.aux_ord * (-(term.sum(1) / ngrp)[okf]).mean()
        if args.aux_f5 > 0:
            # dense auxiliary target from the train log: will the live score of the item be lower / the same / higher at its next appearance (gap given to the head)
            with torch.autocast('cuda', dtype=AMP, enabled=(dev.type == 'cuda')):
                a5o = model.a5head(torch.cat([model.last_feat, b['a5g'].float()[..., None]], -1)).float()
            a5m = (b['a5c'] > 0) & b['cm']
            if a5m.any():
                loss = loss + args.aux_f5 * torch.nn.functional.cross_entropy(a5o[a5m], b['a5c'][a5m] - 1)
        if args.aux_f3 > 0:
            with torch.autocast('cuda', dtype=AMP, enabled=(dev.type == 'cuda')):
                a7o = model.a7head(torch.cat([model.last_feat, b['a7g'].float()[..., None]], -1)).float()
            a7m = (b['a7c'] > 0) & b['cm']
            if a7m.any():
                loss = loss + args.aux_f3 * torch.nn.functional.cross_entropy(a7o[a7m], b['a7c'][a7m] - 1)
        if args.aux_du > 0:
            with torch.autocast('cuda', dtype=AMP, enabled=(dev.type == 'cuda')):
                a9o = model.a9head(model.last_feat).squeeze(-1).float()
            a9w_ = b['a9w'].float() * b['cm'].float()
            loss = loss + args.aux_du * (((a9o - b['a9y'].float()) ** 2) * a9w_).sum() / a9w_.sum().clamp(min=1)
        if args.aux_ctr > 0:
            with torch.autocast('cuda', dtype=AMP, enabled=(dev.type == 'cuda')):
                a6o = model.a6head(model.last_feat).squeeze(-1).float()
            a6w_ = b['a6w'].float() * b['cm'].float()
            loss = loss + args.aux_ctr * (
                torch.nn.functional.binary_cross_entropy_with_logits(a6o, b['a6y'].float(), reduction='none') * a6w_
            ).sum() / a6w_.sum().clamp(min=1)
        if args.aux_pos > 0:
            rp = tr['relpos'][b['ci'].to(tr['relpos'].device)].to(dev).float()
            with torch.autocast('cuda', dtype=AMP, enabled=(dev.type == 'cuda')):
                pr = model.aux_head(model.last_z).squeeze(-1).float()
            cmf_ = b['cm'].float()
            loss = loss + args.aux_pos * (((pr - rp) ** 2) * cmf_).sum() / cmf_.sum()
        if args.loss in ('bce', 'mix'):
            cmf = b['cm'].float()
            lb = (torch.nn.functional.binary_cross_entropy_with_logits(s, tg, reduction='none') * cmf).sum() / cmf.sum()
            loss = lb * 20.0 if args.loss == 'bce' else loss + 20.0 * lb
        opt.zero_grad(set_to_none=True)
        if opt2 is not None:
            opt2.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        if opt2 is not None:
            scaler.unscale_(opt2)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        if opt2 is not None:
            scaler.step(opt2)
            sched2.step()
        scaler.update()
        sched.step()
        step += 1
        if ema_sd is not None:
            de_ = min(args.ema, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for n_, p_ in model.named_parameters():
                    ema_sd[n_].mul_(de_).add_(p_.detach().float(), alpha=1.0 - de_)
        if ema2_sd is not None:
            de2_ = min(EMA2, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for n_, p_ in model.named_parameters():
                    ema2_sd[n_].mul_(de2_).add_(p_.detach().float(), alpha=1.0 - de2_)
        if POOL is not None and rng.random() < args.aux_pool:
            gp_, pcls, pgap, pit = POOL[int(rng.random() < POOL_PT)]
            bp = gather(gp_, next(pit), False)
            bp['fx'] = bp['fx'].clone()
            bp['fx'][..., 9] = 0
            bp['fx'][..., 11] = -1  # the answer must not sit on the input
            pc_ = pcls[bp['ci']]
            pg_ = pgap[bp['ci']]
            with torch.autocast('cuda', dtype=AMP, enabled=(dev.type == 'cuda')):
                model(bp)
                a5p = model.a5head(torch.cat([model.last_feat, pg_.float()[..., None]], -1)).float()
            mp_ = (pc_ > 0) & bp['cm']
            if mp_.any():
                lossp = args.aux_pool_w * torch.nn.functional.cross_entropy(a5p[mp_], pc_[mp_] - 1)
                opt.zero_grad(set_to_none=True)
                scaler.scale(lossp).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
        if args.joint_fold >= 0 and rng.random() < args.joint_p:
            fbv = next(jit)
            bv = gather(va, fbv, False)
            bv['domain'] = 1
            tgv = va_t[bv['ci'].to(va_t.device)].float().to(dev) * bv['cm'].float()
            with torch.autocast('cuda', dtype=AMP, enabled=(dev.type == 'cuda')):
                sv_ = model(bv).float()
            sv_ = sv_.masked_fill(~bv['cm'], -1e4)
            lpv = torch.log_softmax(sv_, 1)
            ncv = tgv.sum(1)
            okv = ncv > 0
            lossv = args.joint_w * (-(lpv * tgv).sum(1)[okv] / ncv[okv]).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(lossv).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        ema = loss.item() if ema is None else 0.99 * ema + 0.01 * loss.item()
        if args.swa > 0 and step >= args.swa * total and step % 500 == 0:
            with torch.no_grad():
                for n_, p_ in model.state_dict().items():
                    if p_.dtype.is_floating_point:
                        swa_sd[n_] = swa_sd.get(n_, 0) + p_.detach().float().clone()
            swa_n += 1
        if step % 200 == 0:
            P(
                f'step {step}/{total} loss {ema:.4f} lr {sched.get_last_lr()[0]:.2e} t={time.time() - t0:.0f}s mem {torch.cuda.max_memory_allocated() // 2**20 if dev.type == "cuda" else 0}MiB'
            )
        if step % args.eval_every == 0:
            sv, sc = evaluate(f's{step}')
            torch.save(model.state_dict(), f'{OUT}/model.pt')
            np.save(f'{OUT}/val_last.npy', sv.astype(np.float32))
            np.save(f'{OUT}/test_last.npy', predict(te, tb).astype(np.float32))
            json.dump(dict(step=step, val=sc), open(f'{OUT}/last.json', 'w'))
    ep += 1
if args.swa > 0 and swa_n > 0:
    with torch.no_grad():
        for n_, p_ in model.state_dict().items():
            if n_ in swa_sd:
                p_.copy_(swa_sd[n_] / swa_n)
    P('swa: averaged', swa_n, 'snapshots')
sv, sc = evaluate('final')
st = predict(te, tb)
np.save(f'{OUT}/val.npy', sv.astype(np.float32))
np.save(f'{OUT}/test.npy', st.astype(np.float32))
torch.save(model.state_dict(), f'{OUT}/model.pt')
json.dump(dict(args=vars(args), val=sc, steps=step, n_ids=n_ids), open(f'{OUT}/meta.json', 'w'))
if ema_sd is not None:
    with torch.no_grad():
        for n_, p_ in model.named_parameters():
            p_.copy_(ema_sd[n_].to(p_.dtype))
    sve, sce = evaluate('ema')
    np.save(f'{OUT}/val_ema.npy', sve.astype(np.float32))
    np.save(f'{OUT}/test_ema.npy', predict(te, tb).astype(np.float32))
    torch.save(model.state_dict(), f'{OUT}/model_ema.pt')
if ema2_sd is not None:
    with torch.no_grad():
        for n_, p_ in model.named_parameters():
            p_.copy_(ema2_sd[n_].to(p_.dtype))
    sve2, sce2 = evaluate('ema2')
    np.save(f'{OUT}/val_ema2.npy', sve2.astype(np.float32))
    np.save(f'{OUT}/test_ema2.npy', predict(te, tb).astype(np.float32))
P('done', round(time.time() - t0, 1))
