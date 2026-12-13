# Teacher for distillation: mean over nets of the raw train scores centred within the feed (logits are averaged, not probabilities; softmax is shift-invariant).
# The teacher is in-sample (the nets were trained on these feeds).
# Usage: python mk_teacher.py <out.npy> <dump_dir1> <dump_dir2> ...        (each dir holds train_score.npy from nn_v7b.py --dump_train)
import numpy as np, sys, os, time

t0 = time.time()
out = sys.argv[1]
dirs = sys.argv[2:]
off = np.load(os.environ.get('CUP7_DATA', './shm/cup7/data_hA') + '/train/c_off.npy')
L = np.diff(off)
F = len(L)
N = int(off[-1])
acc = np.zeros(N, np.float32)
for d in dirs:
    s = np.load(f'{d}/train_score.npy', mmap_mode='r')
    assert len(s) == N
    for a in range(0, F, 200000):
        b = min(a + 200000, F)
        r0, r1 = int(off[a]), int(off[b])
        x = np.asarray(s[r0:r1]).astype(np.float64)
        fi = np.repeat(np.arange(b - a), L[a:b])
        acc[r0:r1] += (x - (np.bincount(fi, weights=x, minlength=b - a) / np.maximum(L[a:b], 1))[fi]).astype(np.float32)
    print(os.path.basename(d.rstrip('/')), 'added', round(time.time() - t0, 1), flush=True)
acc /= len(dirs)
os.makedirs(os.path.dirname(out), exist_ok=True)
np.save(out, acc.astype(np.float16))
x = acc[: int(off[200000])].astype(np.float64)
fi = np.repeat(np.arange(200000), L[:200000])
e = np.exp(x - x.max())
p = np.exp(x) / np.bincount(fi, weights=np.exp(x), minlength=200000)[fi]
ent = -np.bincount(fi, weights=p * np.log(p + 1e-12), minlength=200000)
print(
    f'teacher of {len(dirs)} nets saved to {out}; std of the centred logits {float(acc[::97].std()):.3f}; mean entropy of the teacher softmax {ent.mean():.3f} nats (uniform would be {np.log(np.maximum(L[:200000], 1)).mean():.3f})',
    round(time.time() - t0, 1),
)
