#!/bin/bash
# Fresh pod: restore code, checkpoints, competition data, packed arrays and item stats; log to ~/restore_t4.log.
set -e
LOG=~/restore_t4.log; S=${SHARED:-$HOME/shared}/kirill
echo "$(date +%T) start" >> $LOG
mkdir -p ~/avito_claude/runs ~/avito_claude/logs ~/avito_claude/ext ~/avito_claude/submissions ~/avito_jupyter_bundle/work/data
cp -an $S/avito_claude_2026-11-02/ext/. ~/avito_claude/ext/
cp -an $S/avito_claude_h100/runs/. ~/avito_claude/runs/
# fresher weights saved right before the server switch take priority
for r in $(ls $S/avito_claude_h100/runs_latest 2>/dev/null); do cp $S/avito_claude_h100/runs_latest/$r/model.pt ~/avito_claude/runs/$r/model.pt; done
echo "$(date +%T) runs and ext restored" >> $LOG
SRC=$S/avito_competition_data/competition; DST=~/avito_jupyter_bundle/work/data/competition
( mkdir -p ~/dl && cd ~/dl && /opt/conda/bin/python ~/avito_claude/download_data_codex.py --root . --train-shards 1 --workers 24 > ~/dl/download.log 2>&1; echo "$(date +%T) zip fetch rc=$?" >> $LOG ) &
cd $SRC
find . -type f ! -path './train/item_embeddings/data.memmap' | xargs -P 16 -I{} bash -c 'mkdir -p "$(dirname "'$DST'/{}")" && [ -f "'$DST'/{}" ] || cp "{}" "'$DST'/{}"'
echo "$(date +%T) shared data copied" >> $LOG
wait
mkdir -p $DST/train/item_embeddings
[ "$(stat -c %s $DST/train/item_embeddings/data.memmap 2>/dev/null)" = "10439416832" ] || cp ~/dl/competition/train/item_embeddings/data.memmap $DST/train/item_embeddings/data.memmap
[ "$(stat -c %s $DST/train/item_embeddings/data.memmap)" = "10439416832" ] || { echo "embeddings size mismatch" >> $LOG; exit 1; }
cd ~/avito_claude && /opt/conda/bin/python pack.py val,test,train 12 >> $LOG 2>&1
/opt/conda/bin/python - <<'PY' >> $LOG 2>&1
import glob, numpy as np, os, time
S = os.path.expanduser("${SHARED:-$HOME/shared}/kirill/avito_claude_h100/stats")
for split in ["val", "test", "train"]:
    n = len(np.load(f"work/tmp/avito_claude/packed/{split}/c_item.npy", mmap_mode="r"))
    for name in ["c_stats", "c_vstats"]:
        for attempt in range(10):  # the shared mount can list an empty directory right after the pod starts
            os.listdir(S)
            parts = sorted(glob.glob(f"{S}/{split}_{name}_part*.npy"))
            if parts:
                break
            time.sleep(30)
        assert parts, (split, name, "no stats parts on shared")
        heads = [np.load(p, mmap_mode="r") for p in parts]
        assert sum(len(h) for h in heads) == n, (split, name, [len(h) for h in heads], n)
        out = np.lib.format.open_memmap(f"work/tmp/avito_claude/packed/{split}/{name}.npy", mode="w+",
                                        dtype=heads[0].dtype, shape=(n,) + heads[0].shape[1:])
        o = 0
        for h in heads:
            out[o:o + len(h)] = h; o += len(h)
        out.flush(); del out
        print(split, name, (n,) + heads[0].shape[1:], flush=True)
PY
[ -f ~/avito_claude/stats_lag/train_c_stats_lag.npy ] && cp ~/avito_claude/stats_lag/train_c_stats_lag.npy work/tmp/avito_claude/packed/train/c_stats_lag.npy
touch work/tmp/avito_claude/RESTORED
echo "$(date +%T) RESTORED" >> $LOG
