#!/usr/bin/env bash
set -uo pipefail
cd ${WORK_ROOT:-.}
PY="${PY:-python3}"
O=r6_prelim_work/run_gbv/out; mkdir -p $O
( cd ${MAIN_DATA_ROOT:-.} && unset HTTPS_PROXY HTTP_PROXY https_proxy http_proxy && tools/rclone cat gdrive:avito_s10_v2/slot_gbv_results.tar ) | tar -xf - -C $O || { echo "slot empty or rclone failed"; exit 1; }
VARS=$(ls $O/result_gbv_*.json 2> /dev/null | sed 's/.*result_gbv_\(.*\)\.json/\1/' | tr '\n' ' ')
echo "variants: $VARS"
$PY -I - $O $VARS <<'PYEOF'
import json, sys
from pathlib import Path
import numpy as np, polars as pl
O = Path(sys.argv[1]); V = sys.argv[2:]
ref = pl.read_parquet("r6_prelim_work/run_gbdt_300k_s82/out/gbdt_300k_s82_val_k7.parquet")
fid = ref["feed_id"].to_numpy(); cut = np.flatnonzero(np.r_[True, fid[1:] != fid[:-1]]); n = np.diff(np.r_[cut, len(fid)]); code = np.repeat(np.arange(len(cut)), n)
def rk(x):
    o = np.lexsort((x, code)); r = np.empty(len(x)); r[o] = np.arange(len(x)) - np.repeat(cut, n); return r
def z(x):
    mu = np.add.reduceat(x, cut) / n; sd = np.sqrt(np.maximum(np.add.reduceat(x * x, cut) / n - mu * mu, 1e-12)); return (x - np.repeat(mu, n)) / np.repeat(sd, n)
def spear(a, b):
    ra, rb = z(rk(a)), z(rk(b)); return float(np.mean(np.add.reduceat(ra * rb, cut) / n))
cols = {"s82": ref["score"].to_numpy().astype(np.float64)}
for v in V:
    d = pl.read_parquet(O / f"gbv_{v}_val_k7.parquet")
    assert np.array_equal(d["feed_id"].to_numpy(), fid) and np.array_equal(d["item_id"].to_numpy(), ref["item_id"].to_numpy()), f"{v}: row keys differ from gbdt_300k_s82"
    cols[v] = d["score"].to_numpy().astype(np.float64)
    m = json.loads((O / f"result_gbv_{v}.json").read_text())
    print(f"{v:4s} val {m['metrics']['val']:.5f} k4 {m['metrics']['val_k4']:.5f} k7 {m['metrics']['val_k7']:.5f} best {m['best']} | Spearman in feed with s82 {spear(cols[v], cols['s82']):.3f}")
seeds = [v for v in V if v in ("x83", "x84")]
if seeds:
    for suf in ("val", "val_k4", "val_k7", "test"):
        base = pl.read_parquet(f"r6_prelim_work/run_gbdt_300k_s82/out/gbdt_300k_s82_{suf}.parquet")
        f2 = base["feed_id"].to_numpy(); c2 = np.flatnonzero(np.r_[True, f2[1:] != f2[:-1]]); n2 = np.diff(np.r_[c2, len(f2)])
        def z2(x):
            mu = np.add.reduceat(x, c2) / n2; sd = np.sqrt(np.maximum(np.add.reduceat(x * x, c2) / n2 - mu * mu, 1e-12)); return (x - np.repeat(mu, n2)) / np.repeat(sd, n2)
        s = z2(base["score"].to_numpy().astype(np.float64))
        for v in seeds:
            d = pl.read_parquet(O / f"gbv_{v}_{suf}.parquet")
            assert np.array_equal(d["feed_id"].to_numpy(), f2)
            s = s + z2(d["score"].to_numpy().astype(np.float64))
        base.with_columns(pl.Series("score", (s / (1 + len(seeds))).astype(np.float32))).write_parquet(O / f"gbv_bag_{suf}.parquet")
    print("bag of s82 +", seeds, "written as gbv_bag")
PYEOF
run() { tag=$1; shift; $PY -I re/r90_forms.py --variants "" --tag $tag "$@" > re/r90_$tag.log 2>&1; echo "$tag $(tail -1 re/r90_$tag.log | cut -c1-200)"; }
SPECS=""; ALL=()
for v in $VARS; do run m_g$v --extra g$v=$O/gbv_$v; SPECS="$SPECS,m_g$v/E"; ALL+=(--extra g$v=$O/gbv_$v); done
if [ ${#ALL[@]} -gt 2 ]; then run m_gall "${ALL[@]}"; SPECS="$SPECS,m_gall/E,E+m_gall/E"; fi
if [ -f $O/gbv_bag_val.parquet ]; then run m_gbag --extra gbag=$O/gbv_bag; SPECS="$SPECS,m_gbag/E"; fi
$PY -I re/r91_honest.py --tag forms1 --specs "${SPECS#,}" 2>&1 | tee re/r95_gbv_honest.log | tail -30
