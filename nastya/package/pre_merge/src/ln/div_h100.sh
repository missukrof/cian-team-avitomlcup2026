#!/usr/bin/env bash
set -u
A=${DIV_A:-${WORK_ROOT:-.}/alt_2026-11-27}
OLD=$A/run_ln; RUN=$A/run_div; CODE=${DIV_CODE:-$A/code4}; JUDGE=$A/judge
PY=${DIV_PY:-${PY_TORCH:-python3}}
COMMON=(--store "$A/store" --data "${DIV_DATA:-${AVITO_RAW:-data/competition}}" --assets "$A/work/ln_assets" --device "${DIV_DEVICE:-cuda}")
EXTRA=${DIV_EXTRA:-}
REFPOOL=("$OLD/t1" "$OLD/t2" "$OLD/t3" "$OLD/s1")
mkdir -p "$RUN" "$A/work/tmp"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TMPDIR=$A/work/tmp
LOG=$RUN/queue.log
say() { echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }
free_gb() { df -Pm "$A" | awk 'NR==2{print int($4 / 1024)}'; }
guard() {
  [ -f "$RUN/STOP" ] && { say "STOP file found - the queue ends"; exit 0; }
  [ "$(free_gb)" -ge 3 ] || { say "QUEUE STOPPED: only $(free_gb) GB free on the disk"; exit 3; }
}
ln_py() { local code=$1; shift; PYTHONPATH=$code "$PY" -m ln.train "$@"; }
judge() {
  local name=$1; shift
  [ -d "$JUDGE/re" ] || { say "judge $name skipped: no judge kit in $JUDGE"; return 0; }
  ( cd "$JUDGE" && ALT_H=$JUDGE/H/ POLARS_MAX_THREADS=6 nice -n 10 "$PY" -I re/r53_member.py "$name" "$RUN/results.tsv" "$@" --ref "${REFPOOL[@]}" > "$RUN/judge_$name.log" 2>&1 \
      && say "judge $name: $(grep -h 'single\|corr with\|HONEST' "$RUN/judge_$name.log" | tr '\n' ' ' | cut -c1-600)" || say "judge $name FAILED: $(tail -2 "$RUN/judge_$name.log" | tr '\n' ' ')" ) &
}
member() {
  local name=$1 dir=$2 code=$3 fitf=$4 scoref=$5
  guard
  if [ ! -f "$dir/DONE" ]; then
    say "$name: training start / resume: $fitf"
    ln_py "$code" fit "${COMMON[@]}" --out "$dir" $fitf $EXTRA >> "$RUN/train_$name.log" 2>&1 || { say "$name: training FAILED: $(tail -2 "$RUN/train_$name.log" | tr '\n' ' ' | cut -c1-400)"; return 1; }
    [ -f "$dir/DONE" ] || { say "$name: ended without the DONE marker"; return 1; }
  fi
  if [ ! -f "$dir/scores.json" ]; then
    ln_py "$code" score "${COMMON[@]}" --out "$dir" $scoref >> "$RUN/train_$name.log" 2>&1 || { say "$name: scoring FAILED: $(tail -2 "$RUN/train_$name.log" | tr '\n' ' ' | cut -c1-400)"; return 1; }
  fi
  say "$name: $(tr -d '\n' < "$dir/scores.json") | $(grep -h 'steps/s' "$dir/log.txt" | tail -1 | grep -o '[0-9.]* steps/s') | GUARD: $(grep -ch GUARD "$dir/log.txt")"
  [ -f "$RUN/judge_$name.log" ] || judge "$name" "$dir"
  return 0
}
div() { member "$1" "$RUN/$1" "$CODE" "$2" "${3:-}"; }

say "queue launched: code $(cd "$CODE" && find ln -name '*.py' | sort | xargs sha256sum | sha256sum | cut -c1-12); waiting for the card (chain7 of the sibling session: s2 -> d1 -> s3)"
busy() { pgrep -f "side[0-9a-z_]*chain|colab_ln.sh|ln.train (fit|score|ft)" > /dev/null; }
while busy; do sleep 120; [ -f "$RUN/STOP" ] && { say "STOP file found while waiting"; exit 0; }; done
sleep 90; busy && { say "the card was taken again right after it got free - not starting; re-run the script"; exit 4; }
say "queue start: GPU $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader 2> /dev/null | head -1); disk $(free_gb) GB free"
if [ ! -f "$RUN/tests_ok" ] && [ -z "${DIV_SKIP_TESTS:-}" ]; then
  ( cd "$CODE" && "$PY" -m pytest -q -p no:cacheprovider --basetemp "$A/work${TMP_ROOT:-tmp}/pytest_div" ln/tests ) > "$RUN/tests.log" 2>&1 || { say "QUEUE NOT STARTED: tests failed: $(tail -3 "$RUN/tests.log" | tr '\n' ' ')"; exit 5; }
  say "tests: $(tail -1 "$RUN/tests.log")"; touch "$RUN/tests_ok"
fi


div r1 "--seed 975 --only-pool --pool-p 0.5 --pool-min-m 20 --holdout 8000 --epochs 30 --cool-dose 0 --eval-every 1000 --ckpt-every 1000"

div h0 "--seed 970 --user-fold 2:0:in --epochs 10" "--dump-train"
div h1 "--seed 971 --user-fold 2:1:in --epochs 10" "--dump-train"
REF=$RUN/ref_oof.npy
if [ -s "$RUN/h0/train_scores.npy" ] && [ -s "$RUN/h1/train_scores.npy" ]; then
  [ -f "$RUN/judge_bag2.log" ] || judge bag2 "$RUN/h0" "$RUN/h1"
  if [ ! -s "$REF" ]; then
    PYTHONPATH=$CODE "$PY" -m ln.train teacher --members "$RUN/h0,$RUN/h1" --oof 2:in --store "$A/store" ${DIV_TAGS:+--tags $DIV_TAGS} --out "$RUN/ref_oof.tmp.npy" >> "$LOG" 2>&1 && mv "$RUN/ref_oof.tmp.npy" "$REF" || say "out-of-fold reference FAILED"
  fi
  [ -s "$REF" ] && [ ! -s "$RUN/w_boost.npz" ] && { PYTHONPATH=$CODE "$PY" -m ln.mkweights boost --store "$A/store" ${DIV_TAGS:+--tags $DIV_TAGS} --ref "$REF" --out "$RUN/w_boost.npz" >> "$LOG" 2>&1 || say "boost weights FAILED"; }
fi

if [ -s "$REF" ]; then
  div ncl1 "--seed 976 --epochs 10 --ncl 10 --ncl-floor 0.80 --ref $REF" "--dump-train"
fi
div aug1 "--seed 979 --epochs 10 --age-aug --cand-drop 0.3 --hist-cut 0.3 ${DIV_COLD:-}" "--dump-train"
if [ -s "$REF" ]; then
  div bst1 "--seed 977 --epochs 10 --boost 1.0 --boost-own 0.5 --ref $REF"
fi
div nh1 "--seed 983 --epochs 6 --no-hist"
div rec1 "--seed 981 --epochs 10 --fit-days 8:14"
div long1 "--seed 982 --epochs 10 --fit-m 100:100000 --lam-w 0.5"
div lam1 "--seed 980 --epochs 10 --lam-w 0.5" "--dump-train"
[ -s "$RUN/w_boost.npz" ] && div wb1 "--seed 978 --epochs 10 --feed-w $RUN/w_boost.npz" "--dump-train"
div n1 "--seed 955 --epochs 10 --no-expo" "--dump-train"
div chr1 "--seed 984 --epochs 10 --chrono --cool-recent 4" "--dump-train"

T2=$RUN/teacher_wide.npy; TM=()
for m in "$OLD/t1" "$OLD/t2" "$OLD/t3" "$OLD/d1" "$RUN/aug1" "$RUN/lam1" "$RUN/wb1" "$RUN/n1" "$RUN/chr1" "$RUN/ncl1"; do [ -s "$m/train_scores.npy" ] && TM+=("$m"); done
if [ "${#TM[@]}" -ge 6 ]; then
  if [ ! -s "$T2" ]; then
    PYTHONPATH=$CODE "$PY" -m ln.train teacher --members "$(IFS=,; echo "${TM[*]}")" --out "$RUN/teacher_wide.tmp.npy" >> "$LOG" 2>&1 && mv "$RUN/teacher_wide.tmp.npy" "$T2" && say "wide teacher: mean of ${#TM[@]} members: ${TM[*]##*/}"
  fi
  [ -s "$T2" ] && div sw1 "--seed 964 --epochs 10 --teacher $T2 --kd 0.5"
else
  say "wide teacher skipped: only ${#TM[@]} members with train scores"
fi
[ -f "$OLD/t4c/ckpt.pt" ] && [ -f "$A/side2_h100.sh" ] && { guard; say "t4c: resume through side2_h100.sh"; bash "$A/side2_h100.sh" t4c >> "$RUN/train_t4c.log" 2>&1 || say "t4c FAILED"; }
wait
say "DIV QUEUE DONE; results: $RUN/results.tsv"
