#!/usr/bin/env bash

setup_colab_venv() {
  local venv_dir="$1"; shift
  local extra_pkgs=("$@")
  PY="$venv_dir/bin/python"
  if [ ! -x "$PY" ]; then
    local cc
    cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 || echo "8.0")
    local major=${cc%%.*}
    if [ "${major:-8}" -ge 10 ]; then
      local torch_pin="torch==2.7.1" idx="https://download.pytorch.org/whl/cu128"
    else
      local torch_pin="torch==2.6.0" idx="https://download.pytorch.org/whl/cu124"
    fi
    say "Creating venv ($torch_pin from $idx, GPU cc=$cc)"
    command -v uv >/dev/null || pip -q install uv
    uv venv -q --python 3.12 "$venv_dir"
    uv pip install -q --python "$PY" "$torch_pin" --index-url "$idx"
    uv pip install -q --python "$PY" numpy==1.26.4 polars==1.14.0 pytest "${extra_pkgs[@]}"
  fi
  export PY
}

setup_colab_data_and_store() {
  local drive_dir="$1" local_dir="$2" kit_dir="$3" need_hitem="${4:-1}" need_dom="${5:-1}"
  DATA="$local_dir/competition"
  STORE="$local_dir/store"
  mkdir -p "$DATA" "$STORE"

  for s in train val test; do
    if [ ! -s "$DATA/$s/item_embeddings/data.memmap" ]; then
      say "Copying $s item_embeddings from Drive..."
      mkdir -p "$DATA/$s"
      cp -r "$drive_dir/competition/$s/item_embeddings" "$DATA/$s/" || { say "STOP: missing $drive_dir/competition/$s/item_embeddings"; exit 2; }
    fi
    if [ "$need_hitem" = "1" ] && [ ! -f "$STORE/$s/hitem.npy" ] && [ ! -f "$DATA/$s/.impressions_done" ]; then
      if [ -d "$drive_dir/competition/$s/impressions" ]; then
        say "Copying $s impressions from Drive (needed to build hitem.npy)..."
        cp -r "$drive_dir/competition/$s/impressions" "$DATA/$s/" && touch "$DATA/$s/.impressions_done"
      fi
    fi
  done

  if [ ! -f "$STORE/.agepop_done" ]; then
    [ -f "$drive_dir/s10_store.tar" ] || { say "STOP: missing $drive_dir/s10_store.tar"; exit 2; }
    say "Extracting s10_store.tar into $local_dir..."
    tar -xf "$drive_dir/s10_store.tar" -C "$local_dir"
  fi

  export PYTHONPATH="$kit_dir" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

  if [ "$need_dom" = "1" ] && [ -f "$kit_dir/train_dom.parquet" ]; then
    say "Ensuring dom_e11.npy / order_w_e11.npy / hold_e11.npy exist in train stores..."
    "$PY" -m recipes_0400.common.prepare_dom --store "$STORE" --dom-table "$kit_dir/train_dom.parquet" 2>&1 | tee -a "$LOG"
  fi

  if [ "$need_hitem" = "1" ] && [ ! -f "$STORE/test/hitem.npy" ]; then
    say "Building hitem.npy across all stores..."
    "$PY" "$kit_dir/ln/build_hitem.py" --store "$STORE" --data "$DATA" \
      --tags "train_0_32,train_32_64,train_64_96,train_96_128,train_128_160,train_160_192,train_192_224,train_224_256,train_256_288,train_288_320,train_320_352,train_352_384,train_384_416,train_416_448,train_448_480,train_480_512,val,test" \
      2>&1 | tee -a "$LOG"
  fi

  export DATA STORE
}
