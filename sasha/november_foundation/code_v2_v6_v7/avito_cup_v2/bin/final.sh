#!/bin/bash
# usage: bin/final.sh <out_name> <run1> <run2> ...   blend on kek (zero-shot preds, greedy selection), write submission, mirror to share + Mac
cd "$(dirname "$0")/.."
name=$1; shift
bin/kek "cd ./cup2 && ./cup2/venv/bin/python blend.py --runs $* --zs --caruana --out ./tmp/cup2/sub/$name.parquet --val_out ./tmp/cup2/sub/$name.val.parquet 2>&1 < /dev/null | tail -30 && cp ./tmp/cup2/sub/$name.* $SASHA_STORE/avito_cup_v2/submissions/ && md5sum ./tmp/cup2/sub/$name.parquet $SASHA_STORE/avito_cup_v2/submissions/$name.parquet ./tmp/cup2/sub/$name.val.parquet" || exit 1
bin/kek "cat ./tmp/cup2/sub/$name.parquet" > submissions/$name.parquet
bin/kek "cat ./tmp/cup2/sub/$name.parquet.json" > submissions/$name.parquet.json
bin/kek "cat ./tmp/cup2/sub/$name.val.parquet" > submissions/$name.val.parquet
md5 submissions/$name.parquet submissions/$name.val.parquet
