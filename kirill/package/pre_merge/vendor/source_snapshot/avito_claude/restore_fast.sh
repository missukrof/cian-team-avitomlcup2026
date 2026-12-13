#!/bin/bash
# Parallel restore: copy missing/short files from the shared copy with 16 workers, fetch train embeddings from the public zip.
SRC=${SHARED:-$HOME/shared}/kirill/avito_competition_data/competition
DST=~/avito_jupyter_bundle/work/data/competition
LOG=~/restore.log
echo "$(date +%T) fast restore start" >> $LOG
( mkdir -p ~/dl && cd ~/dl && /opt/conda/bin/python ~/avito_claude/download_data_codex.py --root . --train-shards 1 --workers 24 > ~/dl/download.log 2>&1; echo "$(date +%T) public zip fetch rc=$?" >> $LOG ) &
cd $SRC
find . -type f ! -path './train/item_embeddings/data.memmap' -printf '%s %p\n' | while read size path; do
  d="$DST/${path#./}"
  if [ ! -f "$d" ] || [ "$(stat -c %s "$d")" != "$size" ]; then echo "$path"; fi
done > ~/to_copy.txt
echo "$(date +%T) files to copy: $(wc -l < ~/to_copy.txt)" >> $LOG
xargs -a ~/to_copy.txt -P 16 -I{} bash -c 'mkdir -p "$(dirname "'$DST'/{}")" && cp "{}" "'$DST'/{}"'
echo "$(date +%T) shared copy done" >> $LOG
wait
mkdir -p $DST/train/item_embeddings
cp ~/dl/competition/train/item_embeddings/data.memmap $DST/train/item_embeddings/data.memmap
echo "$(date +%T) embeddings in place $(stat -c %s $DST/train/item_embeddings/data.memmap)" >> $LOG
cd ~/avito_claude && /opt/conda/bin/python pack.py val,test,train 16 >> $LOG 2>&1
echo "$(date +%T) packed" >> $LOG
