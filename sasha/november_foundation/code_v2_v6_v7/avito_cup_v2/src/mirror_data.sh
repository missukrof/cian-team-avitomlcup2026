#!/bin/bash
# mirror built arrays to the share in <=1GB parts with md5 verification (GeeseFS loses data on big files)
SRC=./tmp/cup2/data; DST=$SASHA_STORE/avito_cup_v2/data
for p in val test train; do
  mkdir -p $DST/$p
  for f in $SRC/$p/*.npy; do
    b=$(basename $f)
    split -b 1000M -d -a 2 $f ./tmp/cup2/split_$b.part.
    for q in ./tmp/cup2/split_$b.part.*; do
      qb=$(basename $q); qb=${qb#split_}
      for try in 1 2 3; do
        cp $q $DST/$p/$qb
        a=$(md5sum < $q | cut -d' ' -f1); c=$(md5sum < $DST/$p/$qb | cut -d' ' -f1)
        if [ "$a" = "$c" ]; then echo "$a  $p/$qb" >> $DST/MD5.txt; break; else echo "MISMATCH $p/$qb try $try"; fi
      done
      rm -f $q
    done
  done
done
echo MIRROR_DONE
