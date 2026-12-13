cd work/fresh2_1117
C="--epochs 1 --max_feeds 1200000 --train_eval 200000 --d 256 --nc 3 --hmax 128 --budget 60000 --bmax 512 --lr 1e-3 --eta 0.3 --pos_w 3 --kappa 1 --lam 0.25 --cf --xfr f5w --emb_cpu --workers 4 --eval_every 1000"
for s in 1 2; do
  python src/nn2.py --name a_base_s$s --seed $s --xf covis2,ist2 $C > logs/a_base_s$s.log 2>&1 &
  python src/nn2.py --name a_cd03_s$s --seed $s --xf covis2,ist2 --colddrop 0.3 $C > logs/a_cd03_s$s.log 2>&1 &
  python src/nn2.py --name a_cd05_s$s --seed $s --xf covis2,ist2 --colddrop 0.5 $C > logs/a_cd05_s$s.log 2>&1 &
  wait
done
echo chain_a done
