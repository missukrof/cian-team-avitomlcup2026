#!/bin/bash
# Сборка B5 (final_B4_CV05_f5_leak_link20.parquet, md5 b7a0be8fe51dcaf47c0f173749a07c86, public 0,3889050748) только из FREEZE_1112:
# код — code/kek_code.tar.gz (avito_cup/cup, build_x2_file e50ba184), входы — b5_inputs/, сырые данные — data/competition (только impressions и sample_submission).
# Проверено 12.11 на kek: md5 итога = b7a0be8f. Нужны python с polars 1.14 / numpy 2.2 (в cup — .venv и venv114 на kek; leak_*.py вызываются через $HOME/venv114/bin/python).
#   bash repro_b5.sh ./tmp/akr_repro [путь_к_python]
set -eu
SH=${SHARE:-$SASHA_STORE/avito_cup}; F=$SH/FREEZE_1112; T=${1:-./tmp/akr_repro}; PY=${2:-$PY}
rm -rf $T; mkdir -p $T/avito_cup/submissions $T/avito_cup/out; cd $T
tar xzf $F/code/kek_code.tar.gz avito_cup/cup
[ -e $T/venv114 ] || ln -s ${VENV114:-./venv114} $T/venv114
ln -s $(dirname $(dirname $SH)) $T/shared 2>/dev/null || true   # leak_*.py читают $HOME/shared/sasha/avito_cup/data/competition
cd $T/avito_cup
ln -s $F/b5_inputs/runs runs; ln -s $F/b5_inputs/lgb_oof lgb_oof; ln -s $SH/data data
for d in valfinal f5fut m1 leakbase akr_a2 train_items.parquet; do ln -s $F/b5_inputs/out/$d out/$d; done
ln -s $F/b5_inputs/submissions/final_dC_wide_x2m3_f5_m1k01_leak_link20.parquet submissions/
HOME=$T $PY cup/build_x2_file.py --name B5REPRO --g 0.0800:lgb --g 0.1600:aF@x2trt2 --g 0.5600:sF@x2trt2 --g 0.20:B_U1__x2trt2n0+U1_e6s0__x2trt2n0 \
  --m1k 0.1 --f5-k 0 --cold-hist 0.3 --covis-lift 0.5 --covis-test $F/b5_inputs/covis/covis_test_w10_h256.parquet
md5sum submissions/final_B5REPRO_f5_leak_link20.parquet   # ожидание b7a0be8fe51dcaf47c0f173749a07c86
