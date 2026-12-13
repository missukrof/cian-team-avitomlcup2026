# Воспроизведение ноябрьской базы `B5` (`freeze_1112`)

Сводка стадий воспроизведения ноябрьского базового блока `B5` (`final_B4_CV05_f5_leak_link20.parquet`, md5 `b7a0be8fe51dcaf47c0f173749a07c86`).

## 1. Сборка `B5` из замороженных входов

```bash
bash $SASHA_STORE/avito_cup/FREEZE_1112/repro_b5.sh ./tmp/repro_b5
```

Скрипт `repro_b5.sh` связывает входы из `FREEZE_1112/b5_inputs/` и `$AVITO_RAW` и запускает `build_x2_file.py`:

```bash
build_x2_file.py --name B5REPRO \
  --g 0.0800:lgb \
  --g 0.1600:aF@x2trt2 \
  --g 0.5600:sF@x2trt2 \
  --g 0.20:B_U1__x2trt2n0+U1_e6s0__x2trt2n0 \
  --m1k 0.1 --f5-k 0 --cold-hist 0.3 --covis-lift 0.5 \
  --covis-test FREEZE_1112/b5_inputs/covis/covis_test_w10_h256.parquet
```

## 2. Состав и стадии пайплайна

1. **Базовые признаки и модели:** LightGBM (`lgb_big_bi K25`, вес `0.08`), 5 сетей `aF@x2trt2` (вес `0.16`), 18 сетей `sF@x2trt2` (вес `0.56`), 2 сети пары `U` (`B_U1__x2trt2n0` и `U1_e6s0__x2trt2n0`, вес `0.20`).
2. **Дополнительные признаки и постобработка:**
   - поправка `M1` по будущим показам товара (`out/m1/corr_test`, вес `0.1`);
   - сдвиг для холодных кандидатов, встречающихся только в историях (`0.3`);
   - ко-визиты по историям (`covis_lift = covis_sum / (cpop + 5)`, окно 10, длина истории 256, вес `0.5`);
   - правила будущих лент и связанных лент (`leak_sub.py`, `leak_link_sub.py --w 0`).
3. **Входы и контрольные суммы:** см. [MANIFEST.md](MANIFEST.md) и `b5_inputs_MD5.txt`.
4. **Пересборка итогового блока `ALL11_PRELEAK`:** см. [../rebuild_preleak.sh](../rebuild_preleak.sh) и корневой `reproduce.sh preleak`.
