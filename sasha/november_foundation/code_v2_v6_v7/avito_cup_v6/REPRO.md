# Воспроизведение пайплайна `avito_cup_v6`

Краткая техническая инструкция по стадиям ноябрьского пайплайна `v6` (`cup3`, `pop6`/`pop14`, `X2`, семейства `U17` и `G6`). Подробная структура стадий и таблица весов приведены в [README.md](README.md).

## 1. Подготовка данных (`cup3` + счётчики + `X2`)

1. Бинарный формат `cup3` (`c_*`, `h_*`, `emb_all.i8`): сборка из сырых parquet-шардов организаторов (`build_cup3.py` / `build_data.py`).
2. Каузальные счётчики показов, кликов и появлений в историях (`pop.py` / `pop_gpu.py`):
   - `pop6`: 6 базовых счётчиков без 8 колонок co-visitation;
   - `pop14`: расширенный набор счётчиков.
3. Признаки плотности будущих показов `X2(37)` (`p72_x2_prep.py`): выровнены по порядку строк `cup3`, прореживание `train` под плотность `test`.

## 2. Обучение семейств нейросетей (`xdec`)

- **Семейство без `X2` (`U17` / `V6U10` / `V6K16` / `V6RS2` / `V6CB1`):** кросс-декодерный Set Transformer (`src/cup3_v6.py`, `src/cup3_v6g.py`, `src/cup3_v6k.py`) с listwise click loss, вспомогательной головой порядка показа (`--aux_w 5 --aux_kind list`) и masked history InfoNCE SSL (`--ssl_w 0.5`).
- **Доучивание с `X2` (`G6`):** стадия `--stage x2` поверх предобученных весов (`src/cup3_v6j.py`, `src/cup3_v6k.py`):

```bash
python src/cup3_v6j.py --name v6x_ssl_pd045_s74_x2g --out ./tmp/v6_runs --stage x2 \
  --ckpt ./tmp/v6_runs/v6_pop_ssl_pd045_s74/pre.pt --x2 37 --x2_dir ./tmp/v6_x2 \
  --arch xdec --d 256 --le 2 --ld 3 --loss sm --imlp 2 --lsim 4 --lsf 2 \
  --bs 256 --tok 100000 --ema 0.9996 --aux_w 5 --aux_kind list --aux_tau 10 \
  --pop 6 --pop_drop 0.45 --ssl_w 0.5 --ssl_vt 0 --ssl_cap 100000 --seed 74 \
  --x2_lr 2e-5 --x2_mult 15 --x2_epochs 1 --x2_warm 200
```

## 3. Сборка блоков и пересборка `ALL11_PRELEAK`

- Усреднение z-скоров семейств: `src/fam_test.py`.
- Сборка итогового предмержевого блока `sasha_FULL_ALL11_w490_PRELEAK_test.parquet` (md5 `e2a1bc305df1f73cbba88a771e62757c`) выполняется скриптом `sasha/november_foundation/rebuild_preleak.sh` (режим `bash reproduce.sh preleak` из корня репозитория).
