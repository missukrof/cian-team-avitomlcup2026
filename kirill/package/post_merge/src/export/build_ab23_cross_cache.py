"""Build full 3.15M cross-feature cache in work/tmp/cross_full_0612 and share ab23 to NFS for Sasha."""

from __future__ import annotations
import os

import glob
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

FR_DIR = Path('work/fresh_1113/data')
H100_CACHE = Path('work/tmp/h100_0512_cache')
V6_X2 = Path(os.environ.get('SHARED_ROOT', '../../..')) / 'sasha/avito_cup_v6/x2'
V6_POP = Path(os.environ.get('SHARED_ROOT', '../../..')) / 'sasha/avito_cup_v6/pop'
V7_CF = Path(os.environ.get('SHARED_ROOT', '../../..')) / 'sasha/avito_cup_v7/feat_cf/parquet'
G_CF24 = Path(os.environ.get('SHARED_ROOT', '../../..')) / 'sasha/avito_cup_gemini/cf24_vt'

OUT = Path('work/tmp/cross_full_0612')
SHARE_OUT = Path(os.environ.get('SHARED_ROOT', '../../..')) / 'kirill/avito_cross_feats_1206'

AB23_COLS = np.array([c for c in range(24) if c != 22], dtype=np.int64)
CFC_COLS = [
    'cf_s_all',
    'cf_n_all',
    'cf_s100',
    'cf_n100',
    'cf_s_f20',
    'cf_n_f20',
    'cf_s_f5',
    'cf_n_f5',
    'cf_ss_all',
    'cf_ss_f20',
    'cf_ss_f5',
    'cf_ldf',
    'cf_seen',
    'cf_own',
    'cf_lbase',
    'cf_mx_all',
    'cf_mx_f20',
    'cf_nl_all',
]


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, 'rb') as f:
        while True:
            buf = f.read(16 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def concat_parts(pattern: str, dst: Path, expected_md5: str) -> None:
    if dst.exists():
        got = md5_file(dst)
        if got == expected_md5:
            print(f'[SKIP] {dst.name} already valid md5={got}', flush=True)
            return
        dst.unlink()
    parts = sorted(glob.glob(pattern))
    assert parts, f'No parts matching {pattern}'
    t0 = time.time()
    h = hashlib.md5()
    with open(dst, 'wb') as out_f:
        for p in parts:
            with open(p, 'rb') as in_f:
                while True:
                    buf = in_f.read(16 * 1024 * 1024)
                    if not buf:
                        break
                    out_f.write(buf)
                    h.update(buf)
    got = h.hexdigest()
    assert got == expected_md5, f'MD5 mismatch for {dst}: got={got}, expected={expected_md5}'
    print(
        f'[OK] {dst.name} ({len(parts)} parts, {dst.stat().st_size / 1e9:.2f}GB) md5={got} in {time.time() - t0:.1f}s',
        flush=True,
    )


def build_x2_and_pop() -> None:
    x2_dir = OUT / 'x2'
    pop_dir = OUT / 'pop'
    x2_dir.mkdir(parents=True, exist_ok=True)
    pop_dir.mkdir(parents=True, exist_ok=True)

    concat_parts(
        str(V6_X2 / 'train_x2_all_i8.npy.part.*'),
        x2_dir / 'train_x2_all_i8.npy',
        '028262e113a30bb22764eb7af250c120',
    )
    for fn in ('val_x2_i8.npy', 'test_x2_i8.npy'):
        dst = x2_dir / fn
        if not dst.exists():
            shutil.copy2(V6_X2 / fn, dst)
    arr = np.load(x2_dir / 'train_x2_all_i8.npy', mmap_mode='r')
    print(f'[X2] train={arr.shape} {arr.dtype} tmax_i8={int(arr[::9973, 0].max())}', flush=True)

    concat_parts(
        str(V6_POP / 'train_cnt.npy.part.*'),
        pop_dir / 'train_cnt.npy',
        'e968093bd34225e864369d1dd5f45ad9',
    )
    for fn in ('val_cntA.npy', 'val_cntB.npy', 'test_cntA.npy', 'test_cntB.npy'):
        dst = pop_dir / fn
        if not dst.exists():
            shutil.copy2(V6_POP / fn, dst)
    arr_p = np.load(pop_dir / 'train_cnt.npy', mmap_mode='r')
    print(f'[POP6] train={arr_p.shape} {arr_p.dtype}', flush=True)


def build_cf18() -> None:
    cf_dir = OUT / 'cf18'
    cf_dir.mkdir(parents=True, exist_ok=True)

    for sp in ('val', 'test'):
        dst = cf_dir / f'{sp}_cf.npy'
        if not dst.exists():
            a = np.load(G_CF24 / f'{sp}_cf.npy')[:, :18]
            a = np.nan_to_num(a.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)
            np.save(dst, np.ascontiguousarray(a))
            print(f'[CF18] {sp}={a.shape} {a.dtype} nz0={(a[:, 0] > 0).mean():.4f}', flush=True)

    dst_tr = cf_dir / 'train_cf.npy'
    done_flag = cf_dir / '.train_cf.done'
    if dst_tr.exists() and done_flag.exists():
        a = np.load(dst_tr, mmap_mode='r')
        if a.shape == (246745836, 18) and a.dtype == np.float16:
            print(f'[SKIP] {dst_tr} already built {a.shape}', flush=True)
            return
    if dst_tr.exists():
        dst_tr.unlink()

    t0 = time.time()
    fid = np.load(FR_DIR / 'train/feed_id.npy').astype(np.int64)
    cl = np.load(FR_DIR / 'train/M.npy').astype(np.int64)
    it = np.load(FR_DIR / 'train/c_item_id.npy').astype(np.int64)
    n_rows = len(it)
    key = np.repeat(fid, cl) * (1 << 32) + it
    del fid, cl, it
    ko = np.argsort(key)
    ks = key[ko]
    del key
    print(f'[CF18] train N={n_rows:,} sorted keys in {time.time() - t0:.1f}s', flush=True)

    out = np.lib.format.open_memmap(dst_tr, mode='w+', dtype=np.float16, shape=(n_rows, len(CFC_COLS)))
    seen = np.zeros(n_rows, dtype=bool)
    tot = 0
    for fp in sorted(glob.glob(str(V7_CF / 'train_part*.parquet'))):
        tb = pq.read_table(fp, columns=['feed_id', 'item_id'] + CFC_COLS)
        k = tb['feed_id'].to_numpy().astype(np.int64) * (1 << 32) + tb['item_id'].to_numpy().astype(np.int64)
        idx = np.searchsorted(ks, k)
        assert (idx < n_rows).all() and np.array_equal(ks[idx], k), f'Key mismatch in {fp}'
        pos = ko[idx]
        vals = np.empty((len(k), len(CFC_COLS)), dtype=np.float16)
        for ci, col in enumerate(CFC_COLS):
            v = tb[col].to_numpy().astype(np.float32)
            vals[:, ci] = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)
        out[pos] = vals
        seen[pos] = True
        tot += len(k)
        del tb, k, idx, pos, vals
        print(f'  {Path(fp).name}: tot={tot:,}/{n_rows:,} ({time.time() - t0:.1f}s)', flush=True)
    assert tot == n_rows, f'Row count mismatch: {tot}/{n_rows}'
    missing = np.flatnonzero(~seen)
    if len(missing) > 0:
        assert len(missing) <= 100, f'Too many duplicate/missing rows: {len(missing)}'
        fid_m = np.load(FR_DIR / 'train/feed_id.npy').astype(np.int64)
        cl_m = np.load(FR_DIR / 'train/M.npy').astype(np.int64)
        it_m = np.load(FR_DIR / 'train/c_item_id.npy').astype(np.int64)
        f_rep = np.repeat(fid_m, cl_m)
        miss_k = f_rep[missing] * (1 << 32) + it_m[missing]
        src_pos = ko[np.searchsorted(ks, miss_k)]
        assert seen[src_pos].all(), 'Unmatched missing key!'
        out[missing] = out[src_pos]
        print(f'[CF18] filled {len(missing)} duplicate (feed_id, item_id) rows from twin keys', flush=True)
        del fid_m, cl_m, it_m, f_rep
    out.flush()
    del out, seen, ko, ks
    done_flag.write_text('ok\n')
    a = np.load(dst_tr, mmap_mode='r')
    print(f'[CF18] train DONE {a.shape} nz0={(a[::97, 0] > 0).mean():.4f} in {time.time() - t0:.1f}s', flush=True)


def build_ab23_and_share() -> None:
    ab_dir = OUT / 'ab23'
    ab_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, dict[str, object]] = {}

    for sp in ('val', 'test'):
        fr2hv = np.load(H100_CACHE / f'{sp}_fr_to_hv.npy').astype(np.int64)
        for suf in ('A', 'B'):
            dst = ab_dir / f'{sp}_ab23_{suf}.npy'
            src = np.load(H100_CACHE / f'{sp}_ab_counts_{suf}.npy', mmap_mode='r')
            assert len(fr2hv) == len(src), (sp, len(fr2hv), len(src))
            arr = src[fr2hv][:, AB23_COLS].astype(np.float32)
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)
            np.save(dst, np.ascontiguousarray(arr))
            stats[f'{sp}_{suf}'] = {
                'shape': list(arr.shape),
                'nz_col0': round(float((arr[:, 0] > 0).mean()), 4),
                'nz_col13': round(float((arr[:, 13] > 0).mean()), 4),
                'nz_any': round(float(((arr[:, 0] > 0) | (arr[:, 13] > 0)).mean()), 4),
            }
            print(f'[AB23] {sp}_{suf}: {stats[f"{sp}_{suf}"]}', flush=True)

    dst_tr = ab_dir / 'train_ab23_fr.npy'
    if not (dst_tr.exists() and np.load(dst_tr, mmap_mode='r').shape == (246745836, 23)):
        t0 = time.time()
        ab_mm = np.load(H100_CACHE / 'train_ab_counts.npy', mmap_mode='r')
        fr_to_hv = np.load(H100_CACHE / 'train_fr_to_hv.npy', mmap_mode='r')
        n_rows = int(ab_mm.shape[0])
        assert len(fr_to_hv) == n_rows, (len(fr_to_hv), n_rows)

        hv_to_fr = np.empty(n_rows, dtype=np.int32)
        step = 10_000_000
        for beg in range(0, n_rows, step):
            end = min(n_rows, beg + step)
            hv_to_fr[fr_to_hv[beg:end]] = np.arange(beg, end, dtype=np.int32)
        print(f'[AB23] built hv_to_fr in {time.time() - t0:.1f}s', flush=True)

        out = np.lib.format.open_memmap(dst_tr, mode='w+', dtype=np.float16, shape=(n_rows, 23))
        read_step = 8_000_000
        for hv_a in range(0, n_rows, read_step):
            hv_b = min(n_rows, hv_a + read_step)
            chunk = ab_mm[hv_a:hv_b][:, AB23_COLS].astype(np.float32)
            chunk = np.nan_to_num(chunk, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)
            out[hv_to_fr[hv_a:hv_b]] = chunk
            if (hv_a // read_step) % 4 == 0 or hv_b == n_rows:
                print(f'  [AB23] streamed hv [{hv_a:,}..{hv_b:,}) / {n_rows:,} ({time.time() - t0:.1f}s)', flush=True)
        out.flush()
        del out, hv_to_fr
        print(f'[AB23] train_ab23_fr.npy DONE in {time.time() - t0:.1f}s', flush=True)

    tr_a = np.load(dst_tr, mmap_mode='r')
    ab_mm = np.load(H100_CACHE / 'train_ab_counts.npy', mmap_mode='r')
    fr_to_hv = np.load(H100_CACHE / 'train_fr_to_hv.npy', mmap_mode='r')
    rng = np.random.default_rng(42)
    chk = rng.integers(0, len(tr_a), size=500)
    ref = np.nan_to_num(ab_mm[fr_to_hv[chk]][:, AB23_COLS].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float16
    )
    got = np.asarray(tr_a[chk])
    assert np.array_equal(ref, got), 'Sanity mismatch in train_ab23_fr.npy!'
    s_tr = np.asarray(tr_a[::97])
    stats['train'] = {
        'shape': list(tr_a.shape),
        'nz_col0': round(float((s_tr[:, 0] > 0).mean()), 4),
        'nz_col13': round(float((s_tr[:, 13] > 0).mean()), 4),
        'nz_any': round(float(((s_tr[:, 0] > 0) | (s_tr[:, 13] > 0)).mean()), 4),
    }
    print(f'[AB23] train verified 500/500 exact: {stats["train"]}', flush=True)

    t_sh = time.time()
    SHARE_OUT.mkdir(parents=True, exist_ok=True)
    files = ['train_ab23_fr.npy', 'val_ab23_A.npy', 'val_ab23_B.npy', 'test_ab23_A.npy', 'test_ab23_B.npy']
    md5_lines = []
    for fn in files:
        src_p = ab_dir / fn
        dst_p = SHARE_OUT / fn
        src_md5 = md5_file(src_p)
        if not (dst_p.exists() and dst_p.stat().st_size == src_p.stat().st_size):
            shutil.copy2(src_p, dst_p)
        dst_md5 = md5_file(dst_p)
        assert dst_md5 == src_md5, f'NFS copy MD5 mismatch for {fn}'
        md5_lines.append(f'{dst_md5}  {fn}')
        print(f'[SHARE] {fn} ({dst_p.stat().st_size / 1e9:.2f}GB) md5={dst_md5}', flush=True)

    (SHARE_OUT / 'MD5.txt').write_text('\n'.join(md5_lines) + '\n')
    tr_s = stats['train']
    va_a = stats['val_A']
    va_b = stats['val_B']
    te_a = stats['test_A']
    te_b = stats['test_B']
    readme_lines = [
        '# Бездрейфовые A/B-счётчики Кирилла ab23 (обмен с Сашей, 06.12.2026)',
        '',
        '## Формат и порядок строк',
        '- Порядок строк: строго 1:1 с cup3/data/{train,val,test} (== fresh_1113/data/{train,val,test}).',
        '- Тип: float16, 0 NaN/Inf.',
        '- Файлы:',
        '  - train_ab23_fr.npy: (246745836, 23) — A/B-счётчики на train (по половинам пользователей, без утечки своего пользователя).',
        '  - val_ab23_A.npy, val_ab23_B.npy: (1389971, 23) — две независимые A/B-половины val.',
        '  - test_ab23_A.npy, test_ab23_B.npy: (2904806, 23) — две независимые A/B-половины test.',
        '',
        '## Состав колонок (23 из 24, исключена дрейфующая col 22 h_to_cand_ratio)',
        '- col 0..12: кандидатские A/B-счётчики товара (флаг покрытия col 0, показы, клики, сглаженный CTR, статистики f1..f5 по показам товара в другой половине).',
        '- col 13..22 (исходные 13..21, 23): исторические A/B-счётчики (флаг наличия в историях col 13, счётчики по типам событий, давность, доли). Имеют в 2x меньший дрейф val->test и закрывают ~15% холодных col0==0 строк.',
        '- 0% утечки будущего f5w, 0% кликов val.',
        '',
        '## Покрытие (доля > 0)',
        f'- train: col0={tr_s["nz_col0"]}, col13={tr_s["nz_col13"]}, any={tr_s["nz_any"]}',
        f'- val A/B: col0={va_a["nz_col0"]}/{va_b["nz_col0"]}, col13={va_a["nz_col13"]}/{va_b["nz_col13"]}, any={va_a["nz_any"]}',
        f'- test A/B: col0={te_a["nz_col0"]}/{te_b["nz_col0"]}, col13={te_a["nz_col13"]}/{te_b["nz_col13"]}, any={te_a["nz_any"]}',
        '',
        '## Рекомендации по подключению в cup3_v6x_pe5.py',
        '1. При обучении с нуля: блочный row-dropout ab_drop=0.55..0.60 (как pop_drop=0.60).',
        '2. На инференсе val/test: усреднение по половинам A и B — 0.5 * (pred(popA, abA) + pred(popB, abB)).',
        '3. Внутри-ленточные относительные фичи: feed_z + feed_rank по 8 колонкам (1, 3, 5, 6, 9, 11, 14, 15) -> 39D, либо PLR(23 -> d).',
    ]
    (SHARE_OUT / 'README.md').write_text('\n'.join(readme_lines) + '\n')
    (OUT / 'stats.json').write_text(json.dumps(stats, indent=2))
    subprocess.run(['chmod', '-R', 'a+rX', str(SHARE_OUT)], check=True)
    print(f'[SHARE] DONE in {time.time() - t_sh:.1f}s -> {SHARE_OUT}', flush=True)


def main() -> None:
    t0 = time.time()
    old_d3 = Path('work/tmp/cross_sasha_0612')
    if old_d3.exists():
        shutil.rmtree(old_d3)
        print('[CLEAN] removed work/tmp/cross_sasha_0612', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    build_x2_and_pop()
    build_cf18()
    build_ab23_and_share()
    print(f'=== STEP 1 ALL DONE in {(time.time() - t0) / 60:.1f}m ===', flush=True)


if __name__ == '__main__':
    main()
