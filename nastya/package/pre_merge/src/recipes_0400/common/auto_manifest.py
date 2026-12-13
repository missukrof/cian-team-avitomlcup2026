from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl


def _concat_oof_folds(files: list[Path], out_path: Path) -> str | None:
    if not files:
        return None
    if len(files) == 1:
        return str(files[0])
    df = pl.concat([pl.read_parquet(f) for f in sorted(files)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path)
    return str(out_path)


def discover_manifests(drive_dir: Path, out_dir: Path) -> dict:
    drive_dir = Path(drive_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    families: dict[str, dict] = {}
    stage1: dict[str, dict] = {}

    def _resolve_path(p: str | None, res_dir: Path) -> str | None:
        if not p:
            return None
        cand = Path(p)
        local = res_dir / cand.name
        try:
            if local.exists():
                return str(local)
        except OSError:
            pass
        try:
            if cand.exists():
                return str(cand)
        except OSError:
            pass
        return None

    def _add_member(fam: str, x2_heavy: bool, exports: dict, res_dir: Path, train_oof_path: str | None = None):
        resolved = {k: _resolve_path(v, res_dir) for k, v in exports.items()}
        if not all(resolved.get(k) for k in ('val_k4', 'val_k7', 'test')):
            return
        entry = families.setdefault(
            fam, {'x2_heavy': x2_heavy, 'val_k4': [], 'val_k7': [], 'val_k7_x2off': [], 'test': []}
        )
        entry['val_k4'].append(resolved['val_k4'])
        entry['val_k7'].append(resolved['val_k7'])
        entry['val_k7_x2off'].append(resolved.get('val_k7_x2off') or resolved['val_k7'])
        entry['test'].append(resolved['test'])
        if train_oof_path and Path(train_oof_path).exists() and fam not in stage1:
            stage1[fam] = {
                'train_oof': train_oof_path,
                'val': resolved.get('val') or resolved['val_k4'],
                'val_k4': resolved['val_k4'],
                'val_k7': resolved['val_k7'],
                'test': resolved['test'],
            }

    oof_groups: dict[str, list[Path]] = {}
    for p in sorted(drive_dir.glob('run_r*/out/*_train_oof_f*.parquet')):
        base = p.name.split('_train_oof_f')[0]
        oof_groups.setdefault(base, []).append(p)

    for res_file in sorted(drive_dir.glob('run_r*/out/result_*.json')):
        try:
            r = json.loads(res_file.read_text())
        except Exception:
            continue
        tag = r.get('tag', res_file.stem.replace('result_', ''))
        if not tag.startswith('r4_') and not tag.startswith('r5_'):
            vk4 = r.get('val_k4_pub')
            if int(r.get('steps', 0)) > 1000 and vk4 is not None and float(vk4) < 0.35:
                continue

        if tag.startswith('r1_'):
            fam = 'r1_xdec' if r.get('arch') == 'xdec' else 'r1_joint'
            oof_p = _concat_oof_folds(oof_groups.get(tag, []), out_dir / f'oof_{tag}.parquet')
            _add_member(fam, True, r.get('exports', {}), res_file.parent, oof_p)

        elif tag.startswith('r2_'):
            is_prim = r.get('mode') == 'cf_primary'
            fam = 'r2_cf_primary' if is_prim else 'r2_cf_full'
            oof_p = _concat_oof_folds(oof_groups.get(tag, []), out_dir / f'oof_{tag}.parquet')
            _add_member(fam, False, r.get('exports', {}), res_file.parent, oof_p)

        elif tag.startswith('r3_'):
            if r.get('mode') == 'control':
                continue
            fam = 'r3_debiased'
            oof_p = _concat_oof_folds(oof_groups.get(tag, []), out_dir / f'oof_{tag}.parquet')
            _add_member(fam, True, r.get('exports', {}), res_file.parent, oof_p)

        elif tag.startswith('r4_'):
            exp = r.get('exports', {})
            for sub_m in ('catboost', 'lgbm', 'tabm'):
                if sub_m in exp:
                    _add_member(f'r4_{sub_m}', False, exp[sub_m], res_file.parent)

        elif tag.startswith('r5_'):
            if r.get('top40') and r['top40'].get('exports'):
                _add_member('r5_top40', True, r['top40']['exports'], res_file.parent)
            if r.get('oof_kd') and r['oof_kd'].get('exports'):
                _add_member('r5_oof_kd', True, r['oof_kd']['exports'], res_file.parent)

    b96_dir = drive_dir / 'recipes_0400' / 'anchor_base96'
    if (b96_dir / 'base96_val_k4.parquet').exists() and (b96_dir / 'base96_test.parquet').exists():
        _add_member(
            'anchor_base96',
            False,
            {
                'val': str(b96_dir / 'base96_val.parquet'),
                'val_k4': str(b96_dir / 'base96_val_k4.parquet'),
                'val_k7': str(b96_dir / 'base96_val_k7.parquet'),
                'val_k7_x2off': str(b96_dir / 'base96_val_k7.parquet'),
                'test': str(b96_dir / 'base96_test.parquet'),
            },
            b96_dir,
        )

    s1_path = out_dir / 'stage1_manifest.json'
    fin_path = out_dir / 'final_manifest.json'
    s1_path.write_text(json.dumps(stage1, indent=2))
    fin_path.write_text(json.dumps({'families': families}, indent=2))
    summary = {
        'stage1_families': list(stage1.keys()),
        'final_families': {k: len(v['test']) for k, v in families.items()},
        'stage1_manifest': str(s1_path),
        'final_manifest': str(fin_path),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--drive-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args(argv)
    discover_manifests(Path(a.drive_dir), Path(a.out_dir))


if __name__ == '__main__':
    main()
