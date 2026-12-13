from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

COLUMNS = ('adj', 'cov')


def fm_design(adj: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """[N, 2] float64: the increment on rows with a readable later impression and on the other rows (cov is 0 / 1)."""
    adj, cov = np.asarray(adj, np.float64), np.asarray(cov, np.float64)
    return np.stack([adj * cov, adj * (1.0 - cov)], axis=1)


def _files(spec: str) -> tuple[str, list[Path]]:
    key, _, path = spec.partition('=')
    pth = Path(path)
    files = sorted(pth.glob('*.parquet')) if pth.is_dir() else [pth]
    if key not in ('train', 'val') or not files or not all(f.exists() for f in files):
        raise ValueError(f'bad --source {spec!r}: expected train=<dir|parquet> or val=<dir|parquet>')
    return key, files


def add_fm_term(
    out: Path, base: str, name: str, sources: dict[str, list[Path]], validation, l2: float = 1e-3, log=print
) -> dict:
    """Fit the two weights on val-A-ft over teacher `base`, write teacher `name` for val and (if given) train. Returns the report."""
    import re

    from ..experiments import split_val
    from ..metrics import per_feed_ndcg_fast
    from ..nn.distill import file_sha1, load_teacher, per_feed_log_softmax, save_teacher, teacher_path
    from ..nn.extra import _store_keys, aligned_values
    from .covis import fit_layer

    if not re.fullmatch(r'[A-Za-z0-9.-]+', name) or name == base:
        raise ValueError("--name: letters, digits, '.' and '-' only, different from --base")
    if 'val' not in sources:
        raise ValueError('--source val=... is required (the weights are fitted on val-A-ft)')
    out = Path(out)
    with np.load(out / 'feeds_val.npz') as z:
        fid, off, iid, y, day = (z[k] for k in ('feed_id', 'offsets', 'item_id', 'target', 'day'))
    fid, off, iid = fid.astype(np.int64), off.astype(np.int64), iid.astype(np.int64)
    offset, vmeta = load_teacher(teacher_path(out, base, 'val'), fid, off, iid)
    if vmeta.get('fm_term'):
        raise ValueError(f'teacher {base} already carries a future-model term')
    vals = aligned_values(sources['val'], fid, off, iid, list(COLUMNS))
    if not np.isfinite(vals).all():
        raise ValueError('the val source has missing rows')
    X = fm_design(vals[:, 0], vals[:, 1])
    ft, _, vb = split_val(pl.DataFrame({'feed_id': fid, 'day': day}), validation)
    m = np.diff(off)
    ia, ib = np.isin(fid, ft['feed_id'].to_numpy()), np.isin(fid, vb['feed_id'].to_numpy())
    w = fit_layer(offset.astype(np.float64), X, y.astype(np.float64), off, np.repeat(ia, m), l2)
    fr = np.repeat(fid, m)
    new_val = per_feed_log_softmax(offset.astype(np.float64) + X @ w, off)
    d = per_feed_ndcg_fast(fr, y, new_val)[1] - per_feed_ndcg_fast(fr, y, offset)[1]
    rep = {
        'val_a_ft_in_sample': float(d[ia].mean()),
        'val_b': float(d[ib].mean()),
        'val_b_se': float(d[ib].std() / np.sqrt(ib.sum())),
    }
    info = {
        'name': name,
        'base': base,
        'design': ['adj*cov', 'adj*(1-cov)'],
        'weights': [float(v) for v in w],
        'fitted_on': 'val-A-ft',
        'n_feeds_fit': int(ia.sum()),
        'l2': l2,
        'gain': rep,
        'covered_val': float(vals[:, 1].mean()),
        'splits': {},
    }
    log(
        f'teacher-term {name} = {base} + fm layer: weights {np.round(w, 4).tolist()} | NDCG gain val-A-ft (in-sample) '
        f'{rep["val_a_ft_in_sample"]:+.5f}, val-B {rep["val_b"]:+.5f} ± {rep["val_b_se"]:.5f}'
    )

    def write(split: str, logp: np.ndarray, meta: dict, term: np.ndarray, files: list[Path]) -> None:
        tinfo = {
            'weights': info['weights'],
            'source': [str(f) for f in files],
            'sha1': [file_sha1(f) for f in files],
            'nonzero_share': float((term != 0).mean()),
            'mean_abs': float(np.abs(term).mean()),
        }
        save_teacher(teacher_path(out, name, split), logp, {**meta, 'name': name, 'base': base, 'fm_term': tinfo})
        info['splits'][split] = {k: tinfo[k] for k in ('nonzero_share', 'mean_abs')} | {'rows': int(len(logp))}
        log(
            f'  {split}: term nonzero on {tinfo["nonzero_share"]:.1%} of {len(logp):,} rows, mean |term| {tinfo["mean_abs"]:.4f} '
            f'-> {teacher_path(out, name, split).name}'
        )

    write('val', new_val, vmeta, X @ w, sources['val'])
    if 'train' in sources:
        tf, to, ti = _store_keys(out, 'train')
        base_tr, tmeta = load_teacher(teacher_path(out, base, 'train'), tf, to, ti)
        tv = aligned_values(sources['train'], tf, to, ti, list(COLUMNS))
        if not np.isfinite(tv).all():
            raise ValueError('the train source has missing rows')
        term = fm_design(tv[:, 0], tv[:, 1]) @ w
        del tv
        write('train', per_feed_log_softmax(base_tr.astype(np.float64) + term, to), tmeta, term, sources['train'])
    (out / f'fm_layer_{name}.json').write_text(json.dumps(info, indent=1))
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--config', required=True)
    ap.add_argument('--base', required=True, help='existing teacher (teacher_<base>_{val,train}.npy)')
    ap.add_argument('--name', required=True, help='new teacher name')
    ap.add_argument(
        '--source',
        action='append',
        default=[],
        help='<split>=<dir|parquet> with feed_id, item_id, adj, cov (fx_inputs frames)',
    )
    ap.add_argument('--l2', type=float, default=1e-3)
    a = ap.parse_args(argv)
    from ..config import load_config

    cfg = load_config(a.config)
    nn_out = Path(cfg.nn.get('out_dir', 'artifacts_nn'))
    out = nn_out if nn_out.is_absolute() else (cfg.paths.artifacts.parent / nn_out)
    add_fm_term(out, a.base, a.name, dict(_files(s) for s in a.source), cfg.validation, a.l2)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
