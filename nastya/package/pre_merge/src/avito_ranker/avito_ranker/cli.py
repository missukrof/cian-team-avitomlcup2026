from __future__ import annotations

import json
import time
from pathlib import Path

import click
import numpy as np
import polars as pl

from .config import load_config
from .data import feature_table, feature_table_exists, impression_files, sample_train_files
from .debias import ctr_curve, save_curve
from .features import build_split


@click.group()
@click.option('--config', 'config_path', default='configs/phase0.yaml', show_default=True)
@click.pass_context
def main(ctx, config_path):
    ctx.obj = load_config(config_path)
    ctx.obj.paths.artifacts.mkdir(parents=True, exist_ok=True)


def _resolve_stream(split: str, flag: bool | None, config_stream: bool) -> bool:
    """Streamed build applies to train only: the config's sample.stream is the train default; val/test (small) are always built
    as one file, and an explicit --stream for them is an error."""
    if split != 'train':
        if flag:
            raise click.UsageError('--stream applies to the train split only (val/test are small)')
        return False
    return config_stream if flag is None else flag


@main.command('build-features')
@click.option('--split', type=click.Choice(['train', 'val', 'test']), required=True)
@click.option('--workers', default=1, show_default=True)
@click.option(
    '--stream/--no-stream',
    default=None,
    help='train only: bounded-memory build into features_train_sample.parts/ (default: config sample.stream)',
)
@click.option('--rows-per-part', default=4_000_000, show_default=True, help='streamed build: rows per sorted part file')
@click.option(
    '--batch-files', default=8, show_default=True, help='train: part files per batch (bounds RAM: one batch in memory)'
)
@click.pass_obj
def build_features(cfg, split, workers, stream, rows_per_part, batch_files):
    """Flat feature table -> artifacts/features_{split}[ _sample].parquet (train uses the configured file sample); a streamed
    train build writes features_train_sample.parts/part-*.parquet instead (sorted by feed_id across parts)."""
    from .data import PARTS_SUFFIX, feature_table_name
    from .features import build_split_stream

    t = time.time()
    split_dir = cfg.paths.split(split)
    art = cfg.paths.artifacts
    stream = _resolve_stream(split, stream, cfg.sample.stream)
    if split == 'train':
        files = sample_train_files(split_dir, cfg.sample.train_files, cfg.sample.seed)
        max_neg = cfg.sample.max_negatives
        (art / 'train_sample_files.json').write_text(json.dumps([f.name for f in files], indent=1))
    else:
        files, max_neg = impression_files(split_dir), None
    name = feature_table_name(split)
    single, parts = art / f'{name}.parquet', art / f'{name}{PARTS_SUFFIX}'
    if stream:
        if single.exists():
            raise click.UsageError(
                f'{single} exists: remove it before a streamed build (one table form per artifacts dir)'
            )
        info = build_split_stream(
            split_dir,
            files,
            cfg.features,
            parts,
            max_negatives=max_neg,
            seed=cfg.sample.seed,
            workers=workers,
            batch_files=batch_files,
            rows_per_part=rows_per_part,
        )
        click.echo(
            f'{split}: {info["rows"]:,} rows x {info["columns"]} columns -> {parts}/ ({info["parts"]} parts) in {time.time() - t:.0f}s'
        )
        return
    if parts.exists():
        raise click.UsageError(
            f'{parts}/ exists: remove it before a single-file build (one table form per artifacts dir)'
        )
    frame = build_split(
        split_dir,
        files,
        cfg.features,
        max_negatives=max_neg,
        seed=cfg.sample.seed,
        workers=workers,
        batch_files=batch_files,
    )
    frame.write_parquet(single, compression='zstd')
    click.echo(f'{split}: {frame.shape} -> {single} in {time.time() - t:.0f}s')


@main.command('ctr-curve')
@click.pass_obj
def ctr_curve_cmd(cfg):
    """CTR by position bucket over the full train split -> artifacts/ctr_curve.json."""
    curve = ctr_curve(impression_files(cfg.paths.split('train')))
    save_curve(curve, cfg.paths.artifacts / 'ctr_curve.json')
    click.echo(curve)


@main.command('item-stats')
@click.option(
    '--from-artifacts',
    'src',
    default=None,
    help='artifact dir holding the v1 feature tables (default: config artifacts)',
)
@click.pass_obj
def item_stats(cfg, src):
    """One pass over full train -> stats/item_day.parquet (needed items only) and stats/cat_day.parquet."""
    from .debias import load_curve
    from .stats import needed_items, scan_item_day

    src = Path(src).resolve() if src else cfg.paths.artifacts
    files = [feature_table(src, s) for s in ('train', 'val', 'test') if feature_table_exists(src, s)]
    ids = needed_items(files)
    curve = load_curve(
        Path(cfg.stats['ctr_curve']).resolve()
        if Path(cfg.stats['ctr_curve']).is_absolute()
        else (cfg.paths.artifacts.parent / cfg.stats['ctr_curve']).resolve()
    )
    click.echo(f'needed items {len(ids):,} from {[f.name for f in files]}')
    click.echo(scan_item_day(cfg.paths.split('train'), ids, curve, cfg.paths.artifacts / 'stats'))


@main.command('attach-stats')
@click.option('--from-artifacts', 'src', required=True, help='artifact dir with the v1 feature tables to extend')
@click.option('--split', 'splits', multiple=True, default=['train', 'val', 'test'], show_default=True)
@click.pass_obj
def attach_stats_cmd(cfg, src, splits):
    """Join item/category statistics onto feature tables -> config artifacts/features_{split}.parquet (version v1s)."""
    from .stats import attach_stats

    src = Path(src).resolve()
    st = cfg.stats
    cfg.paths.artifacts.mkdir(parents=True, exist_ok=True)
    _copy_listing(src, cfg.paths.artifacts)
    for split in splits:
        name = 'features_train_sample.parquet' if split == 'train' else f'features_{split}.parquet'
        t = time.time()
        frame = pl.read_parquet(feature_table(src, split))
        out = attach_stats(
            frame,
            cfg.paths.artifacts / 'stats',
            int(st.get('lag_days', 3)),
            float(st.get('half_life_days', 3.0)),
            float(st.get('smoothing', 20.0)),
        )
        out.write_parquet(cfg.paths.artifacts / name, compression='zstd')
        seen = float(out['it_seen'].mean())
        click.echo(
            f'{split}: {out.shape} seen-share {seen:.3f} -> {cfg.paths.artifacts / name} in {time.time() - t:.0f}s'
        )


@main.command('phase0')
@click.option('--exp', 'exps', multiple=True, default=['E0', 'E1', 'E2', 'E3', 'E4', 'E5', 'E6'], show_default=True)
@click.option(
    '--train-fraction',
    'fractions',
    type=float,
    multiple=True,
    default=[1.0],
    show_default=True,
    help='share(s) of train feeds to use; several values -> learning curve (variants get an @f suffix)',
)
@click.option(
    '--seed', 'seeds', type=int, multiple=True, help='LightGBM seed override(s); several -> repeated runs (@s suffix)'
)
@click.pass_obj
def phase0(cfg, exps, fractions, seeds):
    """Run phase-0 experiments; results append to artifacts/experiments.csv, boosters go to artifacts/models/."""
    from .experiments import Phase0

    summary = []
    for frac in fractions:
        for seed in seeds or [None]:
            summary += Phase0(cfg, train_fraction=frac, seed=seed).run(list(exps))
    click.echo(pl.DataFrame(summary).select('exp', 'variant', 'best_iter', 'val_a_ft', 'val_b', 'val_b_se', 'seconds'))


@main.command('fit')
@click.option(
    '--seed',
    'seeds',
    type=int,
    multiple=True,
    default=[42],
    show_default=True,
    help='one model per seed; >1 -> seed average',
)
@click.option('--label', default='E2R_big', show_default=True)
@click.option('--chunk-rows', default=2_000_000, show_default=True)
@click.option(
    '--backend',
    type=click.Choice(['lightgbm', 'catboost']),
    default='lightgbm',
    show_default=True,
    help='lightgbm = lambdarank (config `lgbm`); catboost = CatBoostRanker YetiRank (config `catboost`)',
)
@click.pass_obj
def fit_cmd(cfg, seeds, label, chunk_rows, backend):
    """Block 1e: train the standard E2R model on the config's train sample without copying it twice (memory-safe), save
    models and val/test scores per seed. Same protocol for both GBDT backends, so their scores blend directly."""
    from .fit import fit_big

    rows = fit_big(cfg, list(seeds), label=label, chunk_rows=chunk_rows, backend=backend)
    click.echo(
        pl.DataFrame(rows).select(
            'exp', 'variant', 'train_feeds', 'best_iter', 'val_a_ft', 'val_b', 'val_b_se', 'seconds'
        )
    )


NN_TRAIN_DEFAULTS = {
    'epochs': 2,
    'batch_feeds': 64,
    'lr': 1e-3,
    'd': 128,
    'dropout': 0.1,
    'weight_decay': 0.01,
    'eval_every': 1000,
    'layers': 2,
    'heads': 4,
    'amp': 'auto',
    'prefetch': 2,
    'score_batch_feeds': 32,
    'num_emb': 'linear',
    'num_bins': 32,
    'num_dim': 16,
    'num_sigma': 1.0,
    'tok_dim': 64,
    'tok_layers': 1,
    'tok_heads': 4,
    'pos_mode': 'input',
    'pos_dropout': 0.0,
    'aux_weight': 0.0,
    'aux_depth': 30,
    'ema_decays': [],
    'swa_starts': [],
    'final': 'best',
    'teacher': None,
    'kd_weight': 0.0,
    'kd_temp': 1.0,
    'kd_transform': 'softmax',
    'kd_margin': 2.0,
    'kd_within': 1.0,
    'mhm_weight': 0.0,
    'mhm_rate': 0.15,
    'cat_weight': 0.0,
    'u_weight': 0.5,
    'u_batch_feeds': 64,
    'hist_drop': 0.0,
    'hard_neg_weight': 0.0,
    'hard_neg_col': 'emb_hist_max',
    'lambda_weight': 0.0,
    'recency_tau': 0.0,
    'feed_focal': 0.0,
    'hist_trunc': 0.0,
    'rdrop': 0.0,
    'ndcg_weight': False,
    'pos_marg': False,
    'drop_rate': 0.0,
    'drop_warm': 0.25,
    'teacher_focal': 0.0,
    'teacher_focal_floor': 0.1,
}


def _num_emb_desc(ne: dict) -> str:
    if ne['num_emb'] == 'linear':
        return 'linear'
    if ne['num_emb'] == 'tokens':
        return (
            f'tokens dim {ne["tok_dim"]} layers {ne["tok_layers"]} heads {ne["tok_heads"]} '
            f'(ple bins {ne["num_bins"]} dim {ne["num_dim"]} per feature)'
        )
    what = 'bins' if ne['num_emb'] == 'ple' else 'freq'
    return f'{ne["num_emb"]} {what} {ne["num_bins"]} dim {ne["num_dim"]}' + (
        f' sigma {ne["num_sigma"]}' if ne['num_emb'] == 'plr' else ''
    )


def _pos_desc(po: dict) -> str:
    text = {'input': 'input + fills', 'tower': 'tower', 'none': 'none'}[po['pos_mode']]
    if po['pos_dropout']:
        text += f' dropout {po["pos_dropout"]:g}'
    if po['aux_weight']:
        text += f' | production-order head weight {po["aux_weight"]:g} depth {po["aux_depth"]}'
    if po.get('pos_end'):
        text += ' | tower input: distance to the last listed slot'
    return text


def _pos_tag(po: dict) -> str:
    """Variant-name part of the position settings; empty for the original model (position input, no aux head)."""
    tag = {'input': '', 'tower': '_tower', 'none': '_nopos'}[po['pos_mode']]
    if po['pos_dropout']:
        tag += f'_pd{po["pos_dropout"]:g}'
    if po['aux_weight']:
        tag += f'_aux{po["aux_weight"]:g}' + (
            '' if po['aux_depth'] == NN_TRAIN_DEFAULTS['aux_depth'] else f'd{po["aux_depth"]}'
        )
    if po.get('pos_end'):
        tag += '_pe'
    return tag


def _avg_desc(av: dict) -> str:
    from .nn.averaging import candidate_names

    names = candidate_names(av['ema_decays'], av['swa_starts'])
    if names == ['best', 'last'] and av['final'] == 'best':
        return 'best val-A-es checkpoint'
    return f'{av["final"]} (also scored: {", ".join(n for n in names if n != av["final"])})'


def _avg_tag(av: dict) -> str:
    """Variant-name part of the weight averaging; empty without it (the best checkpoint, as before)."""
    if not av['ema_decays'] and not av['swa_starts'] and av['final'] == 'best':
        return ''
    return '_wa' + ('' if av['final'] == 'best' else f'_{av["final"]}')


def _kd_tag(kd: dict) -> str:
    """Variant-name part of self-distillation; empty without it. Softmax labels: _kd<w>[t<T>]_<teacher>; affine: _kd<w>a<margin>_<teacher>."""
    if kd['kd_weight'] <= 0:
        return ''
    if kd['kd_transform'] == 'affine':
        return f'_kd{kd["kd_weight"]:g}a{kd["kd_margin"]:g}_{kd["teacher"]}'
    return (
        f'_kd{kd["kd_weight"]:g}'
        + ('' if kd['kd_temp'] == 1.0 else f't{kd["kd_temp"]:g}')
        + ('' if kd.get('kd_within', 1.0) == 1.0 else f'w{kd["kd_within"]:g}')
        + f'_{kd["teacher"]}'
    )


def _kd_labels_desc(kd: dict) -> str:
    if kd['kd_transform'] == 'affine':
        return f'affine labels margin {kd["kd_margin"]:g}'
    return f'T {kd["kd_temp"]:g}' + (
        '' if kd.get('kd_within', 1.0) == 1.0 else f', within-category KL x{kd["kd_within"]:g}'
    )


UNTAGGED_SETTINGS = ('d', 'layers', 'heads', 'dropout', 'lr', 'batch_feeds', 'epochs')


def _check_overwrite(path: Path, run: dict) -> None:
    """Refuse to overwrite the outputs of an earlier run of the same name that differs in a setting the name does not show (UNTAGGED_SETTINGS);
    a repeat with the same settings may overwrite. Keys missing from an old checkpoint are not compared."""
    if not path.exists():
        return
    from .nn.ranker import load_ranker_checkpoint

    old, _ = load_ranker_checkpoint(path)
    diff = {k: (old[k], v) for k, v in run.items() if k in old and old[k] != v}
    if diff:
        raise click.UsageError(
            f'{path.name} exists from a run with other settings that are not in the output name ('
            + ', '.join(f'{k} {a} there, {b} now' for k, (a, b) in diff.items())
            + '): give this run its own --label'
        )


def _mhm_tag(mh: dict) -> str:
    """Variant-name part of masked history modelling; empty without it."""
    if mh['mhm_weight'] <= 0:
        return ''
    return f'_mhm{mh["mhm_weight"]:g}' + (
        '' if mh['mhm_rate'] == NN_TRAIN_DEFAULTS['mhm_rate'] else f'r{mh["mhm_rate"]:g}'
    )


def _wd_tag(weight_decay: float) -> str:
    """Variant-name part of a non-default AdamW weight decay (dropout and d are not tagged: give such runs their own --label)."""
    return '' if weight_decay == NN_TRAIN_DEFAULTS['weight_decay'] else f'_wd{weight_decay:g}'


def _nn_train_cfg(nn: dict) -> dict:
    """nn-train defaults: built-in values overridden by the config's nn.train section (separate from the stage-A keys of nn)."""
    extra = set(nn.get('train', {})) - set(NN_TRAIN_DEFAULTS)
    if extra:
        raise click.UsageError(f'unknown nn.train keys in config: {sorted(extra)}')
    return {**NN_TRAIN_DEFAULTS, **nn.get('train', {})}


def _nn_cfg(cfg) -> dict:
    nn = {
        'out_dir': 'artifacts_nn',
        'max_len': 64,
        'd': 128,
        'n_layers': 2,
        'n_heads': 4,
        'files': 49,
        'users': 200_000,
        'epochs': 1,
        'batch_size': 256,
        'lr': 1e-3,
        'n_neg': 512,
        'type1_weight': 2.0,
        'seed': 0,
        'device': 'auto',
    }
    nn.update(cfg.nn)
    out = Path(nn['out_dir'])
    nn['out_dir'] = out if out.is_absolute() else (cfg.paths.artifacts.parent / out)
    return nn


def _train_sample_files(cfg, src_dir: Path) -> list[Path]:
    """The train sample of a feature table: its recorded file list, or the config sampler (same seed -> same files)."""
    split_dir = cfg.paths.split('train')
    listing = src_dir / 'train_sample_files.json'
    if listing.exists():
        return [split_dir / 'impressions' / n for n in json.loads(listing.read_text())]
    click.echo(f'{listing} missing; using the config sampler ({cfg.sample.train_files} files, seed {cfg.sample.seed})')
    return sample_train_files(split_dir, cfg.sample.train_files, cfg.sample.seed)


def _copy_listing(src: Path, dst: Path) -> None:
    f = src / 'train_sample_files.json'
    if f.exists() and not (dst / f.name).exists():
        (dst / f.name).write_text(f.read_text())


@main.command('nn-pretrain')
@click.option(
    '--files', type=int, default=None, help='train part files to read for histories (default: config nn.files)'
)
@click.option('--users', type=int, default=None, help='pretraining histories, one per user (default: config nn.users)')
@click.option('--epochs', type=int, default=None)
@click.option('--max-steps', type=int, default=None, help='stop early (smoke runs)')
@click.option('--reuse-store', is_flag=True, help='load artifacts_nn/histories_pretrain.npz instead of rebuilding it')
@click.pass_obj
def nn_pretrain(cfg, files, users, epochs, max_steps, reuse_store):
    """Stage A: build the pretraining history store from train and train the encoder (artifacts_nn/encoder.pt)."""
    from .nn.histories import HistoryStore, build_store, store_info, write_info
    from .nn.model import HistoryEncoder
    from .nn.pretrain import pretrain

    nn = _nn_cfg(cfg)
    out = nn['out_dir']
    out.mkdir(parents=True, exist_ok=True)
    store_path = out / 'histories_pretrain.npz'
    if reuse_store and store_path.exists():
        store = HistoryStore.load(store_path)
    else:
        split_dir = cfg.paths.split('train')
        part = sample_train_files(split_dir, files or nn['files'], nn['seed'])
        store = build_store(
            split_dir,
            part,
            nn['max_len'],
            one_per_user=True,
            max_rows=users or nn['users'],
            seed=nn['seed'],
            with_candidates=False,
        )
        store.save(store_path)
        write_info(out / 'histories_pretrain.json', {**store_info(store), 'files': [f.name for f in part]})
    model = HistoryEncoder(d=nn['d'], n_layers=nn['n_layers'], n_heads=nn['n_heads'], max_len=nn['max_len'])
    click.echo(f'encoder: {sum(p.numel() for p in model.parameters()):,} parameters; store {store_info(store)}')
    log = pretrain(
        store,
        model,
        out,
        epochs=epochs or nn['epochs'],
        batch_size=nn['batch_size'],
        lr=nn['lr'],
        n_neg=nn['n_neg'],
        type1_weight=nn['type1_weight'],
        device=nn['device'],
        seed=nn['seed'],
        max_steps=max_steps,
    )
    click.echo(f'saved {out / "encoder.pt"}; final loss {log[-1]["loss"] if log else float("nan")}')


@main.command('nn-encode')
@click.option('--split', type=click.Choice(['train', 'val', 'test']), required=True)
@click.option(
    '--from-artifacts',
    'src',
    default=None,
    help='artifact dir with train_sample_files.json (train) and feature tables (val: NDCG report)',
)
@click.pass_obj
def nn_encode(cfg, split, src):
    """Score every candidate of the split with the pretrained encoder -> artifacts_nn/nn_scores_{split}.parquet."""
    from .metrics import evaluate
    from .nn.encode import encode_candidates
    from .nn.histories import build_store
    from .nn.pretrain import load_encoder

    nn = _nn_cfg(cfg)
    src_dir = Path(src) if src else cfg.paths.artifacts
    split_dir = cfg.paths.split(split)
    if split == 'train':
        files = _train_sample_files(cfg, src_dir)
    else:
        files = impression_files(split_dir)
    t = time.time()
    store = build_store(
        split_dir, files, nn['max_len'], one_per_user=False, max_rows=None, seed=nn['seed'], with_candidates=True
    )
    model = load_encoder(nn['out_dir'] / 'encoder.pt', nn['device'])
    scores = encode_candidates(store, model)
    out = nn['out_dir'] / f'nn_scores_{split}.parquet'
    scores.write_parquet(out, compression='zstd')
    click.echo(f'{split}: {scores.shape} -> {out} in {time.time() - t:.0f}s')
    if split != 'test' and feature_table_exists(src_dir, split):
        frame = pl.read_parquet(feature_table(src_dir, split), columns=['feed_id', 'item_id', 'target', 'day'])
        joined = frame.join(
            scores.with_columns(
                pl.col('feed_id').cast(frame['feed_id'].dtype), pl.col('item_id').cast(frame['item_id'].dtype)
            ),
            on=['feed_id', 'item_id'],
            how='left',
        ).with_columns(pl.col('nn_cos').fill_null(0.0))
        m = evaluate(joined, joined['nn_cos'].to_numpy())
        click.echo(
            f'single-feature NDCG nn_cos on {split}: {m["ndcg"]:.4f} ± {m["se"]:.4f} '
            + ' '.join(f'{k}={v:.4f}' for k, v in m.items() if k.startswith('ndcg_day'))
        )


@main.command('attach-nn')
@click.option('--from-artifacts', 'src', required=True, help='artifact dir with the feature tables to extend')
@click.option('--split', 'splits', multiple=True, default=['train', 'val', 'test'], show_default=True)
@click.pass_obj
def attach_nn_cmd(cfg, src, splits):
    """Join nn_scores_{split} to the feature tables of --from-artifacts -> config artifacts (feature version ending in 'n')."""
    from .nn.encode import attach_nn

    nn = _nn_cfg(cfg)
    cfg.paths.artifacts.mkdir(parents=True, exist_ok=True)
    _copy_listing(Path(src), cfg.paths.artifacts)
    for split in splits:
        name = 'features_train_sample.parquet' if split == 'train' else f'features_{split}.parquet'
        t = time.time()
        frame = attach_nn(
            pl.read_parquet(feature_table(Path(src), split)),
            pl.read_parquet(nn['out_dir'] / f'nn_scores_{split}.parquet'),
        )
        frame.write_parquet(cfg.paths.artifacts / name, compression='zstd')
        click.echo(
            f'{split}: {frame.shape} nn_cos nonzero {float((frame["nn_cos"] != 0).mean()):.3f} -> {cfg.paths.artifacts / name} in {time.time() - t:.0f}s'
        )


@main.command('nn-feeds')
@click.option('--split', type=click.Choice(['train', 'val', 'test']), required=True)
@click.option(
    '--from-artifacts', 'src', required=True, help='artifact dir with the feature tables (e.g. artifacts_v1s)'
)
@click.option(
    '--x-dtype',
    type=click.Choice(['float16', 'uint8']),
    default='float16',
    show_default=True,
    help='dtype of the encoded features: uint8 halves the store (codes round(255 v), read back as v +- 1/510) - for a train store '
    'with every candidate (247 M rows: 17.8 GB instead of 35.6 GB)',
)
@click.option(
    '--edges-from',
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help='train: encode with these quantile edges (quantile_edges.npz of another nn out_dir) instead of fitting new ones - the '
    'models of that dir (teacher members) then see the same codes; copied to this out_dir',
)
@click.option(
    '--drop-features',
    is_flag=True,
    help='delete the feature table of --from-artifacts once the store is built in memory, before it is written: the disk then '
    'holds the table or the store, never both (every train candidate: ~37 + ~28 GB). If the write fails, the table is rebuilt',
)
@click.pass_obj
def nn_feeds(cfg, split, src, x_dtype, edges_from, drop_features):
    """Stage B0: encode a feature table into a feed store -> artifacts_nn/feeds_{split}.npz (train also fits the quantile encoder)."""
    from .nn.encoding import QuantileEncoder
    from .nn.feeds import build_feed_store, store_summary, write_summary

    nn = _nn_cfg(cfg)
    out = nn['out_dir']
    out.mkdir(parents=True, exist_ok=True)
    src_dir = Path(src)
    split_dir = cfg.paths.split(split)
    if edges_from is not None and split != 'train':
        raise click.UsageError("--edges-from is for train (val / test always use the out_dir's quantile_edges.npz)")
    if split == 'train':
        files, table = _train_sample_files(cfg, src_dir), feature_table(src_dir, 'train')
        encoder = QuantileEncoder.load(edges_from) if edges_from is not None else None
    else:
        files, table = impression_files(split_dir), feature_table(src_dir, split)
        encoder = QuantileEncoder.load(out / 'quantile_edges.npz')
    store, encoder = build_feed_store(
        table, split_dir, files, encoder, n_bins=int(nn.get('n_bins', 128)), x_dtype=x_dtype
    )
    if split == 'train':
        encoder.save(out / 'quantile_edges.npz')
    if drop_features:
        import shutil

        from .data import PARTS_SUFFIX

        paths = table if isinstance(table, list) else [table]
        for d in {q.parent for q in paths if q.parent.name.endswith(PARTS_SUFFIX)}:
            shutil.rmtree(d)
        for q in paths:
            q.unlink(missing_ok=True)
        free = shutil.disk_usage(out).free / 2**30
        click.echo(
            f'feature table of {src_dir} ({split}) deleted before the store is written (--drop-features): free disk {free:.0f} GB'
        )
    store.save(out / f'feeds_{split}.npz')
    write_summary(out / f'feeds_{split}.json', store_summary(store))
    from .nn.memory import memory_report

    click.echo(f'{split}: {store_summary(store)} -> {out / f"feeds_{split}.npz"} | {memory_report()}')


@main.command('nn-hist')
@click.option('--split', type=click.Choice(['train', 'val', 'test']), required=True)
@click.option('--from-artifacts', 'src', required=True, help='artifact dir with train_sample_files.json (train)')
@click.option(
    '--event-types',
    type=int,
    multiple=True,
    help='target events: these history event types (e.g. --event-types 1 --event-types 3)',
)
@click.option(
    '--event-sources',
    type=int,
    multiple=True,
    help='target events: these history event sources (e.g. --event-sources 1)',
)
@click.option(
    '--fill',
    type=click.Choice(['strict', 'priority']),
    default='strict',
    show_default=True,
    help='strict: the window holds target events only; priority: target events first, the most recent other events fill the rest',
)
@click.option(
    '--max-len',
    type=int,
    default=None,
    help='history window in events (default: config nn.max_len); a non-default window adds _l<max_len> to the default suffix',
)
@click.option(
    '--suffix',
    default=None,
    help='store name suffix: hist_{split}{suffix}.npz (default: _<filter tag>_l<max_len>, the parts that apply; e.g. _t1-3_p, _l128)',
)
@click.pass_obj
def nn_hist(cfg, split, src, event_types, event_sources, fill, max_len, suffix):
    """Stage B: history tokens for the feeds of feeds_{split}.npz (same order) -> artifacts_nn/hist_{split}{suffix}.npz.
    With --event-types / --event-sources the window is filled by target events (nn/histories.py HistoryFilter); the filter
    is recorded in the store's json and nn-train checks that train/val/test stores carry the same one."""
    from .nn.histories import HistoryFilter, build_store, store_info, write_info
    from .nn.memory import memory_report

    keep = (
        HistoryFilter(tuple(event_types) or None, tuple(event_sources) or None, fill)
        if (event_types or event_sources)
        else None
    )
    if keep is None and fill != 'strict':
        raise click.UsageError('--fill applies to a filter: give --event-types and/or --event-sources')
    nn = _nn_cfg(cfg)
    max_len = nn['max_len'] if max_len is None else max_len
    if not 1 <= max_len <= 256:
        raise click.UsageError(f'--max-len must be in [1, 256] (the data keeps 256 events), got {max_len}')
    if suffix is None:
        suffix = _hist_suffix(keep, max_len, nn['max_len'])
    out = nn['out_dir']
    with np.load(out / f'feeds_{split}.npz') as z:
        feed_ids = z['feed_id']
    split_dir = cfg.paths.split(split)
    files = _train_sample_files(cfg, Path(src)) if split == 'train' else impression_files(split_dir)
    store = build_store(
        split_dir, files, max_len, one_per_user=False, max_rows=None, seed=nn['seed'], with_candidates=False, keep=keep
    )
    store = store.aligned_to(feed_ids)
    name = f'hist_{split}{suffix}'
    store.save(out / f'{name}.npz')
    write_info(out / f'{name}.json', {**store_info(store), 'filter': None if keep is None else keep.describe()})
    click.echo(
        f'{split}: {store_info(store)} filter {keep.tag if keep else "none"} -> {out / f"{name}.npz"} | {memory_report()}'
    )


EXTRA_KINDS = ('sp', 'v5', 'st', 'cv', 's2', 'sw')


ST_KINDS = {'st': ('past', False), 's2': ('both', True), 'sw': ('past', True)}


@main.command('extra-build')
@click.option(
    '--kind',
    type=click.Choice(EXTRA_KINDS),
    required=True,
    help='sp: causal split popularity (extras/split_pop.py); v5: history-interaction features (extras/interactions.py); '
    'st: item statistics, train with a random 3-9 day lag (extras/stale_stats.py); cv: co-engagement of items in '
    'train history snapshots, train time-safe per day (extras/covis.py); s2: the st statistics with a TWO-SIDED window '
    'on train (days <= day - lag and days >= day + lag) plus the column win = share of the train days inside the '
    'window (val / test: the st values + win; check with s2-gate first); sw: the st statistics + win alone',
)
@click.option('--split', type=click.Choice(['train', 'val', 'test']), required=True)
@click.option(
    '--from-artifacts',
    'src',
    default=None,
    help='artifact dir with train_sample_files.json of the NN train store (v5 train)',
)
@click.option('--workers', type=int, default=8, show_default=True, help='v5: worker processes')
@click.option(
    '--partitions',
    type=int,
    default=31,
    show_default=True,
    help='sp train: pseudo-splits (train feeds per day / test feeds per day)',
)
@click.option(
    '--window-days',
    type=int,
    default=4,
    show_default=True,
    help='sp train: days per pseudo-split window (test spans 4 days)',
)
@click.option(
    '--tag',
    default=None,
    help='st val: stale = statistics as of day + 4 (the age they have on test); with --cutoff-day: the '
    'name of that version (e.g. c2); with --stats-dir alone: a control version',
)
@click.option(
    '--cutoff-day',
    type=int,
    default=None,
    help='st / cv on val or test: train data of days <= this day only - the split as if train had ended then (stage N: val with '
    'the coverage the blocks have on test); needs --tag',
)
@click.option(
    '--stats-dir',
    'stats_dir',
    type=click.Path(path_type=Path),
    default=None,
    help='st: an item statistics dir (item_day / cat_day / scan.json) to read instead of <nn out_dir>/extra_src/item_stats; it '
    'is never scanned. A scan.json with "splits" (a scan restricted to the items of those splits) is refused for other '
    'splits. Without --cutoff-day a --tag then names a control version (stage N: the own block rebuilt from these stats)',
)
@click.option(
    '--count-files',
    type=click.Choice(['all', 'store']),
    default='all',
    show_default=True,
    help="sp train: count over every train file (the run) or only the store's train files (smoke tests on small stores)",
)
@click.option(
    '--cv-days',
    default='20708,20709,20710,20713,20714,20715',
    show_default=True,
    help='cv train: train days whose store feeds get the block (comma list or lo:hi); other days are missing',
)
@click.option(
    '--cv-lag', type=int, default=5, show_default=True, help='cv train: matrix of snapshots with day <= feed day - lag'
)
@click.option(
    '--cv-passes',
    type=int,
    default=None,
    help='cv: passes (pairs partitioned by candidate); default train 16, val / test 4',
)
@click.pass_obj
def extra_build(
    cfg,
    kind,
    split,
    src,
    workers,
    partitions,
    window_days,
    tag,
    cutoff_day,
    stats_dir,
    count_files,
    cv_days,
    cv_lag,
    cv_passes,
):
    """Stage K sources: parquet parts (feed_id, item_id, columns) for every row of the NN store feeds_{split}.npz ->
    <nn out_dir>/extra_src/<kind>_<split>[_<tag>]/. Encode them with nn-extra-encode."""
    nn = _nn_cfg(cfg)
    out = nn['out_dir']
    dst = out / 'extra_src' / f'{kind}_{split}{f"_{tag}" if tag else ""}'
    split_dir = cfg.paths.split(split)
    t0 = time.time()
    if cutoff_day is not None:
        if kind not in ('st', 'cv') or split == 'train' or not tag or tag == 'stale':
            raise click.UsageError(
                '--cutoff-day applies to --kind st / cv on val / test, with a --tag naming the version (not stale)'
            )
    elif (
        tag
        and not (kind == 'st' and split == 'val' and tag == 'stale')
        and not (kind == 'st' and split != 'train' and stats_dir is not None and tag != 'stale')
    ):
        raise click.UsageError(
            '--tag stale applies to --kind st --split val only (other tags need --cutoff-day, or --stats-dir for a control)'
        )
    if stats_dir is not None:
        if kind not in ST_KINDS:
            raise click.UsageError('--stats-dir applies to --kind st (s2, sw) only')
        if not (Path(stats_dir) / 'scan.json').exists():
            raise click.UsageError(f'--stats-dir {stats_dir} has no scan.json (it is never scanned)')
        scope = json.loads((Path(stats_dir) / 'scan.json').read_text()).get('splits')
        if scope is not None and split not in scope:
            raise click.UsageError(f'--stats-dir {stats_dir} holds the items of {scope} only, not of {split}')
    if kind == 'cv':
        from .extras.covis import build_split as build_cv_split, build_train as build_cv_train

        dst.mkdir(parents=True, exist_ok=True)
        for old in dst.glob('*.parquet'):
            old.unlink()
        train_files = impression_files(cfg.paths.split('train'))
        if split == 'train':
            if ':' in cv_days:
                lo, hi = (int(v) for v in cv_days.split(':'))
                days = list(range(lo, hi + 1))
            else:
                days = [int(v) for v in cv_days.split(',') if v.strip()]
            with np.load(out / 'feeds_train.npz') as z:
                keys = pl.DataFrame(
                    {
                        'feed_id': np.repeat(z['feed_id'], np.diff(z['offsets'])).astype(np.int64),
                        'item_id': z['item_id'].astype(np.int64),
                    }
                )
            res = build_cv_train(keys, train_files, days, cv_lag, passes=cv_passes or 16, log=click.echo)
        else:
            res = build_cv_split(
                impression_files(split_dir), train_files, passes=cv_passes or 4, cutoff_day=cutoff_day, log=click.echo
            )
        bounds = np.linspace(0, res.height, 17).astype(int)
        for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
            if b > a:
                res.slice(a, b - a).write_parquet(dst / f'part-{i:02d}.parquet')
        present = res['n20'].is_not_null()
        click.echo(
            f'cv {split}: {res.height:,} rows, block present on {present.mean():.1%}; n20 > 0 on '
            f'{(res.filter(present)["n20"] > 0).mean():.1%} of the rows with the block'
        )
    elif kind == 'sp':
        from .extras.split_pop import split_counts, train_counts

        dst.mkdir(parents=True, exist_ok=True)
        if split == 'train':
            with np.load(out / 'feeds_train.npz') as z:
                keep = pl.DataFrame(
                    {
                        'feed_id': np.repeat(z['feed_id'], np.diff(z['offsets'])).astype(np.int64),
                        'item_id': z['item_id'].astype(np.int64),
                    }
                )
            if count_files == 'store' and src is None:
                raise click.UsageError(
                    "--count-files store needs --from-artifacts (the store's train_sample_files.json)"
                )
            files = impression_files(split_dir) if count_files == 'all' else _train_sample_files(cfg, Path(src))
            train_counts(files, keep, dst, partitions=partitions, window_days=window_days, log=click.echo)
        else:
            split_counts(impression_files(split_dir)).write_parquet(dst / 'part-00.parquet')
    elif kind == 'v5':
        from .extras.interactions import build_split as build_v5, fit_transitions

        aux_path = out / 'extra_src' / 'v5_aux.npz'
        if not aux_path.exists():
            aux_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(aux_path, **fit_transitions(impression_files(cfg.paths.split('train'))[:12]))
        with np.load(aux_path) as z:
            aux = {k: z[k] for k in z.files}
        if split == 'train':
            if src is None:
                raise click.UsageError(
                    '--kind v5 --split train needs --from-artifacts (the train_sample_files.json of the store)'
                )
            files, max_neg = _train_sample_files(cfg, Path(src)), cfg.sample.max_negatives
        else:
            files, max_neg = impression_files(split_dir), None
        build_v5(split_dir, files, dst, aux, max_neg, cfg.sample.seed, workers, log=click.echo)
    else:
        from .extras.stale_stats import build as build_st, build_stats_dir

        st = getattr(cfg, 'stats', None) or {}
        curve = Path(st.get('ctr_curve', 'artifacts/ctr_curve.json'))
        curve = curve if curve.is_absolute() else (cfg.paths.artifacts.parent / curve)
        stats_dir = Path(stats_dir) if stats_dir is not None else out / 'extra_src' / 'item_stats'
        click.echo(
            f'item stats {stats_dir}: '
            + str(build_stats_dir(out, stats_dir, cfg.paths.split('train'), curve, log=click.echo))
        )
        direction, win = ST_KINDS[kind]
        build_st(
            out,
            split,
            stats_dir,
            dst,
            float(st.get('half_life_days', 3.0)),
            float(st.get('smoothing', 20.0)),
            random_lag=split == 'train',
            day_shift=4 if tag == 'stale' else 0,
            cutoff_day=cutoff_day,
            log=click.echo,
            **({} if kind == 'st' else {'direction': direction, 'win': win}),
        )
    click.echo(f'extra-build {kind} {split}{f" {tag}" if tag else ""} -> {dst} in {time.time() - t0:.0f}s')


@main.command('s2-gate')
@click.option(
    '--feeds', 'sample_feeds', type=int, default=20_000, show_default=True, help='sample of the eligible train feeds'
)
@click.option(
    '--min-days',
    type=int,
    default=4,
    show_default=True,
    help='a train feed is eligible when its past and its future window (own st lag) both span >= this many train calendar days',
)
@click.option(
    '--tolerance',
    type=float,
    default=0.15,
    show_default=True,
    help="fair: the future side's AUC excess over 0.5 within this share of the past side's (it_ctr_exp)",
)
@click.option('--seed', type=int, default=0, show_default=True)
@click.option(
    '--stats-dir',
    'stats_dir',
    type=click.Path(path_type=Path),
    default=None,
    help="item statistics dir (item_day / cat_day / scan.json) covering the train store's items; default "
    '<nn out_dir>/extra_src/item_stats (written by extra-build --kind st / s2 / sw; never scanned here)',
)
@click.pass_obj
def s2_gate(cfg, sample_feeds, min_days, tolerance, seed, stats_dir):
    """Gate of the block s2 (extras/stale_stats.py side_gate; CPU, minutes): on a sample of train feeds with >= --min-days train days
    on both sides of their lag, the within-feed AUC of the click for it_ctr_exp and it_n computed from the PAST side only against the
    FUTURE side only. Rule (it_ctr_exp; it_n is information): future within +-15% of past (ratio of the AUC excess over 0.5) -> s2
    is a fair emulation of test conditions; otherwise only the `win` column should be added (extra-build --kind sw). Exit code 0
    fair, 1 not fair, 2 no inputs."""
    from .extras.stale_stats import side_gate

    out = _nn_cfg(cfg)['out_dir']
    st = getattr(cfg, 'stats', None) or {}
    stats_dir = Path(stats_dir) if stats_dir is not None else out / 'extra_src' / 'item_stats'
    missing = [
        str(p)
        for p in (
            out / 'feeds_train.npz',
            stats_dir / 'scan.json',
            stats_dir / 'item_day.parquet',
            stats_dir / 'cat_day.parquet',
        )
        if not p.exists()
    ]
    scope = json.loads((stats_dir / 'scan.json').read_text()).get('splits') if not missing else None
    if missing or (scope is not None and 'train' not in scope):
        click.echo(
            f'[s2-gate] missing inputs: {missing or f"{stats_dir} holds the items of {scope} only, not of train"} (the item statistics '
            f'come from extra-build --kind s2 --split val, which scans train once, or --stats-dir)'
        )
        raise SystemExit(2)
    if sample_feeds < 1 or min_days < 1 or tolerance <= 0:
        raise click.UsageError('need --feeds >= 1, --min-days >= 1, --tolerance > 0')
    try:
        res = side_gate(
            out,
            stats_dir,
            float(st.get('half_life_days', 3.0)),
            float(st.get('smoothing', 20.0)),
            sample_feeds=sample_feeds,
            min_days=min_days,
            tolerance=tolerance,
            seed=seed,
            log=lambda m: click.echo(f'[s2-gate] {m}'),
        )
    except ValueError as e:
        click.echo(f'[s2-gate] {e}')
        raise SystemExit(2)
    raise SystemExit(0 if res['ok'] else 1)


@main.command('nn-extra-encode')
@click.option('--name', required=True, help='block name: columns x_<name>_*, files xext_{split}_<name>.npz')
@click.option(
    '--source',
    'sources',
    multiple=True,
    help='<split>=<dir or parquet>; repeat for train (required: fits the edges), val, test',
)
@click.option(
    '--tagged',
    'tagged',
    multiple=True,
    help='<split>:<tag>=<dir or parquet>: an evaluation version (e.g. val:stale=...)',
)
@click.option(
    '--reuse-edges',
    is_flag=True,
    help="encode only the --tagged versions, with the block's saved train edges (no --source; the untagged files and the edges "
    "stay as they are) - e.g. stage N's val versions after the train sources were dropped",
)
@click.option(
    '--drop-sources',
    is_flag=True,
    help='delete the source parquet dirs after a successful encode (they can be rebuilt)',
)
@click.pass_obj
def nn_extra_encode(cfg, name, sources, tagged, reuse_edges, drop_sources):
    """Align extra columns to the NN stores (feeds_{split}.npz row order, matched on feed_id + item_id), quantile-encode them with edges
    fitted on train and write xext_{split}_<name>[_<tag>].npz next to the stores (nn/extra.py)."""
    import shutil

    from .nn.extra import encode_extra, encode_tagged

    if reuse_edges and (sources or not tagged):
        raise click.UsageError('--reuse-edges encodes --tagged versions only: give --tagged, no --source')
    if not reuse_edges and not sources:
        raise click.UsageError('--source train=... is required (it fits the edges); or --reuse-edges with --tagged')

    def files_of(spec: str) -> tuple[str, list[Path]]:
        key, _, path = spec.partition('=')
        p = Path(path)
        fs = sorted(p.glob('*.parquet')) if p.is_dir() else [p]
        if not key or not fs:
            raise click.UsageError(f'bad source {spec!r}: expected <split>=<dir with parquet files | parquet>')
        return key, fs

    nn = _nn_cfg(cfg)
    src = dict(files_of(s) for s in sources)
    tags = dict(files_of(s) for s in tagged)
    t0 = time.time()
    info = encode_tagged(nn['out_dir'], name, tags) if reuse_edges else encode_extra(nn['out_dir'], name, src, tags)
    click.echo(
        f'{name}{" (saved train edges)" if reuse_edges else ""}: {len(info["columns"])} columns ({len(info.get("na_columns", []))} missing indicators) -> {list(info["splits"])} '
        f'in {time.time() - t0:.0f}s'
    )
    for split, s in info['splits'].items():
        worst = sorted(s['missing_share'].items(), key=lambda kv: -kv[1])[:3]
        click.echo(f'  {split}: {s["rows"]:,} rows, most missing {", ".join(f"{c} {v:.3f}" for c, v in worst)}')
    if drop_sources:
        for spec in list(sources) + list(tagged):
            p = Path(spec.partition('=')[2])
            if p.is_dir():
                shutil.rmtree(p)


@main.command('cvb-build')
@click.option('--split', type=click.Choice(['train', 'val', 'test']), required=True)
@click.option(
    '--hist-suffix',
    default='',
    help='the history store hist_{split}<suffix>.npz whose window the bias indexes (no event filter)',
)
@click.option(
    '--cv-days',
    default='20708,20709,20710,20713,20714,20715',
    show_default=True,
    help="train: days whose store rows get pairs - the cv block's days (comma list or lo:hi); other rows get none (bias 0)",
)
@click.option(
    '--cv-lag',
    type=int,
    default=5,
    show_default=True,
    help="train: matrix of snapshots with day <= feed day - lag (the cv block's)",
)
@click.option(
    '--cv-passes',
    type=int,
    default=None,
    help='passes (pairs partitioned by candidate); default train 24, val / test 4',
)
@click.option('--window', type=int, default=None, help="co-occurrence window in events (default: the cv block's, 50)")
@click.pass_obj
def cvb_build(cfg, split, hist_suffix, cv_days, cv_lag, cv_passes, window):
    """Stage V: the co-visitation attention bias of the NN store feeds_{split}.npz -> <nn out_dir>/cvb_{split}<hist suffix>.npz (+ .json).
    For every store row (candidate b) and every event a of its feed's history window that links to b in other people's train history
    snapshots - the cv block's matrix and leak rules (extras/covis.py) - the channels of nn/attn_bias.py; nn-train --cv-bias reads it."""
    from .extras.covis import WINDOW, build_split_pairs, build_train_pairs
    from .nn.attn_bias import build_csr, cvb_path, save_cvb
    from .nn.distill import store_fingerprint
    from .nn.memory import memory_report

    out = _nn_cfg(cfg)['out_dir']
    window = WINDOW if window is None else int(window)
    if window < 1:
        raise click.UsageError('--window must be >= 1 event')
    hpath = out / f'hist_{split}{hist_suffix}.npz'
    if not hpath.exists():
        raise click.UsageError(f"{hpath} not found: the bias indexes that history store's window (nn-hist)")
    hinfo = json.loads(hpath.with_suffix('.json').read_text()) if hpath.with_suffix('.json').exists() else {}
    if hinfo.get('filter') is not None:
        raise click.UsageError(
            f'{hpath.name} was built with the event filter {hinfo["filter"]}: the bias pairs index the unfiltered window'
        )
    if 'max_len' in hinfo:
        max_len = int(hinfo['max_len'])
    else:
        with np.load(hpath) as z:
            max_len = int(z['tok'].shape[1])
    with np.load(out / f'feeds_{split}.npz') as z:
        fid, off, iid = z['feed_id'].astype(np.int64), z['offsets'].astype(np.int64), z['item_id'].astype(np.int64)
    t0 = time.time()
    train_files = impression_files(cfg.paths.split('train'))
    meta = {'split': split, 'hist_suffix': hist_suffix, 'window': window, 'max_len': max_len}
    if split == 'train':
        if ':' in cv_days:
            lo, hi = (int(v) for v in cv_days.split(':'))
            days = list(range(lo, hi + 1))
        else:
            days = [int(v) for v in cv_days.split(',') if v.strip()]
        keys = pl.DataFrame({'feed_id': np.repeat(fid, np.diff(off)), 'item_id': iid})
        pairs, got = build_train_pairs(
            keys, train_files, days, cv_lag, max_len, window, passes=cv_passes or 24, log=click.echo
        )
        del keys
        meta.update({'days': got, 'lag': int(cv_lag)})
    else:
        pairs = build_split_pairs(
            impression_files(cfg.paths.split(split)),
            train_files,
            max_len,
            window,
            passes=cv_passes or 4,
            log=click.echo,
        )
    cvb, info = build_csr(pairs, fid, off, iid, max_len)
    del pairs
    meta.update({**info, 'seconds': round(time.time() - t0)})
    dst = cvb_path(out, split, hist_suffix)
    save_cvb(dst, cvb, store_fingerprint(fid, off, iid), meta)
    click.echo(
        f'cvb-build {split}: {info["entries"]:,} linked (row, event) entries on {info["rows_with_links"]:,} of {info["store_rows"]:,} store '
        f'rows ({info["share_rows_with_links"]:.1%}; {info["entries_per_linked_row"]:.2f} per linked row), window {max_len} -> {dst} in '
        f'{time.time() - t0:.0f}s | {memory_report()}'
    )


def _fate_frame(store, values: np.ndarray, names: list[str]) -> pl.DataFrame:
    """(feed_id, item_id, fate_<channel>...) per store row: the item-fate heads' outputs (logits / standardised values)."""
    feed_of_row = np.repeat(store.feed_id, np.diff(store.offsets))
    return pl.DataFrame(
        {
            'feed_id': feed_of_row,
            'item_id': store.item_id,
            **{f'fate_{n}': values[:, k].astype(np.float32) for k, n in enumerate(names)},
        }
    )


@main.command('fate-build')
@click.option(
    '--split',
    type=click.Choice(['train']),
    default='train',
    show_default=True,
    help="only train: the targets are the item's future INSIDE train (val / test futures are never read)",
)
@click.option(
    '--channels',
    default=None,
    help='comma list of <alive|expo|f5d>_<lo>_<hi> windows in covered days (default: extras/item_fate.py DEFAULT_CHANNELS)',
)
@click.option(
    '--min-gap-hours',
    type=float,
    default=6.0,
    show_default=True,
    help='stretches without any feed longer than this are cut out of the clock (train: one 48 h gap, 15-16 Sep)',
)
@click.pass_obj
def fate_build(cfg, split, channels, min_gap_hours):
    """Stage Y: item-fate targets of every row of the NN store feeds_train.npz -> <nn out_dir>/fate_train.npz (+ .json): whether the item is
    shown to another person within (lo, hi] covered days after the feed, how often, and how its f5 changes (extras/item_fate.py) -
    auxiliary training targets of nn-train --fate-weight. Reads every train impression file (the item's later impressions may sit in
    any of them); windows that end after train are left missing."""
    from .extras.item_fate import DEFAULT_CHANNELS, Channel, build_store_fate

    out = _nn_cfg(cfg)['out_dir']
    if not (out / f'feeds_{split}.npz').exists():
        raise click.UsageError(f'{out / f"feeds_{split}.npz"} not found (nn-feeds --split {split})')
    try:
        chans = (
            DEFAULT_CHANNELS if channels is None else tuple(Channel.parse(c) for c in channels.split(',') if c.strip())
        )
    except ValueError as e:
        raise click.UsageError(str(e)) from e
    if len({c.name for c in chans}) != len(chans) or not chans:
        raise click.UsageError(f'--channels: give distinct channels, got {[c.name for c in chans]}')
    if min_gap_hours <= 0:
        raise click.UsageError('--min-gap-hours must be > 0')
    files = impression_files(cfg.paths.split(split))
    click.echo(
        f'fate-build {split}: {len(files)} impression files, channels {[c.name for c in chans]}, gaps > {min_gap_hours:g} h cut'
    )
    build_store_fate(out, files, split, chans, int(round(min_gap_hours * 3600)), log=click.echo)


@main.command('nxt-build')
@click.option(
    '--split',
    type=click.Choice(['train']),
    default='train',
    show_default=True,
    help="only train: the targets are the person's next items INSIDE train (val / test futures are never read)",
)
@click.option(
    '--k',
    'k_new',
    type=int,
    default=8,
    show_default=True,
    help='oldest novel new events after the feed that make the target',
)
@click.option(
    '--sig',
    type=int,
    default=3,
    show_default=True,
    help="alignment: the feed's newest events found contiguous in the later history",
)
@click.pass_obj
def nxt_build(cfg, split, k_new, sig):
    """Stage Q: next-novel-item targets of every feed of the NN store feeds_train.npz -> <nn out_dir>/next_train.npz (+ .json): the
    direction (normalised mean unit embedding) of the oldest up to K items the person touched after the feed - from the history of the
    person's next train feed, items of the feed's own history and candidates excluded (extras/next_item.py) - auxiliary targets of
    nn-train --nxt-weight. Reads every train impression file (the next feed may sit in any of them)."""
    from .extras.next_item import build_store_next

    out = _nn_cfg(cfg)['out_dir']
    if not (out / f'feeds_{split}.npz').exists():
        raise click.UsageError(f'{out / f"feeds_{split}.npz"} not found (nn-feeds --split {split})')
    if k_new < 1 or sig < 1:
        raise click.UsageError('--k and --sig must be >= 1')
    files = impression_files(cfg.paths.split(split))
    click.echo(f'nxt-build {split}: {len(files)} impression files, k {k_new}, sig {sig}')
    build_store_next(out, files, cfg.paths.split(split), split, k_new, sig, log=click.echo)


@main.command('sid-build')
@click.option(
    '--levels', type=int, default=4, show_default=True, help='residual k-means levels (the length of the code tuple)'
)
@click.option(
    '--k',
    'k_codes',
    type=int,
    default=256,
    show_default=True,
    help='codes per level (spring semantic IDs are 4 x 1024: pass --k 1024; stored as uint16 above 256)',
)
@click.option(
    '--min-count',
    type=int,
    default=3,
    show_default=True,
    help='train rows an item needs for its own index (the vocabulary)',
)
@click.option(
    '--sample', type=int, default=2_000_000, show_default=True, help='train vectors the codebooks are fitted on'
)
@click.option('--iters', type=int, default=25, show_default=True, help='k-means iterations per level')
@click.option('--seed', type=int, default=0, show_default=True)
@click.option(
    '--split',
    'splits',
    type=click.Choice(['train', 'val', 'test']),
    multiple=True,
    default=['train', 'val', 'test'],
    show_default=True,
    help='stores to encode (train is always encoded: it fits the codebooks and the vocabulary)',
)
@click.option(
    '--device', default='cpu', show_default=True, help='torch device of the k-means matmuls (cuda when there)'
)
@click.pass_obj
def sid_build(cfg, levels, k_codes, min_count, sample, iters, seed, splits, device):
    """Stage S (roadmap B3): semantic-ID codes of every embedding-table row and the frequent-item index of every row of the NN stores
    feeds_{split}.npz -> <nn out_dir>/sid_codebooks.npz, sid_{split}.npz, sid.json (extras/semantic_id.py) - the inputs of nn-train
    --sid-levels / --sid-items. Codebooks and vocabulary come from train only; val / test are encoded with them."""
    from .extras.semantic_id import build_store_sid

    out = _nn_cfg(cfg)['out_dir']
    splits = tuple(dict.fromkeys(('train',) + tuple(splits)))
    for s in splits:
        if not (out / f'feeds_{s}.npz').exists():
            raise click.UsageError(f'{out / f"feeds_{s}.npz"} not found (nn-feeds --split {s})')
    if levels < 1 or not 2 <= k_codes <= 65536 or min_count < 1 or sample < k_codes or iters < 1:
        raise click.UsageError('need --levels >= 1, 2 <= --k <= 65536, --min-count >= 1, --sample >= k, --iters >= 1')
    click.echo(
        f'sid-build: {levels} levels x {k_codes} codes, vocabulary of items with >= {min_count} train rows, sample {sample:,}, '
        f'{iters} iterations, seed {seed}, splits {list(splits)}, device {device}'
    )
    build_store_sid(out, splits, levels, k_codes, min_count, sample, iters, seed, device, log=click.echo)


@main.command('fm-train')
@click.option(
    '--out', 'out_dir', type=click.Path(path_type=Path), default=Path('artifacts/future_model'), show_default=True
)
@click.option(
    '--cache',
    'cache_dir',
    type=click.Path(path_type=Path),
    default=Path('artifacts/future_model_cache'),
    show_default=True,
    help='per-world feature matrices (reused across variants with the same rate / seed / negative share)',
)
@click.option(
    '--rate',
    type=int,
    default=75,
    show_default=True,
    help='training worlds = train feeds with feed_id %% rate == w (1/75 matches the item re-show curve of test, I252)',
)
@click.option('--worlds', type=int, default=48, show_default=True, help='training worlds 0 .. worlds-1')
@click.option('--valid-worlds', type=int, default=2, show_default=True, help='early-stopping worlds after them')
@click.option(
    '--report-worlds',
    default='70,71,72,73',
    show_default=True,
    help='full worlds (every row) for the within-feed report',
)
@click.option(
    '--features',
    'fset',
    type=click.Choice(['v1', 'v1res', 'v2', 'own', 'v3', 'own3', 'vt']),
    default='v3',
    show_default=True,
    help="v1 = the I252 model's columns; v1res = v1 with the raw future f5 changes replaced by their differences against the "
    'hourly background (I261); v2 = + the first f5 change and its feed context (I254); own = without the standard FM '
    'future columns (refresh-event family + feed context + observed hours only); v3 / own3 = + the hourly f5 '
    'background (changes against similar items at the same time, I255)',
)
@click.option(
    '--horizons',
    type=click.Choice(['uniform', 'test']),
    default='test',
    show_default=True,
    help="training horizon draw: uniform up to 4 d (I252 / I254) or the test feeds' own readable futures (I255)",
)
@click.option(
    '--build/--no-build',
    default=True,
    show_default=True,
    help='--no-build: fit on the cache as it is (no rebuild check)',
)
@click.option(
    '--neg-keep', type=float, default=0.08, show_default=True, help='share of negative rows kept (every click is kept)'
)
@click.option('--num-leaves', type=int, default=63, show_default=True)
@click.option(
    '--learner',
    type=click.Choice(['lightgbm', 'catboost']),
    default='lightgbm',
    show_default=True,
    help='catboost: the same B / A pair with symmetric trees (fm_*.cbm), a member for an ensemble of learners',
)
@click.option('--seed', type=int, default=0, show_default=True)
@click.option(
    '--rounds',
    type=int,
    default=None,
    help="cap on boosting rounds (default: the learner's own, 4000 for lightgbm). Early stopping decides the real number; the "
    'cap is echoed in the model file, so the stored v1 model (fitted when the cap was 3000) is byte-identical only with '
    '--rounds 3000 (solution/REPRODUCE.md, 5.4)',
)
@click.pass_obj
def fm_train(
    cfg,
    out_dir,
    cache_dir,
    rate,
    worlds,
    valid_worlds,
    report_worlds,
    fset,
    horizons,
    build,
    neg_keep,
    num_leaves,
    learner,
    seed,
    rounds,
):
    """Future model (future_model.py, ): build (or reuse) the density-matched training worlds of train, fit the
    present-only model B and the future model A (from B) on the chosen columns, report on full held-out worlds -> <out>/fm_B.txt,
    fm_A.txt, fm.json. CPU (LightGBM); no torch in this process."""
    from .future_model import (
        FEATURES,
        FEATURES_OWN,
        FEATURES_OWN3,
        FEATURES_T,
        FEATURES_V1,
        FEATURES_V1RES,
        FUTURE_T,
        FUTURE_V3,
        build_worlds,
        fit_models,
        fit_models_cb,
        read_split_feeds,
        test_horizons,
    )

    rep = tuple(int(x) for x in report_worlds.split(',') if x.strip())
    ws, vs = tuple(range(worlds)), tuple(range(worlds, worlds + valid_worlds))
    if worlds < 1 or valid_worlds < 1 or not 0 < neg_keep <= 1 or set(rep) & set(ws + vs) or max(ws + vs + rep) >= rate:
        raise click.UsageError(
            'need worlds >= 1, valid-worlds >= 1, 0 < neg-keep <= 1, report worlds apart from the others, all < rate'
        )
    files = impression_files(cfg.paths.split('train'))
    hz = None
    if horizons == 'test':
        tf = read_split_feeds(impression_files(cfg.paths.split('test'))).select('feed_id', 'timestamp')
        hz = test_horizons(tf['timestamp'].to_numpy(), int(tf['timestamp'].max()))['test']
    if build:
        build_worlds(files, cache_dir, rate, ws + vs, rep, neg_keep, seed, log=click.echo, hz=hz)
    feats = {
        'v1': FEATURES_V1,
        'v1res': FEATURES_V1RES,
        'v2': [c for c in FEATURES if c not in FUTURE_V3 + FUTURE_T],
        'own': FEATURES_OWN,
        'v3': [c for c in FEATURES if c not in FUTURE_T],
        'own3': FEATURES_OWN3,
        'vt': FEATURES_T,
    }[fset]
    cap = {} if rounds is None else {'rounds': rounds}
    if learner == 'catboost':
        fit_models_cb(cache_dir, out_dir, feats, ws, vs, rep, log=click.echo, **cap)
    else:
        fit_models(cache_dir, out_dir, feats, ws, vs, rep, {'num_leaves': num_leaves}, log=click.echo, **cap)


@main.command('fm-report')
@click.option(
    '--out', 'out_dir', type=click.Path(path_type=Path), required=True, help='a model dir (fm_B.txt, fm_A.txt)'
)
@click.option(
    '--cache',
    'cache_dir',
    type=click.Path(path_type=Path),
    default=Path('artifacts/future_model_cache'),
    show_default=True,
)
@click.option('--report-worlds', default='70,71,72,73', show_default=True)
@click.pass_obj
def fm_report(cfg, out_dir, cache_dir, report_worlds):
    """Within-feed report of an existing future model on cached full worlds (B, B + adj NDCG) -> <out>/report_<worlds>.json and the
    per-feed gains (paired comparisons of variants on the same worlds)."""
    import json as _json

    from .future_model import load_models, report_worlds as _rep

    rep = tuple(int(x) for x in report_worlds.split(',') if x.strip())
    r = _rep(load_models(out_dir), cache_dir, rep)
    g = r.pop('gain_per_feed')
    tag = '-'.join(map(str, rep))
    np.save(out_dir / f'report_gain_per_feed_{tag}.npy', g)
    (out_dir / f'report_{tag}.json').write_text(_json.dumps(r, indent=1))
    click.echo(
        f'fm-report {out_dir}: B + adj - B pooled {r["pooled_gain"]:+.5f} ± {r["pooled_se"]:.5f} on worlds {list(rep)}'
    )


@main.command('fm-score')
@click.option(
    '--out', 'out_dir', type=click.Path(path_type=Path), default=Path('artifacts/future_model'), show_default=True
)
@click.option('--seed', type=int, default=12345, show_default=True, help='seed of the val horizon draws')
@click.option(
    '--members',
    default=None,
    help='comma list of model dirs: score the MEAN of their increments into --out (an ensemble)',
)
@click.pass_obj
def fm_score(cfg, out_dir, seed, members):
    """Future model on val (horizon policies full / test / public / private) and test -> <out>/fm_val_<policy>.parquet, fm_test.parquet
    (feed_id, item_id, adj = counterfactual future increment, b, covered, n_fut, fut_obs_h); allowed in both finals (K44)."""
    from .future_model import score_splits

    mem = [Path(m) for m in members.split(',')] if members else None
    if mem is None and not ((out_dir / 'fm_A.txt').exists() or (out_dir / 'fm_A.cbm').exists()):
        raise click.UsageError(f'no fm_A.txt / fm_A.cbm in {out_dir}: run fm-train first (or pass --members)')
    score_splits(
        impression_files(cfg.paths.split('val')),
        impression_files(cfg.paths.split('test')),
        out_dir,
        seed,
        log=click.echo,
        members=mem,
    )


@main.command('fm-head')
@click.option(
    '--cache',
    'cache_dir',
    type=click.Path(path_type=Path),
    default=Path('artifacts/future_model_cache'),
    show_default=True,
)
@click.option('--worlds', required=True, help='comma list of cached worlds this family trains on')
@click.option(
    '--horizon',
    type=click.Choice(['public', 'private', 'old']),
    required=True,
    help='public / private: thin the readable future to that test share (0.254 / 0.146); old: the world as cached, the control',
)
@click.option(
    '--seeds', default='0,1,2,3', show_default=True, help='one head per seed; the family score is their mean increment'
)
@click.option(
    '--steps',
    type=int,
    default=200,
    show_default=True,
    help='training batches (each batch is --batch-feeds feeds), not epochs',
)
@click.option('--hidden', type=int, default=32, show_default=True)
@click.option('--batch-feeds', type=int, default=64, show_default=True)
@click.option('--out', 'out_dir', type=click.Path(path_type=Path), required=True)
@click.pass_obj
def fm_head(_cfg, cache_dir, worlds, horizon, seeds, steps, hidden, batch_feeds, out_dir):
    """Fine-tune residual future heads on cached train worlds. The click trunk is not loaded. v2/v3 columns are dropped.
    A head starts at zero and is trained on the difference between the open future and the same row with the future wiped,
    so it learns an increment. Judging it against the old-world controls, and mixing it onto a submission, is val work
    (nn.future_head.compare_families): this command only fits and writes the heads."""
    from .nn.future_head import train_from_cache

    ws = [int(w) for w in worlds.split(',') if w.strip()]
    ss = tuple(int(s) for s in seeds.split(',') if s.strip())
    if not ws or not ss or steps < 1 or hidden < 1 or batch_feeds < 1:
        raise click.UsageError('need at least one world, one seed, and positive --steps / --hidden / --batch-feeds')
    missing = [w for w in ws if not (cache_dir / f'world_{w}.npz').exists()]
    if missing:
        raise click.UsageError(
            f'no world_{missing[0]}.npz in {cache_dir}: build the cache with fm-train first, this command does not'
        )
    info = train_from_cache(
        cache_dir,
        ws,
        out_dir,
        horizon=None if horizon == 'old' else horizon,
        seeds=ss,
        steps=steps,
        hidden=hidden,
        batch_feeds=batch_feeds,
    )
    (out_dir / 'train.json').write_text(json.dumps(info, indent=1))
    click.echo(
        f'fm-head: {info["rows"]:,} rows, later show readable {info["covered"]:.1%} -> {info["trained_covered"]:.1%} '
        f'after the {horizon} horizon, {len(ss)} heads -> {out_dir}'
    )


@main.command('fm-inputs')
@click.option(
    '--models',
    required=True,
    help='comma list of the 3 fold FM model dirs: dir k was fitted on worlds with w %% 3 != k',
)
@click.option(
    '--out',
    'out_dir',
    type=click.Path(path_type=Path),
    default=None,
    help='source root (default <nn out_dir>/extra_src_fm): train/world_XX.parquet, val/fm.parquet, test/fm.parquet',
)
@click.option(
    '--store-keys/--all-rows',
    default=True,
    show_default=True,
    help='train: only the rows of feeds_train.npz (the store)',
)
@click.option('--workers', type=int, default=4, show_default=True)
@click.option('--seed', type=int, default=0, show_default=True)
@click.pass_obj
def fm_inputs(cfg, models, out_dir, store_keys, workers, seed):
    """Stage FX (): out-of-fold future-model inputs for the students (adj, cov, obs per candidate row) - every train world in
    the test regime with the model of the other folds, val / test with the model of the feed's fold - as sources for
    `nn-extra-encode --name fm`. CPU; LightGBM only (no torch)."""
    from .future_model import fx_inputs, store_keys as _keys

    nn = _nn_cfg(cfg)
    out = out_dir or (nn['out_dir'] / 'extra_src_fm')
    out.mkdir(parents=True, exist_ok=True)
    keys = None
    if store_keys:
        keys = out / 'train_store_keys.parquet'
        if not keys.exists():
            n = _keys(nn['out_dir'] / 'feeds_train.npz', keys)
            click.echo(f'store keys: {n:,} train rows -> {keys}')
    dirs = [Path(m) for m in models.split(',')]
    fx_inputs(
        impression_files(cfg.paths.split('train')),
        impression_files(cfg.paths.split('val')),
        impression_files(cfg.paths.split('test')),
        dirs,
        out,
        keys,
        workers=workers,
        seed=seed,
        log=click.echo,
    )


@main.command('nn-gate')
@click.option(
    '--treat',
    'treat',
    multiple=True,
    required=True,
    help='run stem in the nn out_dir (<stem>_val.parquet) or a parquet path',
)
@click.option(
    '--control', 'control', multiple=True, required=True, help='the paired control of each --treat, in the same order'
)
@click.option(
    '--min-gain',
    type=float,
    default=0.0005,
    show_default=True,
    help='pass: mean of halves >= this and no negative half',
)
@click.option('--name', default='gate', show_default=True)
@click.option(
    '--halves',
    type=click.Choice(['both', 'B']),
    default='both',
    show_default=True,
    help='B: decide on val-B only (mean over pairs >= min gain, no negative pair) - when val-A-ft labels entered training, e.g. '
    'a teacher layer fitted on val-A-ft (stage M)',
)
@click.pass_obj
def nn_gate(cfg, treat, control, min_gain, name, halves):
    """Paired val gate (extras/gate.py): mean NDCG gain of the treatments over their controls on val-A-ft and val-B; exit code 0 when it
    passes, 1 when it does not, 2 when a score file is missing - run scripts branch on it."""
    from .extras.gate import paired_gain, verdict

    if len(treat) != len(control):
        raise click.UsageError('--treat and --control pair by position: give the same number of each')
    out = _nn_cfg(cfg)['out_dir']
    path = lambda s: Path(s) if s.endswith('.parquet') else out / f'{s}_val.parquet'
    missing = [s for s in list(treat) + list(control) if not path(s).exists()]
    if missing:
        click.echo(f'[{name}] missing score files: {missing}')
        raise SystemExit(2)
    pairs = paired_gain(out, [path(s) for s in treat], [path(s) for s in control], cfg.validation)
    ok, a, b, m = verdict(pairs, min_gain, halves)
    for (pa, pb), tr in zip(pairs, treat):
        click.echo(f'[{name}] {tr}: {pa:+.5f} / {pb:+.5f}, mean {(pa + pb) / 2:+.5f}')
    rule = 'no negative half' if halves == 'both' else 'decided on val-B only, no negative pair'
    click.echo(
        f'[{name}] mean of {len(pairs)}: val-A-ft {a:+.5f}  val-B {b:+.5f}  mean {m:+.5f} (need >= {min_gain:+.4f}, {rule}) '
        f'-> {"PASS" if ok else "FAIL"}'
    )
    raise SystemExit(0 if ok else 1)


def _hist_suffix(keep, max_len: int, default_len: int) -> str:
    """Default history-store suffix: _<filter tag> and _l<max_len> for a non-default window, in that order (_l128 alone for a plain
    128-event window; empty for the default store)."""
    return (f'_{keep.tag}' if keep else '') + ('' if max_len == default_len else f'_l{max_len}')


def _check_hist_filters(out: Path, suffix: str, splits: list[str]) -> str:
    """The history stores hist_{split}{suffix} of the given splits must record the same event filter (json written by nn-hist;
    stores without a json are the unfiltered ones built before the filter existed). Returns the filter tag for the log."""
    from .nn.histories import HistoryFilter

    found = {}
    for s in splits:
        path = out / f'hist_{s}{suffix}.json'
        info = json.loads(path.read_text()) if path.exists() else {}
        found[s] = HistoryFilter.from_dict(info.get('filter'))
    tags = {s: (f.tag if f else 'none') for s, f in found.items()}
    if len(set(tags.values())) > 1:
        raise click.UsageError(f'history stores hist_*{suffix} were built with different event filters: {tags}')
    return next(iter(tags.values()))


@main.command('nn-train')
@click.option('--label', default='NN_B0', show_default=True)
@click.option('--epochs', type=int, default=None, help='default: config nn.train.epochs, else 2')
@click.option('--batch-feeds', type=int, default=None, help='default: config nn.train.batch_feeds, else 64')
@click.option('--lr', type=float, default=None, help='default: config nn.train.lr, else 1e-3')
@click.option('--d', type=int, default=None, help='default: config nn.train.d, else 128')
@click.option('--dropout', type=float, default=None, help='default: config nn.train.dropout, else 0.1')
@click.option(
    '--weight-decay',
    type=float,
    default=None,
    help='AdamW weight decay (default: config nn.train.weight_decay, else 0.01; a non-default value tags the variant _wd<value>)',
)
@click.option('--eval-every', type=int, default=None, help='default: config nn.train.eval_every, else 1000')
@click.option('--seed', type=int, default=0, show_default=True)
@click.option('--max-steps', type=int, default=None, help='stop early (smoke runs)')
@click.option(
    '--history', is_flag=True, help='stage B: transformer over [history; candidates] (needs hist_{split}.npz)'
)
@click.option(
    '--init-encoder',
    is_flag=True,
    help='stage B: initialise history tokens/layers from artifacts_nn/encoder.pt (stage A)',
)
@click.option('--layers', type=int, default=None, help='default: config nn.train.layers, else 2')
@click.option('--heads', type=int, default=None, help='default: config nn.train.heads, else 4')
@click.option('--hist-suffix', default='', help='use hist_{split}<suffix>.npz (e.g. _et1)')
@click.option('--mask-features', default=None, help='regex: numeric features zeroed in train and val (ablations)')
@click.option(
    '--amp',
    type=click.Choice(['auto', 'on', 'off']),
    default=None,
    help='bf16 autocast; auto = on for CUDA with bf16 (default: config nn.train.amp, else auto)',
)
@click.option(
    '--prefetch',
    type=int,
    default=None,
    help='batches prepared ahead in a CPU thread (default: config nn.train.prefetch, else 2)',
)
@click.option(
    '--score-batch-feeds',
    type=int,
    default=None,
    help='feeds per scoring batch (default: config nn.train.score_batch_feeds, else 32)',
)
@click.option(
    '--num-emb',
    type=click.Choice(['linear', 'ple', 'plr', 'tokens']),
    default=None,
    help='numeric input: one shared Linear (linear), a piecewise-linear embedding per feature (ple) or periodic '
    'embeddings per feature (plr) (default: config nn.train.num_emb, else linear)',
)
@click.option(
    '--num-bins',
    type=int,
    default=None,
    help='ple: bins of [0, 1] per feature; plr: frequencies per feature (default 32)',
)
@click.option('--num-dim', type=int, default=None, help='ple/plr: embedding size per feature (default 16)')
@click.option('--num-sigma', type=float, default=None, help='plr: std of the initial frequencies (default 1.0)')
@click.option('--tok-dim', type=int, default=None, help='tokens: token width (default 64)')
@click.option(
    '--tok-layers', type=int, default=None, help='tokens: transformer layers over the feature-group tokens (default 1)'
)
@click.option('--tok-heads', type=int, default=None, help='tokens: attention heads (default 4; must divide --tok-dim)')
@click.option(
    '--pos-mode',
    type=click.Choice(['input', 'tower', 'none']),
    default=None,
    help='train position: an input marginalised over fills (input), an additive training-only tower (tower) or not '
    'used (none) (default: config nn.train.pos_mode, else input)',
)
@click.option(
    '--pos-dropout', type=float, default=None, help='tower: share of candidates whose tower term is dropped (default 0)'
)
@click.option(
    '--aux-weight',
    type=float,
    default=None,
    help='weight of the production-order (Plackett-Luce) loss of an auxiliary head; > 0 needs --pos-mode tower/none (default 0)',
)
@click.option(
    '--aux-depth', type=int, default=None, help='production-order steps only for display positions < depth (default 30)'
)
@click.option(
    '--pos-end',
    is_flag=True,
    help="tower: + the distance to the feed's last listed display slot (I403; needs --pos-mode tower)",
)
@click.option(
    '--exclude-feeds',
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help='parquet / csv with a feed_id column: these train feeds leave the training (I403: the second validation); tag _ex<k>',
)
@click.option(
    '--feed-weight-file',
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help='parquet / csv (feed_id + a weight column): per train feed weight of the click loss, 1 for absent feeds (I403); tag _fw<stem>',
)
@click.option('--feed-weight-col', default='w', show_default=True, help='weight column of --feed-weight-file')
@click.option(
    '--ema-decay',
    'ema_decays',
    type=float,
    multiple=True,
    help='keep an exponential moving average of the weights with this decay (repeatable; default: config nn.train.ema_decays)',
)
@click.option(
    '--swa-start',
    'swa_starts',
    type=float,
    multiple=True,
    help='keep the mean of the weights from this share of the steps to the end (repeatable; default: config nn.train.swa_starts)',
)
@click.option(
    '--final',
    default=None,
    help='weights saved and scored as the main output: best (val-A-es checkpoint), last, or an average such as ema0.9995 / '
    'swa0.5; the other candidates get *_<name>_{val,test}.parquet (default: config nn.train.final, else best)',
)
@click.option(
    '--teacher',
    default=None,
    help='self-distillation: teacher_<name>_train.npy built by nn-teacher in the nn out_dir (default: config nn.train.teacher)',
)
@click.option(
    '--kd-weight',
    type=float,
    default=None,
    help='weight w of the distillation term: (1 - w) * click loss + w * KL(teacher || student) (default 0 = off)',
)
@click.option(
    '--kd-temp', type=float, default=None, help='distillation temperature T (default 1; the KL term is scaled by T^2)'
)
@click.option(
    '--kd-within',
    type=float,
    default=None,
    help='weight of the within-category part of the KL (chain rule: KL = category KL + within-category KL; default 1 = plain KL)',
)
@click.option(
    '--kd-transform',
    type=click.Choice(['softmax', 'affine']),
    default=None,
    help="teacher labels: softmax of its log-probabilities at --kd-temp (softmax), or SDR's affine labels max(c + log p - max log p, 0) "
    'per feed (affine; tags the variant _kd<w>a<c>) (default: config nn.train.kd_transform, else softmax)',
)
@click.option(
    '--kd-margin',
    type=float,
    default=None,
    help="affine labels: c, the top candidate's label in nats; candidates more than c below the top get 0 (default: config "
    'nn.train.kd_margin, else 2)',
)
@click.option(
    '--mhm-weight',
    type=float,
    default=None,
    help='masked history modelling (nn/mhm.py, needs --history): weight of the InfoNCE of masked history events (default 0 = off)',
)
@click.option(
    '--mhm-rate', type=float, default=None, help='share of valid history events masked in training (default 0.15)'
)
@click.option(
    '--transductive',
    'transductive',
    type=click.Choice(['val', 'test']),
    multiple=True,
    help="noisy student: also distil the teacher on these splits' feeds (no clicks; teacher_<teacher>_<split>.npy from nn-teacher, "
    'relevance teacher) - one batch of them per step (repeatable)',
)
@click.option(
    '--transductive-val',
    type=click.Choice(['all', 'A', 'B']),
    default='all',
    show_default=True,
    help='which val feeds --transductive val uses: all, val-A only or val-B only (the other half stays unseen for evaluation)',
)
@click.option(
    '--u-weight', type=float, default=None, help='weight of the KD loss on the transductive feeds (default 0.5)'
)
@click.option('--u-batch-feeds', type=int, default=None, help='transductive feeds per step (default 64)')
@click.option(
    '--hist-drop',
    type=float,
    default=None,
    help='student noise: drop each history event of the training batches with this probability (default 0 = off)',
)
@click.option(
    '--cat-weight',
    type=float,
    default=None,
    help="+ w * softmax CE of each positive against its own category's candidates (: the choice inside the clicked "
    'category is ~70%% of the shortfall; default 0 = off)',
)
@click.option(
    '--clean-lists',
    is_flag=True,
    help="click loss without the negatives displayed below the feed's deepest click (nn/tricks.py)",
)
@click.option(
    '--hard-neg-weight',
    type=float,
    default=None,
    help='negatives closer to the history than the best positive (--hard-neg-col) count 1 + w times in the softmax, w > -1 '
    '(default 0 = off)',
)
@click.option(
    '--hard-neg-col', default=None, help='feature column that measures closeness to the history (default emb_hist_max)'
)
@click.option(
    '--pos-sep',
    is_flag=True,
    help="each positive against the negatives only: the feed's other positives leave its softmax",
)
@click.option(
    '--lambda-weight',
    type=float,
    default=None,
    help='+ w * |delta NDCG|-weighted pairwise logistic loss (default 0 = off)',
)
@click.option(
    '--recency-tau',
    type=float,
    default=None,
    help='feed weight exp((day - last train day) / tau), tau in days (default 0 = off)',
)
@click.option(
    '--feed-focal', type=float, default=None, help='feed weight (1 - softmax mass on the positives)^g (default 0 = off)'
)
@click.option(
    '--teacher-focal',
    type=float,
    default=None,
    help="feed weight max(1 - the KD teacher's softmax mass on the positives, floor)^g: the key's errors weigh more (I395; 0 = off)",
)
@click.option(
    '--teacher-focal-floor', type=float, default=None, help='minimum feed weight base of --teacher-focal (default 0.1)'
)
@click.option(
    '--hist-trunc',
    type=float,
    default=None,
    help='with this probability a training feed keeps only its newest k history events, k uniform (default 0 = off)',
)
@click.option(
    '--rdrop',
    type=float,
    default=None,
    help='R-Drop: second pass, + a * symmetric KL between the passes (default 0 = off)',
)
@click.option(
    '--ndcg-weight',
    is_flag=True,
    help='feed weight n / IDCG(n) for n positives: aligns the click loss (1 / n per positive) with NDCG (nn/tricks.py, I89)',
)
@click.option(
    '--pos-marg',
    is_flag=True,
    help='feed term -log(softmax mass on the clicks): the marginal likelihood that the top choice is a click (one-click feeds '
    'unchanged; nn/tricks.py, stage P)',
)
@click.option(
    '--drop-rate',
    type=float,
    default=None,
    help="truncated click loss (ADT): drop this share of the batch's clicks with the largest click loss, reached linearly over "
    '--drop-warm of the steps (default 0 = off; stage P)',
)
@click.option(
    '--drop-warm',
    type=float,
    default=None,
    help='share of the steps over which --drop-rate ramps up from 0 (default 0.25)',
)
@click.option('--skip-test', is_flag=True, help='do not score the test split (screening runs: val only, faster)')
@click.option(
    '--val-clicks',
    type=click.Choice(['A', 'B']),
    default=None,
    help='also train on the clicks of one val half (A = val-A-ft, the es feeds stay out; B = val-B) - evaluate on the other half',
)
@click.option('--val-weight', type=float, default=1.0, show_default=True, help='weight of the val-click loss')
@click.option('--val-batch-feeds', type=int, default=8, show_default=True, help='val feeds per step for --val-clicks')
@click.option(
    '--extra',
    'extra',
    multiple=True,
    help='append the extra input block xext_{split}_<name>.npz of the nn out_dir (nn-extra-encode; nn/extra.py), repeatable',
)
@click.option(
    '--length-buckets',
    is_flag=True,
    help='train batches of feeds of similar length (nn/ranker.py length_bucketed_batches; tags the variant _lb): for a train store '
    'with every candidate, where random batches of 256 feeds are ~3.7x padding',
)
@click.option(
    '--train-cut-day',
    type=int,
    default=None,
    help='train only on the feeds of Moscow days <= this day index (stage R, : 20710 = 14 Sep leaves val-A / val-B 8 / '
    '10 days past the train end, as Private is; tags the variant _cut<day>); must keep some feeds and drop some',
)
@click.option(
    '--lm',
    'lm_p',
    type=int,
    default=0,
    show_default=True,
    help='stage TM: learned similarity metrics (nn/learned_metrics.py): number of projections of the content vectors; their cosines '
    'enter the candidate -> history attention logits and the candidate token as summaries; needs --history; tags the '
    'variant _lm<P>x<r>; 0 = off',
)
@click.option(
    '--lm-dim',
    'lm_dim',
    type=int,
    default=32,
    show_default=True,
    help='stage TM: rank of each projection (128 = a full metric)',
)
@click.option(
    '--lm-no-att', 'lm_no_att', is_flag=True, help="stage TM: the metrics' cosines do not enter the attention (tag a)"
)
@click.option(
    '--lm-no-feat', 'lm_no_feat', is_flag=True, help="stage TM: the metrics' summaries are not inputs (tag f)"
)
@click.option(
    '--cv-bias',
    'cv_bias',
    is_flag=True,
    help='stage V: co-visitation attention bias candidate -> history event (nn/attn_bias.py): needs --history, an unfiltered history '
    'window and cvb_{split}<hist suffix>.npz from cvb-build for train / val (/ test); tags the variant _cvb',
)
@click.option(
    '--fate-weight',
    type=float,
    default=0.0,
    show_default=True,
    help="stage Y: + w * loss of item-fate heads on the shared hidden layer, targets = the item's future inside train (fate_train.npz "
    'from fate-build; nn/fate.py); needs --pos-mode tower / none; tags the variant _fate<w>; 0 = off',
)
@click.option(
    '--nxt-weight',
    type=float,
    default=0.0,
    show_default=True,
    help="stage Q: + w * in-batch InfoNCE of a next-novel-item head on the pooled history states, targets = the person's next "
    'items inside train (next_train.npz from nxt-build; nn/next_item.py); history model only; tags the variant _nxt<w>; 0 = off',
)
@click.option('--nxt-tau', type=float, default=0.1, show_default=True, help='stage Q: InfoNCE temperature')
@click.option(
    '--rc-weight',
    type=float,
    default=0.0,
    show_default=True,
    help='stage W: + w * the within-category recent-event objective (nn/recent_ssl.py; own pass: the newest 1..kmax history events '
    'are cut, each novel one is scored against shown / engaged items of its category from other feeds through the shared '
    'encoder); history model only; tags the variant _rc<w>; 0 = off',
)
@click.option(
    '--rc-extra-every',
    type=int,
    default=0,
    show_default=True,
    help="stage W: every R steps also the objective on a random batch of VAL feeds' histories (no label read; tags 'v'); 0 = off",
)
@click.option(
    '--rc-frac', type=float, default=0.5, show_default=True, help="stage W: share of a batch's rows in the objective"
)
@click.option(
    '--rc-off-frac',
    type=float,
    default=0.0,
    show_default=True,
    help="stage W two-phase (K45 C1): the objective is off for the last share of the steps; tags 'o<f>'; 0 = on to the end",
)
@click.option(
    '--rc-extra-split',
    'rc_extra_split',
    type=click.Choice(['val', 'test']),
    multiple=True,
    default=['val'],
    show_default=True,
    help="stage NT: the splits whose label-free feeds give the objective's extra batches (--rc-extra-every); every extra batch "
    "draws its split in proportion to the split's feeds; default val = stage W (tag 'v'); val + test tags 'vt', test "
    "alone 't'. No label of these feeds is read",
)
@click.option(
    '--rc-anon/--rc-no-anon',
    default=True,
    show_default=True,
    help="stage W / NT: --rc-no-anon keeps the feeds of anonymous people (user_id 0) out of the objective's extra batches (tags "
    "'n'; user ids from the raw impressions) - see --pw-anon. Default: every feed, as stages W and NT ran",
)
@click.option(
    '--pw-steps',
    type=int,
    default=0,
    show_default=True,
    help='stage PW: a warm-up phase of this many steps BEFORE the ranking run - the stage-W objective alone (nn/recent_ssl.py; no '
    'click, teacher or position loss) on train batches and label-free batches of the last period, own optimizer and '
    'one-cycle schedule; the ranking run then starts from these weights with a new optimizer, schedule and weight '
    'averages; history model only; tags the variant _pw<steps/1000>k; 0 = off',
)
@click.option(
    '--pw-extra-every',
    type=int,
    default=2,
    show_default=True,
    help='stage PW: every R warm-up steps also the objective on a batch of label-free feeds (--pw-extra-split); 0 = train only',
)
@click.option(
    '--pw-extra-split',
    'pw_extra_split',
    type=click.Choice(['val', 'test']),
    multiple=True,
    default=['val'],
    show_default=True,
    help="stage PW: the splits of the warm-up's label-free batches (drawn in proportion to their allowed feeds); val tags 'v', "
    "val + test 'vt' (a final configuration: a model that saw test histories cannot be judged on val)",
)
@click.option(
    '--pw-lr', type=float, default=0.0, show_default=True, help='stage PW: peak learning rate of the warm-up; 0 = --lr'
)
@click.option(
    '--pw-anon/--pw-no-anon',
    default=False,
    show_default=True,
    help="stage PW: the label-free batches also take the feeds of anonymous people (user_id 0; tags 'a'). Default: named people "
    "only - every anonymous feed is scored, and a later feed's history of the same person holds the earlier feed's click "
    '(needs the raw impressions of the split for the user ids)',
)
@click.option(
    '--fate-channels',
    default=None,
    help='comma list of fate_train.npz channels the heads learn (default: every channel of the file; a subset tags the variant)',
)
@click.option(
    '--sid-levels',
    type=int,
    default=0,
    show_default=True,
    help='stage S: semantic-ID input block - learned tables of the first L code levels of each candidate (sid_{split}.npz from '
    'sid-build; nn/semantic_id.py), added to the item vector through a zero-initialised projection; tags the variant '
    '_sid<L>d<dim>; 0 = no code tables',
)
@click.option(
    '--sid-items',
    is_flag=True,
    help='stage S: + a learned row per frequent train item (the sid-build vocabulary; tags ...i)',
)
@click.option('--sid-dim', type=int, default=16, show_default=True, help='stage S: width of each code / item table')
@click.option(
    '--sid-prefix-bits',
    type=int,
    default=20,
    show_default=True,
    help='stage S: hash buckets (2^bits) of the code prefixes of levels >= 3',
)
@click.option(
    '--z-kd-head',
    is_flag=True,
    help='stage Z: the teacher term on its own output head (nn/package.py kd_head); the served score is fit to the clicks alone; '
    'writes …_kdh_{val,test}.parquet; tags _kdh',
)
@click.option(
    '--z-hd-sample',
    type=float,
    default=0.0,
    show_default=True,
    help='stage Z: history dropout - share of training feeds whose events are dropped (with --z-hd-item), the '
    'newest event kept; tags _hd2s<p>i<q>; 0 = off',
)
@click.option(
    '--z-hd-item',
    type=float,
    default=0.3,
    show_default=True,
    help='stage Z: per-event drop probability of --z-hd-sample',
)
@click.option(
    '--z-opt',
    type=click.Choice(['adamw', 'muon']),
    default='adamw',
    show_default=True,
    help='stage Z: optimizer - muon = Newton-Schulz orthogonalised momentum on the hidden matrices, RMS-matched to AdamW (same lr / '
    'schedule / decay), AdamW elsewhere; tags _muon',
)
@click.option(
    '--z-fc-rate',
    type=float,
    default=0.0,
    show_default=True,
    help='stage Z: feature corruption of the training view - each candidate scalar replaced with this probability by the same '
    'feature of a random valid candidate of the batch (Layer 6 2023); tags _fc<r>e<e>',
)
@click.option(
    '--z-fc-emb',
    type=float,
    default=0.0,
    show_default=True,
    help="stage Z: probability of zeroing a candidate's content embedding in the view",
)
@click.option(
    '--z-cl-weight',
    type=float,
    default=0.0,
    show_default=True,
    help="stage Z: + w * per-candidate InfoNCE between two corrupted views (negatives = the feed's other candidates; needs a "
    'corruption); tags _cl<w>',
)
@click.option('--z-cl-tau', type=float, default=0.1, show_default=True, help='stage Z: contrast temperature')
@click.option(
    '--z-off-frac',
    type=float,
    default=0.0,
    show_default=True,
    help='stage Z two-phase (Layer 6): corruption and contrast off for the last share of the steps; tags o<f>',
)
@click.option(
    '--z-div-weight',
    type=float,
    default=0.0,
    show_default=True,
    help="stage Z: + w * within-feed cosine between the student's and the teacher's centred orders (diversity regularization "
    'with the ensemble); tags _div<w>',
)
@click.option(
    '--z-sam-rho',
    type=float,
    default=0.0,
    show_default=True,
    help='stage Z: sharpness-aware step every --z-sam-every steps with radius rho (click + KD terms recomputed at w + rho g/|g|); '
    'tags _sam<rho>; 0 = off',
)
@click.option('--z-sam-every', type=int, default=4, show_default=True, help='stage Z: period of the SAM steps')
@click.option(
    '--z-rn',
    is_flag=True,
    help='stage Z: RankNet (pairwise logistic) click loss instead of the listwise softmax; tags _rn',
)
@click.option(
    '--z-kd-off-frac',
    type=float,
    default=0.0,
    show_default=True,
    help='stage Z KD anneal: the teacher term is off for the last share of the steps (the run ends on the clicks alone); tags _kda<f>',
)
@click.pass_obj
def nn_train(
    cfg,
    label,
    epochs,
    batch_feeds,
    lr,
    d,
    dropout,
    weight_decay,
    eval_every,
    seed,
    max_steps,
    history,
    init_encoder,
    layers,
    heads,
    hist_suffix,
    mask_features,
    amp,
    prefetch,
    score_batch_feeds,
    num_emb,
    num_bins,
    num_dim,
    num_sigma,
    tok_dim,
    tok_layers,
    tok_heads,
    pos_mode,
    pos_dropout,
    aux_weight,
    aux_depth,
    pos_end,
    exclude_feeds,
    feed_weight_file,
    feed_weight_col,
    ema_decays,
    swa_starts,
    final,
    teacher,
    kd_weight,
    kd_temp,
    kd_within,
    kd_transform,
    kd_margin,
    mhm_weight,
    mhm_rate,
    transductive,
    transductive_val,
    u_weight,
    u_batch_feeds,
    hist_drop,
    cat_weight,
    clean_lists,
    hard_neg_weight,
    hard_neg_col,
    pos_sep,
    lambda_weight,
    recency_tau,
    feed_focal,
    teacher_focal,
    teacher_focal_floor,
    hist_trunc,
    rdrop,
    ndcg_weight,
    pos_marg,
    drop_rate,
    drop_warm,
    skip_test,
    val_clicks,
    val_weight,
    val_batch_feeds,
    extra,
    length_buckets,
    train_cut_day,
    cv_bias,
    fate_weight,
    fate_channels,
    nxt_weight,
    nxt_tau,
    rc_weight,
    rc_extra_every,
    rc_frac,
    rc_off_frac,
    rc_extra_split,
    rc_anon,
    pw_steps,
    pw_extra_every,
    pw_extra_split,
    pw_lr,
    pw_anon,
    sid_levels,
    sid_items,
    sid_dim,
    sid_prefix_bits,
    z_kd_head,
    z_hd_sample,
    z_hd_item,
    z_opt,
    z_fc_rate,
    z_fc_emb,
    z_cl_weight,
    z_cl_tau,
    z_off_frac,
    z_div_weight,
    z_sam_rho,
    z_sam_every,
    z_rn,
    z_kd_off_frac,
    lm_p,
    lm_dim,
    lm_no_att,
    lm_no_feat,
):
    """Stage B0/B: train the listwise neural ranker on feeds_train, early-stop on val-A-es, report val-A-ft / val-B,
    save the model and val/test scores (artifacts_nn), log a row to the config artifacts' experiments.csv."""
    import torch

    from .experiments import split_val
    from .fit import _append_log
    from .nn.feeds import FeedStore
    from .nn.histories import HistoryStore
    from .nn.ranker import FeedBatcher, save_ranker, score_store, scores_frame, train_ranker
    from .nn.pretrain import pick_device

    nn = _nn_cfg(cfg)
    tc = _nn_train_cfg(nn)
    pick = lambda v, k: tc[k] if v is None else v
    epochs, batch_feeds, lr, d, dropout = (
        pick(epochs, 'epochs'),
        pick(batch_feeds, 'batch_feeds'),
        pick(lr, 'lr'),
        pick(d, 'd'),
        pick(dropout, 'dropout'),
    )
    eval_every, layers, heads = pick(eval_every, 'eval_every'), pick(layers, 'layers'), pick(heads, 'heads')
    weight_decay = float(pick(weight_decay, 'weight_decay'))
    if weight_decay < 0:
        raise click.UsageError('--weight-decay must be >= 0')
    prefetch, score_batch_feeds = pick(prefetch, 'prefetch'), pick(score_batch_feeds, 'score_batch_feeds')
    ne = {
        'num_emb': pick(num_emb, 'num_emb'),
        'num_bins': pick(num_bins, 'num_bins'),
        'num_dim': pick(num_dim, 'num_dim'),
        'num_sigma': float(pick(num_sigma, 'num_sigma')),
        'tok_dim': int(pick(tok_dim, 'tok_dim')),
        'tok_layers': int(pick(tok_layers, 'tok_layers')),
        'tok_heads': int(pick(tok_heads, 'tok_heads')),
    }
    if ne['num_emb'] == 'tokens' and ne['tok_dim'] % ne['tok_heads']:
        raise click.UsageError(f'--tok-dim {ne["tok_dim"]} must be divisible by --tok-heads {ne["tok_heads"]}')
    from .nn.numeric import NUM_EMB_MODES

    if ne['num_emb'] not in NUM_EMB_MODES:
        raise click.UsageError(f'nn.train.num_emb must be one of {NUM_EMB_MODES}, got {ne["num_emb"]!r}')
    po = {
        'pos_mode': pick(pos_mode, 'pos_mode'),
        'pos_dropout': float(pick(pos_dropout, 'pos_dropout')),
        'aux_weight': float(pick(aux_weight, 'aux_weight')),
        'aux_depth': int(pick(aux_depth, 'aux_depth')),
        **({'pos_end': True} if pos_end else {}),
    }
    from .nn.production import POS_MODES

    if po['pos_mode'] not in POS_MODES:
        raise click.UsageError(f'nn.train.pos_mode must be one of {POS_MODES}, got {po["pos_mode"]!r}')
    if po['aux_weight'] > 0 and po['pos_mode'] == 'input':
        raise click.UsageError('--aux-weight > 0 needs --pos-mode tower or none (the head must not see the position)')
    if po['pos_dropout'] > 0 and po['pos_mode'] != 'tower':
        raise click.UsageError('--pos-dropout applies to the position tower: use --pos-mode tower')
    if po.get('pos_end') and po['pos_mode'] != 'tower':
        raise click.UsageError('--pos-end is an input of the position tower: use --pos-mode tower')
    if fate_weight < 0:
        raise click.UsageError(f'--fate-weight must be >= 0, got {fate_weight:g}')
    if fate_weight > 0 and po['pos_mode'] == 'input':
        raise click.UsageError(
            '--fate-weight > 0 needs --pos-mode tower or none (the fate heads must not read the display position)'
        )
    if fate_channels is not None and fate_weight <= 0:
        raise click.UsageError('--fate-channels given without --fate-weight > 0')
    if nxt_weight < 0 or nxt_tau <= 0:
        raise click.UsageError(f'need --nxt-weight >= 0 and --nxt-tau > 0, got {nxt_weight:g} / {nxt_tau:g}')
    if nxt_weight > 0 and not history:
        raise click.UsageError('--nxt-weight > 0 needs --history (the head reads the history states)')
    if rc_weight < 0 or rc_extra_every < 0 or not 0 < rc_frac <= 1 or not 0 <= rc_off_frac < 1:
        raise click.UsageError(
            f'need --rc-weight >= 0, --rc-extra-every >= 0, 0 < --rc-frac <= 1, got {rc_weight:g} / {rc_extra_every} / {rc_frac:g}'
        )
    if rc_weight > 0 and not history:
        raise click.UsageError('--rc-weight > 0 needs --history (the objective runs on the history encoder)')
    rc_cfg = (
        {
            'rc_weight': float(rc_weight),
            'rc_extra_every': int(rc_extra_every),
            'rc_frac': float(rc_frac),
            'rc_off_frac': float(rc_off_frac),
        }
        if rc_weight > 0
        else None
    )
    rc_splits = [s for s in ('val', 'test') if s in rc_extra_split]
    if rc_splits != ['val'] and not (rc_cfg and rc_extra_every):
        raise click.UsageError(
            "--rc-extra-split needs --rc-weight > 0 and --rc-extra-every > 0 (the splits feed the objective's extra batches)"
        )
    if not rc_anon and not (rc_cfg and rc_extra_every):
        raise click.UsageError(
            "--rc-no-anon needs --rc-weight > 0 and --rc-extra-every > 0 (it filters the objective's extra batches)"
        )
    rc_tag = (
        (
            f'_rc{rc_weight:g}'
            + (''.join(s[0] for s in rc_splits) if rc_extra_every else '')
            + ('' if rc_anon else 'n')
            + (f'f{rc_frac:g}' if rc_frac != 0.5 else '')
            + (f'o{rc_off_frac:g}' if rc_off_frac > 0 else '')
        )
        if rc_cfg
        else ''
    )
    if pw_steps < 0 or pw_extra_every < 0 or pw_lr < 0:
        raise click.UsageError(
            f'need --pw-steps >= 0, --pw-extra-every >= 0, --pw-lr >= 0, got {pw_steps} / {pw_extra_every} / {pw_lr:g}'
        )
    if pw_steps > 0 and not history:
        raise click.UsageError('--pw-steps > 0 needs --history (the warm-up objective runs on the history encoder)')
    if pw_steps > 0 and nxt_weight > 0:
        raise click.UsageError('--pw-steps is not combined with --nxt-weight')
    pw_cfg = (
        {'pw_steps': int(pw_steps), 'pw_extra_every': int(pw_extra_every), 'pw_lr': float(pw_lr)}
        if pw_steps > 0
        else None
    )
    pw_splits = [s for s in ('val', 'test') if s in pw_extra_split]
    if (pw_splits != ['val'] or pw_anon) and not (pw_cfg and pw_extra_every):
        raise click.UsageError(
            "--pw-extra-split / --pw-anon need --pw-steps > 0 and --pw-extra-every > 0 (they set the warm-up's label-free batches)"
        )
    pw_tag = (
        (
            f'_pw{pw_steps / 1000:g}k'
            + ((''.join(s[0] for s in pw_splits) + ('a' if pw_anon else '')) if pw_extra_every else '')
            + (f'e{pw_extra_every}' if pw_extra_every not in (0, 2) else '')
            + (f'lr{pw_lr:g}' if pw_lr > 0 else '')
        )
        if pw_cfg
        else ''
    )
    from .nn.package import z_hparams, z_on, z_tag

    try:
        zh = z_hparams(
            {
                'kd_head': bool(z_kd_head),
                'hd_sample': float(z_hd_sample),
                'hd_item': float(z_hd_item),
                'opt': z_opt,
                'fc_rate': float(z_fc_rate),
                'fc_emb': float(z_fc_emb),
                'cl_weight': float(z_cl_weight),
                'cl_tau': float(z_cl_tau),
                'z_off_frac': float(z_off_frac),
                'div_weight': float(z_div_weight),
                'sam_rho': float(z_sam_rho),
                'sam_every': int(z_sam_every),
                'rn': bool(z_rn),
                'kd_off_frac': float(z_kd_off_frac),
            }
        )
    except ValueError as e:
        raise click.UsageError(str(e))
    z_cfg = zh if z_on(zh) else None
    if z_cfg and (zh['kd_head'] or zh['div_weight'] > 0 or zh['kd_off_frac'] > 0) and not (teacher and kd_weight > 0):
        raise click.UsageError('--z-kd-head / --z-div-weight / --z-kd-off-frac need --teacher and --kd-weight > 0')
    if z_cfg and zh['kd_head'] and pos_mode == 'input':
        raise click.UsageError(
            '--z-kd-head needs --pos-mode tower or none (the KD head must not read the display position)'
        )
    from .nn.averaging import avg_hparams

    try:
        av = avg_hparams(
            {
                'ema_decays': ema_decays or tc['ema_decays'],
                'swa_starts': swa_starts or tc['swa_starts'],
                'final': pick(final, 'final'),
            }
        )
    except ValueError as e:
        raise click.UsageError(str(e)) from e
    from .nn.distill import kd_hparams

    try:
        kd = kd_hparams(
            {
                'teacher': pick(teacher, 'teacher'),
                'kd_weight': pick(kd_weight, 'kd_weight'),
                'kd_temp': pick(kd_temp, 'kd_temp'),
                'kd_transform': pick(kd_transform, 'kd_transform'),
                'kd_margin': pick(kd_margin, 'kd_margin'),
                'kd_within': pick(kd_within, 'kd_within'),
            }
        )
    except ValueError as e:
        raise click.UsageError(str(e)) from e
    if kd['teacher'] and kd['kd_weight'] <= 0:
        raise click.UsageError('--teacher given without --kd-weight > 0')
    if (kd_transform is not None or kd_margin is not None) and kd['kd_weight'] <= 0:
        raise click.UsageError('--kd-transform / --kd-margin given without distillation (--teacher, --kd-weight > 0)')
    if kd_margin is not None and kd['kd_transform'] != 'affine':
        raise click.UsageError('--kd-margin applies to --kd-transform affine')
    from .nn.mhm import mhm_hparams

    try:
        mh = mhm_hparams({'mhm_weight': pick(mhm_weight, 'mhm_weight'), 'mhm_rate': pick(mhm_rate, 'mhm_rate')})
    except ValueError as e:
        raise click.UsageError(str(e)) from e
    if mh['mhm_weight'] > 0 and not history:
        raise click.UsageError(
            '--mhm-weight > 0 needs --history (masked history modelling runs on the history encoder)'
        )
    cat_weight = float(pick(cat_weight, 'cat_weight'))
    if cat_weight < 0:
        raise click.UsageError(f'--cat-weight must be >= 0, got {cat_weight:g}')
    from .nn.tricks import trick_desc, trick_tag, tricks_hparams, tricks_on

    try:
        tr = tricks_hparams(
            {
                'clean_lists': bool(clean_lists),
                'pos_sep': bool(pos_sep),
                'ndcg_weight': bool(ndcg_weight),
                'pos_marg': bool(pos_marg),
                **{
                    k: (pick(v, k) if k == 'hard_neg_col' else float(pick(v, k)))
                    for k, v in (
                        ('hard_neg_weight', hard_neg_weight),
                        ('hard_neg_col', hard_neg_col),
                        ('lambda_weight', lambda_weight),
                        ('recency_tau', recency_tau),
                        ('feed_focal', feed_focal),
                        ('hist_trunc', hist_trunc),
                        ('rdrop', rdrop),
                        ('drop_rate', drop_rate),
                        ('drop_warm', drop_warm),
                        ('teacher_focal', teacher_focal),
                        ('teacher_focal_floor', teacher_focal_floor),
                    )
                },
            }
        )
    except ValueError as e:
        raise click.UsageError(str(e)) from e
    if drop_warm is not None and tr['drop_rate'] <= 0:
        raise click.UsageError('--drop-warm qualifies --drop-rate: give --drop-rate > 0')
    if tr['hist_trunc'] > 0 and not history:
        raise click.UsageError('--hist-trunc needs --history')
    trans = sorted(set(transductive))
    u_weight, u_batch_feeds, hist_drop = (
        float(pick(u_weight, 'u_weight')),
        int(pick(u_batch_feeds, 'u_batch_feeds')),
        float(pick(hist_drop, 'hist_drop')),
    )
    if not 0.0 <= hist_drop < 1.0:
        raise click.UsageError(f'--hist-drop must be in [0, 1), got {hist_drop:g}')
    if trans and (u_weight <= 0 or u_batch_feeds < 1):
        raise click.UsageError('--transductive needs --u-weight > 0 and --u-batch-feeds >= 1')
    if transductive_val != 'all' and 'val' not in trans:
        raise click.UsageError('--transductive-val applies to --transductive val')
    from .nn.ranker import resolve_amp

    use_amp = resolve_amp(pick(amp, 'amp'), pick_device(nn['device']))
    out = nn['out_dir']
    from .nn.extra import load_store

    extra = list(dict.fromkeys(extra))
    train, val = load_store(out, 'train', extra), load_store(out, 'val', extra)
    if extra:
        click.echo(f'extra inputs {extra}: {train.n_num} numeric columns')
    nxt_tag = ''
    if nxt_weight > 0:
        from .extras.next_item import attach_next, next_path

        try:
            attach_next(train, out, 'train')
        except (FileNotFoundError, ValueError) as e:
            raise click.UsageError(f'{e} (nxt-build)') from e
        nxt_tag = f'_nxt{nxt_weight:g}' + (f't{nxt_tau:g}' if nxt_tau != 0.1 else '')
        click.echo(
            f'next-item targets: {np.isfinite(train.next.values[:, 0]).mean():.1%} of train feeds | weight {nxt_weight:g}, tau {nxt_tau:g}'
        )
    fate_names, fate_tag = None, ''
    if fate_weight > 0:
        from .extras.item_fate import attach_fate, fate_path

        names = None if fate_channels is None else [c.strip() for c in fate_channels.split(',') if c.strip()]
        try:
            attach_fate(train, out, 'train', names)
        except (FileNotFoundError, ValueError) as e:
            raise click.UsageError(f'{e} (fate-build)') from e
        fate_names = [c.name for c in train.fate.channels]
        with np.load(fate_path(out, 'train')) as z:
            all_names = [str(c) for c in z['channels']]
        fate_tag = f'_fate{fate_weight:g}' + ('' if fate_names == all_names else '-' + '-'.join(fate_names))
        obs = np.isfinite(train.fate.values).mean(0)
        click.echo(
            f'item-fate targets: '
            + ', '.join(f'{n} ({c.loss}, labelled {o:.1%})' for n, c, o in zip(fate_names, train.fate.channels, obs))
            + f' | weight {fate_weight:g}'
        )
    sid_tag, sid_cfg = '', None
    if sid_levels < 0 or sid_dim < 1 or not 8 <= sid_prefix_bits <= 24:
        raise click.UsageError(
            f'need --sid-levels >= 0, --sid-dim >= 1 and 8 <= --sid-prefix-bits <= 24, got {sid_levels} / {sid_dim} / {sid_prefix_bits}'
        )
    if sid_levels > 0 or sid_items:
        from .extras.semantic_id import attach_sid

        try:
            for s_name, st in (('train', train), ('val', val)):
                attach_sid(st, out, s_name)
        except (FileNotFoundError, ValueError) as e:
            raise click.UsageError(f'{e} (sid-build)') from e
        if sid_levels > train.sid.levels:
            raise click.UsageError(
                f'--sid-levels {sid_levels}: the sid files hold {train.sid.levels} levels (sid-build --levels)'
            )
        sid_cfg = {
            'levels': sid_levels,
            'k': train.sid.k,
            'dim': sid_dim,
            'items': bool(sid_items),
            'prefix_bits': sid_prefix_bits,
        }
        sid_tag = f'_sid{sid_levels}d{sid_dim}{"i" if sid_items else ""}{f"h{sid_prefix_bits}" if sid_prefix_bits != 20 else ""}'
        click.echo(
            f'semantic IDs: files with {train.sid.levels} levels of k {train.sid.k}, the model uses {sid_levels}; item vocabulary '
            f'{train.sid.vocab:,} ({"on" if sid_items else "off"}; warm rows train {np.mean(train.sid.items > 0):.1%}, '
            f'val {np.mean(val.sid.items > 0):.1%}) | table width {sid_dim}'
        )
    train_feeds = None
    if train_cut_day is not None:
        keep = train.day <= train_cut_day
        if not keep.any() or keep.all():
            raise click.UsageError(
                f'--train-cut-day {train_cut_day} keeps {int(keep.sum()):,} of {train.n_feeds:,} train feeds (days '
                f'{int(train.day.min())}..{int(train.day.max())}): it must keep some feeds and drop some'
            )
        train_feeds = np.flatnonzero(keep)
        click.echo(
            f'train cut at day {train_cut_day}: {len(train_feeds):,} of {train.n_feeds:,} feeds (last day '
            f'{int(train.day[train_feeds].max())}; dropped days {sorted(set(np.unique(train.day[~keep]).tolist()))})'
        )

    def _read_feed_table(path: Path) -> pl.DataFrame:
        return pl.read_parquet(path) if str(path).endswith('.parquet') else pl.read_csv(path)

    ex_tag, fw_tag, feed_weight = '', '', None
    if exclude_feeds is not None:
        ids = _read_feed_table(exclude_feeds)['feed_id'].cast(pl.Int64).to_numpy()
        drop = np.isin(train.feed_id.astype(np.int64), ids)
        base = np.arange(train.n_feeds) if train_feeds is None else train_feeds
        kept = base[~drop[base]]
        if not len(kept) or len(kept) == len(base):
            raise click.UsageError(
                f'--exclude-feeds {exclude_feeds}: drops {len(base) - len(kept):,} of {len(base):,} train feeds - it must drop some and keep some'
            )
        train_feeds = kept
        ex_tag = f'_ex{max(1, round((len(base) - len(kept)) / 1000))}k'
        click.echo(
            f'excluded train feeds ({exclude_feeds.name}): {len(base) - len(kept):,} of {len(base):,}; training on {len(kept):,}'
        )
    if feed_weight_file is not None:
        tw = _read_feed_table(feed_weight_file)
        if feed_weight_col not in tw.columns:
            raise click.UsageError(
                f'--feed-weight-col {feed_weight_col} is not a column of {feed_weight_file.name}: {tw.columns}'
            )
        j = (
            pl.DataFrame({'feed_id': train.feed_id.astype(np.int64)})
            .with_row_index('r')
            .join(
                tw.select(pl.col('feed_id').cast(pl.Int64), pl.col(feed_weight_col).cast(pl.Float64).alias('w')),
                on='feed_id',
                how='left',
            )
            .sort('r')
        )
        feed_weight = j['w'].fill_null(1.0).to_numpy().astype(np.float32)
        if not np.isfinite(feed_weight).all() or (feed_weight < 0).any():
            raise click.UsageError(f'--feed-weight-file {feed_weight_file.name}: weights must be finite and >= 0')
        fw_tag = f'_fw{feed_weight_file.stem[:16]}'
        click.echo(
            f'feed weights ({feed_weight_file.name}:{feed_weight_col}): {int((j["w"].is_not_null()).sum()):,} train feeds listed, '
            f'mean weight {feed_weight.mean():.3f}, max {feed_weight.max():.3f}'
        )
    teacher_logp, teacher_meta = None, None
    if kd['kd_weight'] > 0:
        from .nn.distill import load_teacher, teacher_path

        try:
            teacher_logp, teacher_meta = load_teacher(
                teacher_path(out, kd['teacher'], 'train'), train.feed_id, train.offsets, train.item_id
            )
        except (FileNotFoundError, ValueError) as e:
            raise click.UsageError(str(e)) from e

        kd['kd_target'] = teacher_meta.get('target', 'click')
        if teacher_meta.get('split', 'train') != 'train':
            raise click.UsageError(
                f'teacher {kd["teacher"]}: the file was built on {teacher_meta.get("split")}, not train'
            )
        if kd['kd_target'] == 'click' and teacher_meta.get('positions') != 'stored':
            raise click.UsageError(
                f'click teacher {kd["teacher"]} on train must use the stored positions, got {teacher_meta.get("positions")}'
            )
        if kd['kd_target'] == 'relevance' and po['pos_mode'] == 'input':
            raise click.UsageError(
                f'teacher {kd["teacher"]} has target relevance (position-free scores): the student needs --pos-mode tower or none'
            )
    hist = {s: HistoryStore.load(out / f'hist_{s}{hist_suffix}.npz') for s in ('train', 'val')} if history else {}
    hist_test = (
        HistoryStore.load(out / f'hist_test{hist_suffix}.npz')
        if history and (out / f'hist_test{hist_suffix}.npz').exists()
        else None
    )
    if history:
        hist_filter = _check_hist_filters(
            out, hist_suffix, ['train', 'val'] + (['test'] if hist_test is not None else [])
        )
        click.echo(f'history stores hist_*{hist_suffix}: event filter {hist_filter}')
    from .nn.learned_metrics import lm_spec

    try:
        lm_cfg = lm_spec(lm_p, lm_dim, not lm_no_att, not lm_no_feat)
    except ValueError as e:
        raise click.UsageError(str(e)) from e
    if lm_cfg and not history:
        raise click.UsageError('--lm needs --history (the metrics compare the candidates with the history events)')
    lm_tag = (
        (f'_lm{lm_cfg["P"]}x{lm_cfg["r"]}' + ('' if lm_cfg['att'] else 'f') + ('' if lm_cfg['feat'] else 'a'))
        if lm_cfg
        else ''
    )
    if lm_cfg:
        click.echo(
            f'learned metrics: {lm_cfg["P"]} x rank {lm_cfg["r"]} ('
            + ', '.join(
                n
                for n, on in (('attention logits', lm_cfg['att']), ('candidate-token summaries', lm_cfg['feat']))
                if on
            )
            + ')'
        )
    cvb_channels = 0
    if cv_bias:
        if not history:
            raise click.UsageError('--cv-bias needs --history (the bias indexes the history window)')
        if hist_filter != 'none':
            raise click.UsageError(
                f'--cv-bias: the history stores have the event filter {hist_filter}; the bias pairs index the unfiltered window'
            )
        from .nn.attn_bias import attach_cv_bias

        try:
            for s_name, st in (('train', train), ('val', val)):
                attach_cv_bias(st, out, s_name, hist_suffix, hist[s_name].max_len)
        except (FileNotFoundError, ValueError) as e:
            raise click.UsageError(
                f'{e} (cvb-build --split <split>{" --hist-suffix " + hist_suffix if hist_suffix else ""})'
            ) from e
        cvb_channels = train.cvb.n_channels
        click.echo(
            f'co-visitation attention bias: {cvb_channels} channels | rows with links: train {np.mean(np.diff(train.cvb.row_ptr) > 0):.1%}, '
            f'val {np.mean(np.diff(val.cvb.row_ptr) > 0):.1%} | entries train {len(train.cvb.col):,}, val {len(val.cvb.col):,}'
        )
    import re

    masked = [c for c in train.columns if re.search(mask_features, c)] if mask_features else []
    if mask_features:
        click.echo(f'masked {len(masked)} features: {masked}')
    per_feed = pl.DataFrame({'feed_id': val.feed_id, 'day': val.day})
    ft, es, vb = split_val(per_feed, cfg.validation)
    sets = {
        name: np.flatnonzero(np.isin(val.feed_id, f['feed_id'].to_numpy()))
        for name, f in (('val_a_ft', ft), ('val_a_es', es), ('val_b', vb))
    }
    fills = [float(v) for v in cfg.pos_rel_fill_values]
    vc = None
    if val_clicks:
        if val_weight <= 0 or val_batch_feeds < 1:
            raise click.UsageError('--val-clicks needs --val-weight > 0 and --val-batch-feeds >= 1')
        vc = {
            'feeds': sets['val_a_ft'] if val_clicks == 'A' else sets['val_b'],
            'weight': float(val_weight),
            'batch_feeds': int(val_batch_feeds),
        }
    unlabeled = []
    if trans:
        if not (teacher_meta and kd['kd_target'] == 'relevance'):
            raise click.UsageError(
                '--transductive distils the position-free score on feeds without clicks: it needs a relevance teacher '
                '(--teacher <relevance teacher> --kd-weight > 0)'
            )
        from .nn.distill import load_teacher, teacher_path

        want = [m['sha1'] for m in teacher_meta['members']]
        for split in trans:
            if split == 'test' and history and hist_test is None:
                raise click.UsageError(f'--transductive test needs hist_test{hist_suffix}.npz')
            store = val if split == 'val' else load_store(out, 'test', extra)
            if cvb_channels and split == 'test':
                from .nn.attn_bias import attach_cv_bias

                attach_cv_bias(store, out, 'test', hist_suffix, hist_test.max_len)
            if sid_cfg and split == 'test':
                from .extras.semantic_id import attach_sid

                attach_sid(store, out, 'test')
            try:
                logp, meta = load_teacher(
                    teacher_path(out, kd['teacher'], split), store.feed_id, store.offsets, store.item_id
                )
            except (FileNotFoundError, ValueError) as e:
                raise click.UsageError(
                    f'{e} (nn-teacher --name {kd["teacher"]} --split {split} with the same members)'
                ) from e
            if [m['sha1'] for m in meta['members']] != want:
                raise click.UsageError(
                    f'teacher_{kd["teacher"]}_{split}: other members than the train teacher - rebuild it with the same --model list'
                )
            if split == 'val':
                feeds = {
                    'all': np.arange(val.n_feeds),
                    'A': np.sort(np.concatenate([sets['val_a_ft'], sets['val_a_es']])),
                    'B': sets['val_b'],
                }[transductive_val]
            else:
                feeds = np.arange(store.n_feeds)
            unlabeled.append(
                {
                    'store': store,
                    'hist': hist.get('val') if split == 'val' else hist_test,
                    'teacher': logp,
                    'feeds': feeds,
                }
            )

    def named_feeds(split: str, store, flag: str) -> np.ndarray:
        """feed indices of `store` whose person is known (user_id != 0), from the raw impressions of the split"""
        from .data import impression_files, read_feeds

        try:
            users = read_feeds(impression_files(cfg.paths.split(split)), ['feed_id', 'user_id'])
        except FileNotFoundError as e:
            raise click.UsageError(
                f'--{flag}-no-anon reads the user ids of {split} from the raw impressions: {e} '
                f'(--{flag}-anon takes every feed)'
            ) from e
        keep = np.flatnonzero(np.isin(store.feed_id, users.filter(pl.col('user_id') != 0)['feed_id'].to_numpy()))
        if not len(keep):
            raise click.UsageError(f'--{flag}-no-anon: no feed of a named person in {split}')
        return keep

    rc_extra = None
    if rc_cfg and rc_extra_every and (rc_splits != ['val'] or not rc_anon):
        rc_extra = []
        for split in rc_splits:
            if split == 'val':
                rc_extra.append(
                    {
                        'name': 'val',
                        'store': val,
                        'hist': hist['val'],
                        **({} if rc_anon else {'feeds': named_feeds('val', val, 'rc')}),
                    }
                )
                continue
            if hist_test is None:
                raise click.UsageError(f'--rc-extra-split test needs hist_test{hist_suffix}.npz (nn-hist --split test)')
            if not (out / 'feeds_test.npz').exists():
                raise click.UsageError('--rc-extra-split test needs feeds_test.npz (nn-feeds --split test)')
            tstore = next((u['store'] for u in unlabeled if u['store'] is not val), None)
            if tstore is None:
                try:
                    tstore = load_store(out, 'test', extra)
                except (FileNotFoundError, ValueError) as e:
                    raise click.UsageError(f'--rc-extra-split test: {e}') from e
                if cvb_channels:
                    from .nn.attn_bias import attach_cv_bias

                    attach_cv_bias(tstore, out, 'test', hist_suffix, hist_test.max_len)
                if sid_cfg:
                    from .extras.semantic_id import attach_sid

                    attach_sid(tstore, out, 'test')
            rc_extra.append(
                {
                    'name': 'test',
                    'store': tstore,
                    'hist': hist_test,
                    **({} if rc_anon else {'feeds': named_feeds('test', tstore, 'rc')}),
                }
            )
            del tstore
        click.echo(
            'recent-objective extra batches: '
            + ', '.join(
                f'{u["name"]} {u["store"].n_feeds:,} feeds'
                + (f' ({len(u["feeds"]):,} of named people)' if 'feeds' in u else '')
                for u in rc_extra
            )
            + f' (every {rc_extra_every} steps, split drawn in proportion to its feeds; no label read)'
        )
    if pw_cfg and mh['mhm_weight'] > 0:
        raise click.UsageError('--pw-steps is not combined with masked history modelling (--mhm-weight)')
    pw_extra = None
    if pw_cfg and pw_extra_every:
        pw_extra = []
        for split in pw_splits:
            if split == 'val':
                pstore, phist = val, hist['val']
            else:
                if hist_test is None:
                    raise click.UsageError(
                        f'--pw-extra-split test needs hist_test{hist_suffix}.npz (nn-hist --split test)'
                    )
                if not (out / 'feeds_test.npz').exists():
                    raise click.UsageError('--pw-extra-split test needs feeds_test.npz (nn-feeds --split test)')
                pstore = next((u['store'] for u in (rc_extra or []) if u['name'] == 'test'), None)
                if pstore is None:
                    pstore = next((u['store'] for u in unlabeled if u['store'] is not val), None)
                if pstore is None:
                    try:
                        pstore = load_store(out, 'test', extra)
                    except (FileNotFoundError, ValueError) as e:
                        raise click.UsageError(f'--pw-extra-split test: {e}') from e
                    if cvb_channels:
                        from .nn.attn_bias import attach_cv_bias

                        attach_cv_bias(pstore, out, 'test', hist_suffix, hist_test.max_len)
                    if sid_cfg:
                        from .extras.semantic_id import attach_sid

                        attach_sid(pstore, out, 'test')
                phist = hist_test
            pfeeds = None if pw_anon else named_feeds(split, pstore, 'pw')
            pw_extra.append({'name': split, 'store': pstore, 'hist': phist, 'feeds': pfeeds})
            del pstore
        click.echo(
            f'warm-up phase: {pw_steps:,} steps, label-free batches every {pw_extra_every} steps from '
            + ', '.join(
                f'{u["name"]} {u["store"].n_feeds if u["feeds"] is None else len(u["feeds"]):,} of {u["store"].n_feeds:,} feeds'
                for u in pw_extra
            )
            + (' (anonymous feeds included)' if pw_anon else ' (named people only)')
            + '; no label read'
        )
    elif pw_cfg:
        click.echo(f'warm-up phase: {pw_steps:,} steps on train batches only')
    trans_tag = ''
    if trans:
        trans_tag = (
            f'_ns{u_weight:g}'
            + ('v' + ('' if transductive_val == 'all' else transductive_val) if 'val' in trans else '')
            + ('t' if 'test' in trans else '')
            + ('' if u_batch_feeds == NN_TRAIN_DEFAULTS['u_batch_feeds'] else f'b{u_batch_feeds}')
        )
    trans_desc = (
        f' | transductive {"+".join(trans)}{"" if transductive_val == "all" else " (val-" + transductive_val + ")"} '
        f'{sum(len(u["feeds"]) for u in unlabeled):,} feeds w {u_weight:g} batch {u_batch_feeds}'
        if trans
        else ''
    )
    if length_buckets or train.x.dtype != np.float16:
        click.echo(
            f'train store x {train.x.dtype} | batches {"of similar length (length buckets)" if length_buckets else "random"}'
        )
    click.echo(
        f'train feeds {train.n_feeds:,} rows {len(train.target):,}'
        + (
            f' (used: {len(train_feeds):,} feeds'
            + (f' of days <= {train_cut_day}' if train_cut_day is not None else '')
            + ')'
            if train_feeds is not None
            else ''
        )
        + f' | val-A-ft {len(sets["val_a_ft"]):,} es {len(sets["val_a_es"]):,} '
        f'val-B {len(sets["val_b"]):,} | fills {fills} | device {pick_device(nn["device"])} | batch {batch_feeds} lr {lr} '
        f'epochs {epochs} d {d} layers {layers} heads {heads} dropout {dropout} wd {weight_decay:g} | amp {"bf16" if use_amp else "off"} prefetch {prefetch} | '
        f'numeric {_num_emb_desc(ne)} | position {_pos_desc(po)} | weights {_avg_desc(av)}'
        + (
            f' | distill {kd["teacher"]} ({len(teacher_meta["members"])} members, target {kd["kd_target"]}) weight {kd["kd_weight"]:g} '
            f'{_kd_labels_desc(kd)}'
            if teacher_meta
            else ''
        )
        + (
            f' | masked history modelling weight {mh["mhm_weight"]:g} rate {mh["mhm_rate"]:g}'
            if mh['mhm_weight'] > 0
            else ''
        )
        + trans_desc
        + (f' | history-event dropout {hist_drop:g}' if hist_drop > 0 else '')
        + (f' | tricks {trick_desc(tr)}' if tricks_on(tr) else '')
        + (
            f' | val-{val_clicks} clicks {len(vc["feeds"]):,} feeds w {val_weight:g} batch {val_batch_feeds}'
            if vc
            else ''
        )
    )
    num_tag = '' if ne['num_emb'] == 'linear' else f'_{ne["num_emb"]}'
    if ne['num_emb'] == 'tokens':
        num_tag += ''.join(
            f'{k[4]}{ne[k]}' for k in ('tok_dim', 'tok_layers', 'tok_heads') if ne[k] != NN_TRAIN_DEFAULTS[k]
        )
    variant = (
        f'{"b_hist" if history else "b0"}{hist_suffix}{"_init" if init_encoder else ""}{"_masked" if masked else ""}'
        f'{"_x" + "-".join(extra) if extra else ""}{"_cvb" if cvb_channels else ""}{lm_tag}{num_tag}'
        f'{_pos_tag(po)}{_kd_tag(kd)}{_mhm_tag(mh)}{f"_cat{cat_weight:g}" if cat_weight > 0 else ""}{trans_tag}'
        f'{f"_hd{hist_drop:g}" if hist_drop > 0 else ""}{trick_tag(tr)}{z_tag(zh)}{f"_cut{train_cut_day}" if train_cut_day is not None else ""}{ex_tag}{fw_tag}'
        f'{f"_vc{val_clicks}{val_weight:g}b{val_batch_feeds}" if vc else ""}'
        f'{fate_tag}{nxt_tag}{rc_tag}{pw_tag}{sid_tag}'
        f'{"_lb" if length_buckets else ""}'
        f'{_wd_tag(weight_decay)}'
        f'{_avg_tag(av)}_s{seed}'
    )
    _check_overwrite(
        out / f'{label}_{variant}.pt',
        dict(zip(UNTAGGED_SETTINGS, (d, layers, heads, dropout, lr, batch_feeds, epochs))),
    )
    model, res = train_ranker(
        train,
        val,
        sets['val_a_es'],
        {'val_a_ft': sets['val_a_ft'], 'val_b': sets['val_b']},
        fills,
        d=d,
        dropout=dropout,
        weight_decay=weight_decay,
        epochs=epochs,
        batch_feeds=batch_feeds,
        lr=lr,
        eval_every=eval_every,
        device=nn['device'],
        seed=seed,
        max_steps=max_steps,
        hist_train=hist.get('train'),
        hist_val=hist.get('val'),
        n_layers=layers,
        n_heads=heads,
        init_encoder=(out / 'encoder.pt') if init_encoder else None,
        masked_columns=masked,
        release_host=True,
        amp=use_amp,
        prefetch=prefetch,
        score_batch_feeds=score_batch_feeds,
        num_emb=ne,
        position=po,
        averaging=av,
        distill=kd if kd['kd_weight'] > 0 else None,
        teacher_logp=teacher_logp,
        mhm=mh if mh['mhm_weight'] > 0 else None,
        cat_weight=cat_weight,
        unlabeled=unlabeled or None,
        u_weight=u_weight,
        u_batch_feeds=u_batch_feeds,
        hist_drop=hist_drop,
        tricks=tr if tricks_on(tr) else None,
        val_clicks=vc,
        length_buckets=length_buckets,
        train_feeds=train_feeds,
        feed_weight=feed_weight,
        cv_bias=cvb_channels,
        fate={'fate_weight': float(fate_weight)} if fate_weight > 0 else None,
        nxt={'nxt_weight': float(nxt_weight), 'nxt_tau': float(nxt_tau)} if nxt_weight > 0 else None,
        sid=sid_cfg,
        rc=rc_cfg,
        z=z_cfg,
        rc_extra=rc_extra,
        pw=pw_cfg,
        pw_extra=pw_extra,
        lm=lm_cfg,
    )
    del teacher_logp, unlabeled, rc_extra, pw_extra
    from .nn.memory import memory_report

    click.echo(f'training done | {memory_report()}')
    hist_len = hist['train'].max_len if history else 0
    hp = {
        'n_num': train.n_num,
        'd': d,
        'dropout': dropout,
        'weight_decay': weight_decay,
        'epochs': epochs,
        'lr': lr,
        'batch_feeds': batch_feeds,
        'columns': train.columns,
        'history': history,
        'layers': layers,
        'heads': heads,
        'init_encoder': init_encoder,
        'masked': masked,
        'hist_suffix': hist_suffix,
        'fills': fills,
        'amp': use_amp,
        **({'extra': extra} if extra else {}),
        **({'length_buckets': True} if length_buckets else {}),
        **({'cv_bias': cvb_channels} if cvb_channels else {}),
        **({'lm': lm_cfg} if lm_cfg else {}),
        **(
            {
                'fate_k': len(fate_names),
                'fate': {
                    'weight': float(fate_weight),
                    'channels': fate_names,
                    'losses': list(train.fate.losses),
                    'norm': train.fate.norm,
                },
            }
            if fate_names
            else {}
        ),
        **({'nxt': True, 'nxt_hp': {'weight': float(nxt_weight), 'tau': float(nxt_tau)}} if nxt_weight > 0 else {}),
        **({'rc': True, 'rc_hp': rc_cfg} if rc_cfg else {}),
        **(
            {
                'rc': True,
                'pw': pw_cfg,
                'pw_extra_splits': pw_splits if pw_extra_every else [],
                'pw_anon': bool(pw_anon),
                'pw_log': res['pw'],
            }
            if pw_cfg
            else {}
        ),
        **({'rc_extra_splits': rc_splits} if rc_cfg and rc_extra_every and rc_splits != ['val'] else {}),
        **({'rc_anon': False} if not rc_anon else {}),
        **(
            {'z': z_cfg, 'kd_head': zh['kd_head'], 'cl_dim': zh['cl_dim'] if zh['cl_weight'] > 0 else 0}
            if z_cfg
            else {}
        ),
        **({'sid': model.sid_in.spec()} if sid_cfg else {}),
        **(
            {
                'train_cut_day': None if train_cut_day is None else int(train_cut_day),
                'train_feeds_used': int(len(train_feeds)),
            }
            if train_feeds is not None
            else {}
        ),
        **({'exclude_feeds': str(exclude_feeds)} if exclude_feeds is not None else {}),
        **(
            {'feed_weight_file': str(feed_weight_file), 'feed_weight_col': feed_weight_col}
            if feed_weight_file is not None
            else {}
        ),
        **ne,
        **po,
        'aux_head': po['aux_weight'] > 0,
        'weights': av['final'],
        **({'cat_weight': cat_weight} if cat_weight > 0 else {}),
        **(
            {
                'transductive': trans,
                'transductive_val': transductive_val,
                'u_weight': u_weight,
                'u_batch_feeds': u_batch_feeds,
            }
            if trans
            else {}
        ),
        **({'hist_drop': hist_drop} if hist_drop > 0 else {}),
        **({'tricks': tr} if tricks_on(tr) else {}),
        **({'val_clicks': val_clicks, 'val_weight': val_weight, 'val_batch_feeds': val_batch_feeds} if vc else {}),
        'mhm': mh['mhm_weight'] > 0,
        **({'mhm_weight': mh['mhm_weight'], 'mhm_rate': mh['mhm_rate']} if mh['mhm_weight'] > 0 else {}),
        **(
            {
                'teacher': kd['teacher'],
                'kd_weight': kd['kd_weight'],
                'kd_temp': kd['kd_temp'],
                'kd_target': kd['kd_target'],
                'kd_transform': kd['kd_transform'],
                **({'kd_margin': kd['kd_margin']} if kd['kd_transform'] == 'affine' else {}),
                **({'kd_within': kd['kd_within']} if kd['kd_within'] != 1.0 else {}),
                'teacher_members': [m['checkpoint'] for m in teacher_meta['members']],
            }
            if teacher_meta
            else {}
        ),
    }
    save_ranker(model, out / f'{label}_{variant}.pt', hp)
    variants = res.get('variants', {})
    from .nn.averaging import swapped_weights

    for name, var in variants.items():
        with swapped_weights(model, var['state']):
            save_ranker(model, out / f'{label}_{variant}_{name}.pt', {**hp, 'weights': name})
        scores_frame(val, var['val_scores']).write_parquet(out / f'{label}_{variant}_{name}_val.parquet')
    scores_frame(val, res['val_scores']).write_parquet(out / f'{label}_{variant}_val.parquet')
    if 'aux_val_scores' in res:
        scores_frame(val, res['aux_val_scores']).write_parquet(out / f'{label}_{variant}_aux_val.parquet')
    if 'kdh_val_scores' in res:
        scores_frame(val, res['kdh_val_scores']).write_parquet(out / f'{label}_{variant}_kdh_val.parquet')
    if 'fate_val_scores' in res:
        _fate_frame(val, res['fate_val_scores'], res['fate_channels']).write_parquet(
            out / f'{label}_{variant}_fate_val.parquet'
        )
    n_train_rows, n_train_feeds = len(train.target), train.n_feeds
    if train_feeds is not None:
        n_train_rows, n_train_feeds = int(np.diff(train.offsets)[train_feeds].sum()), len(train_feeds)
    del train, hist
    import gc

    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    test_path = out / 'feeds_test.npz'
    if skip_test:
        click.echo('test scores skipped (--skip-test)')
    elif test_path.exists() and (not history or hist_test is not None):
        test = load_store(out, 'test', extra)
        if cvb_channels:
            from .nn.attn_bias import attach_cv_bias

            attach_cv_bias(test, out, 'test', hist_suffix, hist_test.max_len)
        if sid_cfg:
            from .extras.semantic_id import attach_sid

            attach_sid(test, out, 'test')
        tbatch = FeedBatcher(
            test,
            pick_device(nn['device']),
            hist_test,
            masked,
            release_host=True,
            cv_bias=bool(cvb_channels),
            sid=bool(sid_cfg),
        )
        scores_frame(test, score_store(model, tbatch, None, fills, score_batch_feeds, use_amp, prefetch)).write_parquet(
            out / f'{label}_{variant}_test.parquet'
        )
        if model.aux_out is not None:
            scores_frame(
                test, score_store(model, tbatch, None, fills, score_batch_feeds, use_amp, prefetch, output='aux')
            ).write_parquet(out / f'{label}_{variant}_aux_test.parquet')
        if model.kd_out is not None:
            scores_frame(
                test, score_store(model, tbatch, None, fills, score_batch_feeds, use_amp, prefetch, output='kdh')
            ).write_parquet(out / f'{label}_{variant}_kdh_test.parquet')
        if model.fate_out is not None:
            from .nn.ranker import score_fate

            _fate_frame(
                test, score_fate(model, tbatch, None, score_batch_feeds, use_amp, prefetch), fate_names
            ).write_parquet(out / f'{label}_{variant}_fate_test.parquet')
        for name, var in variants.items():
            with swapped_weights(model, var['state']):
                scores_frame(
                    test, score_store(model, tbatch, None, fills, score_batch_feeds, use_amp, prefetch)
                ).write_parquet(out / f'{label}_{variant}_{name}_test.parquet')
    elif history:
        click.echo('hist_test.npz missing: test scores not written (run nn-hist --split test)')
    row = {
        'exp': label,
        'variant': variant,
        'train_rows': n_train_rows,
        'train_feeds': n_train_feeds,
        'best_iter': res['best_step'],
        'val_a_ft': round(res['val_a_ft'], 5),
        'val_b': round(res['val_b'], 5),
        'val_b_se': round(res['val_b_se'], 5),
        'seconds': res['seconds'],
        'notes': f'd {d} dropout {dropout} lr {lr} epochs {epochs} batch {batch_feeds} fills {fills}'
        + ('' if weight_decay == NN_TRAIN_DEFAULTS['weight_decay'] else f' wd {weight_decay:g}')
        + (' amp bf16' if use_amp else '')
        + (f' history{hist_suffix} L{hist_len} layers {layers} heads {heads} init {init_encoder}' if history else '')
        + (f' masked {len(masked)}: {mask_features}' if masked else '')
        + ('' if ne['num_emb'] == 'linear' else f' numeric {_num_emb_desc(ne)}')
        + ('' if not _pos_tag(po) else f' position {_pos_desc(po)}')
        + (f' aux val-A-ft {res["aux_val_a_ft"]:.5f} val-B {res["aux_val_b"]:.5f}' if 'aux_val_b' in res else '')
        + (f' weights {av["final"]}' if 'final' in res else '')
        + (
            f' distill {kd["teacher"]} ({kd["kd_target"]}) w {kd["kd_weight"]:g} {_kd_labels_desc(kd)}'
            if teacher_meta
            else ''
        )
        + (f' mhm w {mh["mhm_weight"]:g} rate {mh["mhm_rate"]:g}' if mh['mhm_weight'] > 0 else '')
        + trans_desc.replace(' | ', ' ')
        + (f' hist-drop {hist_drop:g}' if hist_drop > 0 else '')
        + (f' tricks {trick_desc(tr)}' if tricks_on(tr) else '')
        + (f' train days <= {train_cut_day}' if train_cut_day is not None else '')
        + (f' excluded {ex_tag[3:]} feeds' if ex_tag else '')
        + (f' cv-bias {cvb_channels} channels' if cvb_channels else '')
        + (f' lm {lm_cfg["P"]}x{lm_cfg["r"]}' if lm_cfg else '')
        + (f' fate w {fate_weight:g} {"+".join(fate_names)}' if fate_names else '')
        + (f' val-{val_clicks} clicks w {val_weight:g} batch {val_batch_feeds}' if vc else '')
        + ''.join(
            f' | {n} val-A-ft {v["val_a_ft"]:.5f} val-B {v["val_b"]:.5f} es {v["val_a_es"]:.5f}'
            for n, v in variants.items()
        ),
    }
    cfg.paths.artifacts.mkdir(parents=True, exist_ok=True)
    _append_log(cfg.paths.artifacts / 'experiments.csv', row)
    (out / f'{label}_{variant}_log.json').write_text(json.dumps(res['log'], indent=1))
    where = f'@ step {res["best_step"]}' if res.get('final', 'best') == 'best' else f'({res["final"]})'
    click.echo(
        f'[{label}/{variant}] val-B {res["val_b"]:.5f} ± {res["val_b_se"]:.4f}  val-A-ft {res["val_a_ft"]:.5f}  '
        f'val-A-es {res["val_a_es"]:.5f} {where}  {res["seconds"]}s | {memory_report()}'
    )
    for name, var in variants.items():
        click.echo(
            f'[{label}/{variant}] weights {name}: val-B {var["val_b"]:.5f} ± {var["val_b_se"]:.4f}  val-A-ft {var["val_a_ft"]:.5f}  '
            f'val-A-es {var["val_a_es"]:.5f}  (diff {var["val_b"] - res["val_b"]:+.5f} / {var["val_a_ft"] - res["val_a_ft"]:+.5f}'
            f' vs {res.get("final", "best")}) -> {label}_{variant}_{name}_{{val,test}}.parquet'
        )
    if 'aux_val_b' in res:
        click.echo(
            f'[{label}/{variant}] production-order head alone: val-B {res["aux_val_b"]:.5f} ± {res["aux_val_b_se"]:.4f}  '
            f'val-A-ft {res["aux_val_a_ft"]:.5f} -> {label}_{variant}_aux_{{val,test}}.parquet'
        )


@main.command('nn-bench')
@click.option('--history/--no-history', default=True, show_default=True)
@click.option('--steps', default=200, show_default=True)
@click.option('--batch-feeds', 'batch_list', type=int, multiple=True, default=[64, 256], show_default=True)
@click.option(
    '--amp', 'amp_list', type=click.Choice(['off', 'on']), multiple=True, default=['off', 'on'], show_default=True
)
@click.option('--prefetch', 'prefetch_list', type=int, multiple=True, default=[0, 4], show_default=True)
@click.option(
    '--num-emb',
    'num_list',
    type=click.Choice(['linear', 'ple', 'plr', 'tokens']),
    multiple=True,
    default=None,
    help='numeric inputs to compare (default: config nn.train.num_emb)',
)
@click.pass_obj
def nn_bench(cfg, history, steps, batch_list, amp_list, prefetch_list, num_list):
    """Training-step speed on this machine for each batch / bf16 / prefetch combination (uses the config's train stores and
    model defaults; nothing is saved). Epoch time = feeds / feeds_per_s."""
    import torch

    from .nn.feeds import FeedStore
    from .nn.histories import HistoryStore
    from .nn.memory import memory_report
    from .nn.pretrain import pick_device
    from .nn.ranker import FeedBatcher, FeedRanker, HistoryFeedRanker, benchmark_steps

    nn = _nn_cfg(cfg)
    tc = _nn_train_cfg(nn)
    out, dev = nn['out_dir'], pick_device(nn['device'])
    train = FeedStore.load(out / 'feeds_train.npz')
    hist = HistoryStore.load(out / 'hist_train.npz') if history else None
    batcher = FeedBatcher(train, dev, hist, release_host=True)
    click.echo(
        f'{train.n_feeds:,} feeds, {len(train.target):,} rows | device {dev} | d {tc["d"]} layers {tc["layers"]} heads {tc["heads"]} | {memory_report()}'
    )
    rows = []
    combos = [
        (mode, bf, amp, pf)
        for mode in (num_list or [tc['num_emb']])
        for bf in batch_list
        for amp in amp_list
        for pf in prefetch_list
    ]
    for mode, bf, amp, pf in combos:
        ne = {
            'num_emb': mode,
            'num_bins': tc['num_bins'],
            'num_dim': tc['num_dim'],
            'num_sigma': float(tc['num_sigma']),
            'tok_dim': tc['tok_dim'],
            'tok_layers': tc['tok_layers'],
            'tok_heads': tc['tok_heads'],
            'columns': train.columns,
        }
        torch.manual_seed(0)
        model = (
            HistoryFeedRanker(
                train.n_num,
                d=tc['d'],
                dropout=tc['dropout'],
                n_layers=tc['layers'],
                n_heads=tc['heads'],
                max_hist=hist.max_len,
                **ne,
            )
            if history
            else FeedRanker(train.n_num, d=tc['d'], dropout=tc['dropout'], **ne)
        ).to(dev)
        r = {'num_emb': mode, **benchmark_steps(model, batcher, train.n_feeds, bf, steps, amp == 'on', pf)}
        rows.append(r)
        click.echo(
            f'  numeric {mode:6s} batch {bf:4d} amp {amp:3s} prefetch {pf}: {r["s_per_step"] * 1000:7.1f} ms/step  '
            f'{r["feeds_per_s"]:8.0f} feeds/s  epoch {train.n_feeds / r["feeds_per_s"] / 60:6.1f} min'
        )
    best = max(rows, key=lambda r: r['feeds_per_s'])
    click.echo(
        f'fastest: numeric {best["num_emb"]} batch {best["batch_feeds"]} amp {"on" if best["amp"] else "off"} prefetch {best["prefetch"]} | '
        f'{memory_report()}'
    )


@main.command('nn-finetune')
@click.option(
    '--model',
    'model_path',
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help='nn-train checkpoint (.pt)',
)
@click.option(
    '--on',
    'mode',
    type=click.Choice(['val-a', 'val-b', 'all']),
    required=True,
    help='val-a: report on held-out val-B; val-b: report on held-out val-A (out-of-fold pair with val-a); all: for the submission',
)
@click.option('--epochs', type=int, default=3, show_default=True)
@click.option('--lr', type=float, default=1e-4, show_default=True)
@click.option('--batch-feeds', type=int, default=32, show_default=True)
@click.option('--weight-decay', type=float, default=0.01, show_default=True)
@click.option(
    '--pos-mode',
    type=click.Choice(['fill-batch', 'perm']),
    default='fill-batch',
    show_default=True,
    help='fill-batch: one grid fill for the whole batch (J2 recipe, measured better); perm: random display order per feed and step',
)
@click.option('--seed', type=int, default=0, show_default=True)
@click.option(
    '--label',
    default=None,
    help='output name; default <checkpoint stem>_ft-<on>-<pos-mode>-s<seed> (with replay: '
    '...-<pos-mode>-rp<replay feeds>d<days>-s<seed>)',
)
@click.option('--mask-features', default=None, help='older masked checkpoints only: the regex used in nn-train')
@click.option('--hist-suffix', default=None, help='history store suffix (default: from the checkpoint)')
@click.option(
    '--replay-feeds',
    type=int,
    default=0,
    show_default=True,
    help='replay: this many recent TRAIN feeds, in batches shuffled in between the val batches of every epoch and trained as '
    'nn-train trained them, without a teacher (true display positions, position tower with its dropout, aux '
    "production-order loss; the checkpoint's extra blocks are loaded for them). Anchors the step towards val - "
    'val-only fine-tuning hurt full-size models (I8). 0 = off, the recipe as before. Recommended: --lr 1e-5 --epochs 1 '
    '--replay-feeds 30000 --replay-last-days 3, on a checkpoint trained WITHOUT a teacher',
)
@click.option(
    '--replay-feed-file',
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help='replay: take exactly the train feeds listed in this parquet (column feed_id) instead of the last days, e.g. the '
    'randomised train feeds (solution/random_feeds_2026-11-15/dval_feeds.parquet); --replay-feeds caps their number',
)
@click.option(
    '--replay-last-days',
    type=int,
    default=3,
    show_default=True,
    help="replay: the feeds are drawn from the last D distinct days of the train store (days with < 1% of the busiest day's "
    'feeds are tails past midnight, not days)',
)
@click.option(
    '--warmup-share',
    type=float,
    default=None,
    help='linear learning-rate warm-up over this share of the steps, then constant (default: 0 = constant, as before; 0.05 '
    'with --replay-feeds)',
)
@click.pass_obj
def nn_finetune(
    cfg,
    model_path,
    mode,
    epochs,
    lr,
    batch_feeds,
    weight_decay,
    pos_mode,
    seed,
    label,
    mask_features,
    hist_suffix,
    replay_feeds,
    replay_last_days,
    warmup_share,
    replay_feed_file=None,
):
    """Fine-tune an nn-train checkpoint on val (random display order, unbiased labels; J2) with a fixed recipe, no early stopping.
    Writes <label>.pt, <label>_val.parquet (all val rows), <label>_heldout_val.parquet (held-out feeds only, for out-of-fold
    stacking), <label>_test.parquet and an experiments.csv row with the held-out NDCG and its paired gain over the checkpoint.
    With --replay-feeds the val batches are mixed with batches of recent train feeds (nn/replay.py; see the option)."""
    import gc

    import torch

    from .fit import _append_log
    from .nn.feeds import FeedStore
    from .nn.finetune import finetune, split_feeds
    from .nn.histories import HistoryStore
    from .nn.memory import memory_report
    from .nn.pretrain import pick_device
    from .nn.ranker import (
        FeedBatcher,
        load_ranker_checkpoint,
        ranker_from_hparams,
        save_ranker,
        score_store,
        scores_frame,
    )
    from .rescore import masked_columns_of

    nn = _nn_cfg(cfg)
    out = nn['out_dir']
    hp, state = load_ranker_checkpoint(model_path)
    if 'finetune' in hp:
        raise click.UsageError(f'{model_path.name} is already fine-tuned; fine-tune the train-only checkpoint instead')
    suffix = hp.get('hist_suffix', '') if hist_suffix is None else hist_suffix
    history = bool(hp.get('history'))
    from .nn.extra import load_store

    val = load_store(out, 'val', hp.get('extra', []))
    if val.columns != list(hp['columns']):
        raise click.UsageError(f'feeds_val.npz columns differ from {model_path.name}: wrong config / nn out_dir')
    hist = HistoryStore.load(out / f'hist_val{suffix}.npz') if history else None
    masked = masked_columns_of(hp, val.columns, mask_features, model_path)
    dev = pick_device(nn['device'])
    model = ranker_from_hparams(hp, state, hist.max_len if history else None)
    fills = [float(v) for v in cfg.pos_rel_fill_values]
    train_feeds, heldout = split_feeds(val.day, cfg.validation.val_b_from_day, mode)
    if replay_feeds < 0 or replay_last_days < 1:
        raise click.UsageError(
            f'need --replay-feeds >= 0 and --replay-last-days >= 1, got {replay_feeds} / {replay_last_days}'
        )
    warmup_share = (0.05 if replay_feeds else 0.0) if warmup_share is None else float(warmup_share)
    if not 0.0 <= warmup_share < 1.0:
        raise click.UsageError(f'--warmup-share must be in [0, 1), got {warmup_share:g}')
    label = (
        label
        or f'{model_path.stem}_ft-{mode}-{pos_mode}{f"-rp{replay_feeds}d{replay_last_days}" if replay_feeds else ""}-s{seed}'
    )
    click.echo(
        f'fine-tune {model_path.name} on {mode}: {len(train_feeds):,} feeds, held-out {0 if heldout is None else len(heldout):,} | '
        f'epochs {epochs} lr {lr} batch {batch_feeds} wd {weight_decay} pos {pos_mode} seed {seed} | masked {len(masked)} | device {dev}'
    )
    batcher = FeedBatcher(val, dev, hist, masked, release_host=True)
    from .nn.ranker import resolve_amp

    tc = _nn_train_cfg(nn)
    use_amp, sbf, pf = resolve_amp(tc['amp'], dev), tc['score_batch_feeds'], tc['prefetch']
    replay, replay_info = None, {}
    if replay_feeds:
        from .nn.production import pos_hparams
        from .nn.replay import load_hist_feeds, load_store_feeds, replay_sample

        for f in ['feeds_train.npz'] + ([f'hist_train{suffix}.npz'] if history else []):
            if not (out / f).exists():
                raise click.UsageError(f'--replay-feeds needs {out / f}')
        with np.load(out / 'feeds_train.npz') as z:
            train_day = z['day']
        if replay_feed_file is not None:
            with np.load(out / 'feeds_train.npz') as z:
                tfid = z['feed_id'].astype(np.int64)
            want = pl.read_parquet(replay_feed_file).get_column('feed_id').cast(pl.Int64).to_numpy()
            pos_of = np.flatnonzero(np.isin(tfid, want))
            if not len(pos_of):
                raise click.UsageError(f'--replay-feed-file: none of its {len(want):,} feeds is in feeds_train.npz')
            if len(pos_of) > replay_feeds:
                pos_of = np.sort(np.random.default_rng(seed + 7).choice(pos_of, size=replay_feeds, replace=False))
            r_idx, r_days, r_pool = pos_of.astype(np.int64), sorted({int(d) for d in train_day[pos_of]}), int(len(want))
        else:
            r_idx, r_days, r_pool = replay_sample(train_day, replay_feeds, replay_last_days, seed)
        r_how: dict = {}
        try:
            rstore = load_store_feeds(out, 'train', hp.get('extra', []), r_idx, how=r_how)
            rhist = load_hist_feeds(out / f'hist_train{suffix}.npz', r_idx, rstore.feed_id) if history else None
        except (FileNotFoundError, ValueError) as e:
            raise click.UsageError(f'--replay-feeds: {e}') from e
        if rstore.columns != list(hp['columns']):
            raise click.UsageError(
                f'feeds_train.npz columns (with the blocks {hp.get("extra", [])}) differ from {model_path.name}'
            )
        r_pos = {k: v for k, v in pos_hparams(hp).items() if k != 'pos_mode'}

        skipped = [
            k
            for k in (
                'teacher',
                'rc',
                'mhm',
                'tricks',
                'hist_drop',
                'cat_weight',
                'fate',
                'nxt',
                'z',
                'transductive',
                'val_clicks',
            )
            if hp.get(k)
        ]
        replay = {
            'batcher': FeedBatcher(rstore, dev, rhist, masked, release_host=True),
            'feeds': np.arange(rstore.n_feeds),
            'position': r_pos,
        }
        replay_info = {
            'replay_feeds': int(replay_feeds),
            'replay_last_days': int(replay_last_days),
            'replay': {
                'feeds': int(rstore.n_feeds),
                'rows': int(len(rstore.target)),
                'days': r_days,
                'pool_feeds': r_pool,
                'position': {'pos_mode': pos_hparams(hp)['pos_mode'], **r_pos},
                'not_replayed': skipped,
            },
        }
        click.echo(
            f'replay: {rstore.n_feeds:,} train feeds ({len(rstore.target):,} rows) of the {r_pool:,} from days {r_days} on | position '
            f'{_pos_desc(pos_hparams(hp))} | lr warm-up over {warmup_share:.0%} of the steps | read: '
            f'{", ".join(f"{k} {v}" for k, v in r_how.items())}'
            + (f' | NOT replayed (click + position + aux loss only): {", ".join(skipped)}' if skipped else '')
        )
        if hp.get('teacher'):
            click.echo(
                f'  note: {model_path.name} was trained with the teacher {hp["teacher"]}; the replay batches are trained without it '
                f'(the recipe is meant for a checkpoint trained without a teacher)'
            )
        del rstore, rhist
    res = finetune(
        model,
        val,
        hist,
        train_feeds,
        heldout,
        fills,
        dev,
        masked,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        batch_feeds=batch_feeds,
        pos_mode=pos_mode,
        seed=seed,
        batcher=batcher,
        log=click.echo,
        amp=use_amp,
        score_batch_feeds=sbf,
        **({'replay': replay} if replay else {}),
        **({'warmup_share': warmup_share} if warmup_share else {}),
    )
    del replay
    ft_info = {
        'base': model_path.name,
        'on': mode,
        'epochs': epochs,
        'lr': lr,
        'batch_feeds': batch_feeds,
        'weight_decay': weight_decay,
        'pos_mode': pos_mode,
        'seed': seed,
        'train_feeds': int(len(train_feeds)),
        **replay_info,
        **({'warmup_share': warmup_share} if warmup_share else {}),
    }
    save_ranker(
        model, out / f'{label}.pt', {**hp, 'masked': masked, 'hist_suffix': suffix, 'fills': fills, 'finetune': ft_info}
    )
    scores = score_store(model, batcher, None, fills, sbf, use_amp, pf)
    frame = scores_frame(val, scores)
    frame.write_parquet(out / f'{label}_val.parquet')
    if heldout is not None:
        held_ids = pl.Series(val.feed_id[heldout].astype(np.int64))
        frame.filter(pl.col('feed_id').is_in(held_ids)).write_parquet(out / f'{label}_heldout_val.parquet')
    del batcher, val, hist
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    test_path = out / 'feeds_test.npz'
    if test_path.exists() and (not history or (out / f'hist_test{suffix}.npz').exists()):
        test = load_store(out, 'test', hp.get('extra', []))
        th = HistoryStore.load(out / f'hist_test{suffix}.npz') if history else None
        scores_frame(
            test,
            score_store(model, FeedBatcher(test, dev, th, masked, release_host=True), None, fills, sbf, use_amp, pf),
        ).write_parquet(out / f'{label}_test.parquet')
    else:
        click.echo('test stores missing: test scores not written')
    delta = res.delta
    held_name = {'val-a': 'val-B', 'val-b': 'val-A'}.get(mode)
    row = {
        'exp': label,
        'variant': f'ft-{mode}',
        'train_rows': '',
        'train_feeds': int(len(train_feeds)),
        'best_iter': epochs,
        'val_a_ft': round(float(res.heldout.mean()), 5) if mode == 'val-b' else '',
        'val_b': round(float(res.heldout.mean()), 5) if mode == 'val-a' else '',
        'val_b_se': round(float(res.heldout.std() / np.sqrt(len(res.heldout))), 5) if mode == 'val-a' else '',
        'seconds': round(res.seconds, 1),
        'notes': f'fine-tune of {model_path.name} on {mode}, {epochs} ep, lr {lr}, batch {batch_feeds}, pos {pos_mode}, seed {seed}'
        + (
            f', replay {replay_info["replay"]["feeds"]} train feeds of days {replay_info["replay"]["days"]} on, warm-up '
            f'{warmup_share:g}'
            if replay_info
            else ''
        )
        + (
            f'; held-out {held_name} (all {len(heldout)} feeds) {res.base_heldout.mean():.5f} -> {res.heldout.mean():.5f}, '
            f'paired {delta[0]:+.5f} ± {delta[1]:.5f}'
            if delta
            else '; no held-out set'
        ),
    }
    _append_log(cfg.paths.artifacts / 'experiments.csv', row)
    (out / f'{label}_log.json').write_text(json.dumps({'finetune': ft_info, 'epochs': res.epochs}, indent=1))
    if delta:
        click.echo(
            f'[{label}] held-out {held_name}: {res.base_heldout.mean():.5f} -> {res.heldout.mean():.5f}  '
            f'Δ {delta[0]:+.5f} ± {delta[1]:.5f}  {res.seconds:.0f}s | {memory_report()}'
        )
    else:
        click.echo(
            f'[{label}] fine-tuned on all val ({len(train_feeds):,} feeds), {res.seconds:.0f}s | {memory_report()}'
        )
    click.echo(
        f'  files: {out / label}.pt, _val.parquet{", _heldout_val.parquet" if heldout is not None else ""}, _test.parquet'
    )


@main.command('cv-layer')
@click.option(
    '--teacher',
    required=True,
    help='teacher whose val log-probabilities are the fixed offset (teacher_<name>_val.npy, nn-teacher)',
)
@click.option(
    '--name',
    required=True,
    help='writes cv_layer_<name>.json and the term sources extra_src/term_<name>_<split>/ (nn-teacher --add-term)',
)
@click.option(
    '--form',
    type=click.Choice(['v0', 'v10']),
    default='v10',
    show_default=True,
    help='v0 = [1(n20>0), log1p n20] (the №34 layer); v10 = the 11-column layer of №35 (extras/covis.py design)',
)
@click.option(
    '--source',
    'sources',
    multiple=True,
    required=True,
    help='<split>=<dir|parquet>: the cv sources of extra-build --kind cv (val required: the fit; every split gets a term)',
)
@click.option('--l2', type=float, default=1e-3, show_default=True)
@click.pass_obj
def cv_layer(cfg, teacher, name, form, sources, l2):
    """Stage M: the co-engagement layer on top of a teacher, fitted on val-A-ft ONLY (val-A-es and val-B untouched, so decisions on val-B
    stay clean) with the teacher's val log-probabilities as the offset; writes the weights and per-row terms term = design(cv) @ w for
    every given split (0 where the block is missing). The teacher then carries the val / test strength of co-engagement into the soft
    labels on train, where the same feature is 2.5-3 times weaker ()."""
    import re

    from .experiments import split_val
    from .extras.covis import COLUMNS, design, fit_layer
    from .metrics import per_feed_ndcg_fast
    from .nn.distill import load_teacher, teacher_path
    from .nn.extra import _store_keys, aligned_values

    if not re.fullmatch(r'[A-Za-z0-9.-]+', name):
        raise click.UsageError("--name: letters, digits, '.' and '-' only")
    out = _nn_cfg(cfg)['out_dir']
    src = {}
    for spec in sources:
        key, _, path = spec.partition('=')
        pth = Path(path)
        files = sorted(pth.glob('*.parquet')) if pth.is_dir() else [pth]
        if key not in ('train', 'val', 'test') or not files:
            raise click.UsageError(f'bad --source {spec!r}')
        src[key] = files
    if 'val' not in src:
        raise click.UsageError('--source val=... is required (the layer is fitted on val-A-ft)')
    with np.load(out / 'feeds_val.npz') as z:
        fid, off, iid, y, day = (z[k] for k in ('feed_id', 'offsets', 'item_id', 'target', 'day'))
    fid, off, iid = fid.astype(np.int64), off.astype(np.int64), iid.astype(np.int64)
    try:
        offset, tmeta = load_teacher(teacher_path(out, teacher, 'val'), fid, off, iid)
    except (FileNotFoundError, ValueError) as e:
        raise click.UsageError(str(e)) from e
    if tmeta.get('term'):
        raise click.UsageError(f'teacher {teacher} already carries a term: fit the layer on the plain teacher')
    vals = aligned_values(src['val'], fid, off, iid, list(COLUMNS))
    X, ok = design({c: vals[:, j] for j, c in enumerate(COLUMNS)}, form)
    if not ok.all():
        raise click.UsageError('the val cv source has missing rows: val / test must have the block on every row')
    ft, es, vb = split_val(pl.DataFrame({'feed_id': fid, 'day': day}), cfg.validation)
    m = np.diff(off)
    rows_ft = np.repeat(np.isin(fid, ft['feed_id'].to_numpy()), m)
    w = fit_layer(offset.astype(np.float64), X, y.astype(np.float64), off, rows_ft, l2)
    fr = np.repeat(fid, m)
    p0 = per_feed_ndcg_fast(fr, y, offset)[1]
    p1 = per_feed_ndcg_fast(fr, y, offset + X @ w)[1]
    ia, ib = np.isin(fid, ft['feed_id'].to_numpy()), np.isin(fid, vb['feed_id'].to_numpy())
    rep = {
        'val_a_ft_in_sample': float((p1 - p0)[ia].mean()),
        'val_b': float((p1 - p0)[ib].mean()),
        'val_b_se': float((p1 - p0)[ib].std() / np.sqrt(ib.sum())),
    }
    info = {
        'name': name,
        'teacher': teacher,
        'form': form,
        'weights': [float(v) for v in w],
        'fitted_on': 'val-A-ft',
        'n_feeds_fit': int(ia.sum()),
        'l2': l2,
        'gain': rep,
        'covered_val': float((X[:, 0] > 0).mean()),
        'terms': {},
    }
    click.echo(
        f'cv-layer {name} ({form}) on teacher {teacher}: weights {np.round(w, 4).tolist()} | NDCG gain val-A-ft (in-sample) '
        f'{rep["val_a_ft_in_sample"]:+.5f}, val-B {rep["val_b"]:+.5f} ± {rep["val_b_se"]:.5f}'
    )
    for split, files in src.items():
        sf, so, si = (fid, off, iid) if split == 'val' else _store_keys(out, split)
        v = vals if split == 'val' else aligned_values(files, sf, so, si, list(COLUMNS))
        Xs, oks = design({c: v[:, j] for j, c in enumerate(COLUMNS)}, form)
        term = (Xs @ w).astype(np.float32)
        dst = out / 'extra_src' / f'term_{name}_{split}'
        dst.mkdir(parents=True, exist_ok=True)
        for old in dst.glob('*.parquet'):
            old.unlink()
        frame = pl.DataFrame({'feed_id': np.repeat(sf, np.diff(so)), 'item_id': si, 'term': term})
        bounds = np.linspace(0, frame.height, 9).astype(int)
        for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
            frame.slice(a, b - a).write_parquet(dst / f'part-{i:02d}.parquet')
        info['terms'][split] = {
            'dir': str(dst),
            'rows': int(frame.height),
            'block_present': float(oks.mean()),
            'nonzero': float((term != 0).mean()),
        }
        click.echo(
            f'  {split}: term on {(term != 0).mean():.1%} of {frame.height:,} rows (block present on {oks.mean():.1%}) -> {dst}'
        )
    (out / f'cv_layer_{name}.json').write_text(json.dumps(info, indent=1))
    click.echo(f'cv-layer -> {out / f"cv_layer_{name}.json"}')


@main.command('nn-teacher')
@click.option(
    '--name', required=True, help='teacher name: writes teacher_<name>_<split>.npy (+ .json) to the nn out_dir'
)
@click.option(
    '--model',
    'models',
    type=click.Path(exists=True, path_type=Path),
    multiple=True,
    required=True,
    help="nn-train checkpoint of a member (repeatable); members must have been trained on the config's stores",
)
@click.option(
    '--split',
    'splits',
    type=click.Choice(['train', 'val', 'test']),
    multiple=True,
    default=['train'],
    show_default=True,
    help="train: the soft labels (see --target); val/test: the members' inference scores (marginalised over the config fills)",
)
@click.option(
    '--target',
    type=click.Choice(['click', 'relevance']),
    default='click',
    show_default=True,
    help='train labels: click = click logits at the stored display positions (score + tower for tower members), relevance = '
    "the members' inference scores; relevance distils the student's position-free score (tower students; )",
)
@click.option(
    '--length-sort',
    is_flag=True,
    help='score in batches of feeds of similar length (stores with every train candidate: ~3x less padding; same scores up to '
    'float rounding)',
)
@click.option(
    '--add-term',
    'terms',
    multiple=True,
    help="<split>=<dir|parquet> with feed_id, item_id, term for every store row: added to the ensemble's log-probabilities "
    'before the per-feed renormalisation (a layer on top of the teacher, e.g. cv-layer); repeat per split',
)
@click.pass_obj
def nn_teacher(cfg, name, models, splits, target, length_sort, terms):
    """Self-distillation teacher (nn/distill.py): every member scores the split (scores cached per checkpoint in
    teacher_cache/), the ensemble = mean of per-feed log-softmax, saved as per-row log-probabilities. Reports the softness of
    the labels on train and the NDCG of members and ensemble on val."""
    import re

    import torch

    from .experiments import split_val
    from .nn.distill import build_teacher, softness
    from .nn.pretrain import pick_device
    from .nn.ranker import ndcg_of, resolve_amp

    if not re.fullmatch(r'[A-Za-z0-9.-]+', name):
        raise click.UsageError("--name: letters, digits, '.' and '-' only (it becomes part of file and variant names)")
    nn = _nn_cfg(cfg)
    tc = _nn_train_cfg(nn)
    amp = resolve_amp(tc['amp'], pick_device(nn['device']))
    fills_cfg = [float(v) for v in cfg.pos_rel_fill_values]
    term_src = {}
    for spec in terms:
        key, _, path = spec.partition('=')
        pth = Path(path)
        files = sorted(pth.glob('*.parquet')) if pth.is_dir() else [pth]
        if key not in splits or not files or not all(f.exists() for f in files):
            raise click.UsageError(
                f'--add-term {spec!r}: expected <one of --split {list(splits)}>=<dir with parquet | parquet>'
            )
        term_src[key] = files
    for split in splits:
        stored = split == 'train' and target == 'click'
        term, term_info = None, None
        if split in term_src:
            from .nn.distill import file_sha1
            from .nn.extra import _store_keys, aligned_values

            fid, off, iid = _store_keys(nn['out_dir'], split)
            term = aligned_values(term_src[split], fid, off, iid, ['term'])[:, 0].astype(np.float64)
            if not np.isfinite(term).all():
                raise click.UsageError(
                    f'--add-term {split}: {int((~np.isfinite(term)).sum())} missing / non-finite values'
                )
            term_info = {'source': [str(f) for f in term_src[split]], 'sha1': [file_sha1(f) for f in term_src[split]]}
            click.echo(
                f'[teacher {name}] {split}: + term from {len(term_src[split])} files, nonzero on {(term != 0).mean():.1%} of rows'
            )
        elif term_src:
            raise click.UsageError(
                f'--add-term is given for {sorted(term_src)} but not for {split}: a teacher with a layer needs it on every split'
            )
        click.echo(
            f'[teacher {name}] {split}: {len(models)} members, target {target if split == "train" else "relevance"}, '
            f'positions {"stored" if stored else fills_cfg}'
        )
        try:
            res = build_teacher(
                nn['out_dir'],
                name,
                list(models),
                split,
                fills_cfg,
                nn['device'],
                batch_feeds=tc['score_batch_feeds'],
                amp=amp,
                prefetch=tc['prefetch'],
                log=click.echo,
                target=target,
                length_sort=length_sort,
                term=term,
                term_info=term_info,
            )
        except ValueError as e:
            raise click.UsageError(str(e)) from e
        store, logp = res['store'], res['logp']
        if split == 'train':
            sf = softness(logp, store.target, store.offsets)
            click.echo(
                f'[teacher {name}] train labels: mass on clicks {sf["click_mass"]:.3f} (uniform {sf["uniform_mass"]:.3f}), '
                f'entropy {sf["entropy"]:.2f} nats (ln M {sf["log_m"]:.2f})'
            )
        elif split == 'val':
            per_feed = pl.DataFrame({'feed_id': store.feed_id, 'day': store.day})
            ft, _, vb = split_val(per_feed, cfg.validation)
            ia = np.flatnonzero(np.isin(store.feed_id, ft['feed_id'].to_numpy()))
            ib = np.flatnonzero(np.isin(store.feed_id, vb['feed_id'].to_numpy()))
            for stem, sc in [*res['members'].items(), ('ensemble', logp)]:
                (a, _), (b, b_se) = ndcg_of(store, ia, sc), ndcg_of(store, ib, sc)
                click.echo(f'  {stem:<44} val-B {b:.5f} ± {b_se:.4f}  val-A-ft {a:.5f}')
        click.echo(f'[teacher {name}] {split} -> {res["path"]}')


@main.command('rescore')
@click.option(
    '--model',
    'model_path',
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help='LightGBM .txt / CatBoost .cbm (features from the config artifacts) or nn-train .pt (stores from the config nn out_dir)',
)
@click.option('--fills', default=None, help='comma-separated position fills; default: the config grid (uniform, D11)')
@click.option(
    '--split', 'splits', type=click.Choice(['val', 'test']), multiple=True, default=['val', 'test'], show_default=True
)
@click.option(
    '--label', default=None, help='output name: <label>_{val,test}.parquet; default <model stem>_r<number of fills>'
)
@click.option(
    '--mask-features',
    default=None,
    help='NN only, older checkpoints: the regex used in nn-train (newer ones record it)',
)
@click.option(
    '--hist-suffix', default=None, help='NN only: history store suffix (default: from the checkpoint, else none)'
)
@click.option(
    '--extra-tag',
    default=None,
    help="NN only: use the tagged versions xext_{split}_<name>_<tag>.npz of the checkpoint's extra blocks where they exist (e.g. stale)",
)
@click.pass_obj
def rescore_cmd(cfg, model_path, fills, splits, label, mask_features, hist_suffix, extra_tag):
    """Re-score a trained model with another position grid (no retraining): val/test score files + experiments.csv row.
    GBDT files go to <artifacts>/scores, NN files to the nn out_dir, so they drop into submit-scores as before."""
    from .rescore import model_kind, parse_fills

    kind = model_kind(model_path)
    grid = parse_fills(fills)
    if kind == 'nn':
        import torch

        from .rescore import rescore_nn

        from .nn.pretrain import pick_device
        from .nn.ranker import resolve_amp

        nn = _nn_cfg(cfg)
        tc = _nn_train_cfg(nn)
        res = rescore_nn(
            cfg,
            model_path,
            grid,
            tuple(splits),
            label,
            nn,
            mask_regex=mask_features,
            hist_suffix=hist_suffix,
            batch_feeds=tc['score_batch_feeds'],
            amp=resolve_amp(tc['amp'], pick_device(nn['device'])),
            prefetch=tc['prefetch'],
            extra_tag=extra_tag,
        )
    else:
        if mask_features or hist_suffix or extra_tag:
            raise click.UsageError('--mask-features / --hist-suffix / --extra-tag apply to NN checkpoints only')
        from .rescore import rescore_gbdt

        res = rescore_gbdt(cfg, model_path, grid, tuple(splits), label)
    if res.val_b is not None:
        click.echo(
            f'[{res.label}] {res.kind}, {len(res.fills)} fills {res.fills}: val-B {res.val_b:.5f} ± {res.val_b_se:.4f}  '
            f'val-A-ft {res.val_a_ft:.5f}  {res.seconds:.0f}s'
        )
    for split, f in res.files.items():
        click.echo(f'  {split}: {f}')


@main.command('submit-scores')
@click.option(
    '--scores',
    'paths',
    type=click.Path(exists=True, path_type=Path),
    multiple=True,
    required=True,
    help='scores parquet(s) (feed_id, item_id, score); several -> rank-average with equal weights',
)
@click.option('--out', 'out_path', type=click.Path(path_type=Path), required=True)
@click.option(
    '--blend',
    'method',
    type=click.Choice(['rank', 'rrf']),
    default='rank',
    show_default=True,
    help='rank: equal-weight within-feed rank average; rrf: reciprocal rank fusion, sum of 1 / (k + rank from the top)',
)
@click.option('--rrf-k', type=float, default=5.0, show_default=True, help='k of --blend rrf (large k -> rank average)')
@click.option(
    '--future-history/--no-future-history',
    default=False,
    show_default=True,
    help="lift candidates found in a later feed's history of the same person to the top of their feed and push down the ones "
    'shown again in a later feed (future_history.py, ) - off by default: allowed only if the organizer confirms it',
)
@click.option(
    '--f5-dynamics/--no-f5-dynamics',
    default=False,
    show_default=True,
    help="move candidates by the change of f5 at the item's nearest later test impression (f5_dynamics.py, ; lifts "
    "fitted on val - needs the members' _val.parquet next to their _test.parquet) - off by default: allowed only if the "
    'organizer confirms it',
)
@click.option(
    '--f5-skip-overnight/--f5-keep-overnight',
    default=False,
    show_default=True,
    help='f5 dynamics: leave out pairs whose later impression is on the next day (; val has none, test 36%%, and f5 '
    'grows overnight without clicks); keep = the №28 behaviour',
)
@click.option(
    '--split-pop-layer',
    type=float,
    default=0.0,
    show_default=True,
    help='lambda of the transductive split-popularity layer (extras/split_pop.py, ): + lambda * within-feed centred '
    "log(1 + feeds of the test split whose history has the item with a type-1 event), on the members' mean-logit scale; "
    "val: +0.0006 +- 0.0004 at 0.15-0.25. 0 = off; uses other users' later histories - allowed only if the organizer confirms it",
)
@click.pass_obj
def submit_scores(cfg, paths, out_path, method, rrf_k, future_history, f5_dynamics, split_pop_layer, f5_skip_overnight):
    """Write a submission from saved test scores; several files are blended within feed (submission.blend_scores; the first file
    is the strongest model and breaks ties)."""
    from .submission import blend_scores, write_submission

    def aligned(files):
        frames = [
            pl.read_parquet(p).select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), 'score')
            for p in files
        ]
        keys = frames[0].select('feed_id', 'item_id')
        out = []
        for p, f in zip(files, frames):
            f = keys.join(f, on=['feed_id', 'item_id'], how='left')
            if f['score'].null_count():
                raise click.ClickException('score files do not cover the same (feed_id, item_id) pairs')
            if not np.isfinite(f['score'].to_numpy()).all():
                raise click.ClickException(f'{p}: NaN / inf scores (a NaN would rank first in its feed)')
            out.append(f['score'].to_numpy())
        return keys, out

    base, scores = aligned(paths)
    blend = blend_scores(base['feed_id'].to_numpy(), scores, method, rrf_k)
    click.echo(f'{len(paths)} score files, blend {method}{f" k {rrf_k:g}" if method == "rrf" else ""}')

    key = None
    if split_pop_layer or f5_dynamics:
        from .f5_dynamics import logit_in_order

        key = logit_in_order(base['feed_id'].to_numpy(), blend, np.mean(scores, axis=0))
    if split_pop_layer:
        from .extras.split_pop import split_pop_layer as sp_layer, whole_split_history

        key, covered = sp_layer(
            base, key, whole_split_history(impression_files(cfg.paths.split('test'))), split_pop_layer
        )
        click.echo(
            f'split popularity layer: lambda {split_pop_layer:g}, {covered:.1%} of test rows have the item in other histories'
        )
    if f5_dynamics:
        from .data import read_feeds
        from .f5_dynamics import COLUMNS as F5_COLUMNS, adjustment, bucket_rows, buckets, fit

        val_paths = [p.with_name(p.name.replace('_test.parquet', '_val.parquet')) for p in paths]
        if any(v == p or not v.exists() for v, p in zip(val_paths, paths)):
            raise click.ClickException('--f5-dynamics needs <stem>_val.parquet next to every <stem>_test.parquet')
        vkeys, vscores = aligned(val_paths)
        vfeeds = read_feeds(impression_files(cfg.paths.split('val')), F5_COLUMNS + ['target'])
        labels = (
            vfeeds.select(pl.col('feed_id').cast(pl.Int64), 'item_id', 'target')
            .explode(['item_id', 'target'])
            .with_columns(pl.col('item_id').cast(pl.Int64))
        )
        target = vkeys.join(labels, on=['feed_id', 'item_id'], how='left')['target']
        if target.null_count():
            raise click.ClickException('val score files do not match the val impressions')
        vfeed = vkeys['feed_id'].to_numpy()
        vkey = logit_in_order(vfeed, blend_scores(vfeed, vscores, method, rrf_k), np.mean(vscores, axis=0))
        if split_pop_layer:
            from .extras.split_pop import split_pop_layer as sp_layer, whole_split_history

            vkey = sp_layer(
                vkeys, vkey, whole_split_history(impression_files(cfg.paths.split('val'))), split_pop_layer
            )[0]
        f5 = fit(vfeed, vkey, target.to_numpy(), bucket_rows(vkeys, buckets(vfeeds, skip_overnight=f5_skip_overnight)))
        bucket = bucket_rows(
            base,
            buckets(
                read_feeds(impression_files(cfg.paths.split('test')), F5_COLUMNS), skip_overnight=f5_skip_overnight
            ),
        )
        key = key + adjustment(f5, bucket)
        names = [f'{w}/{d}' for w in ('30m-6h', '6-24h') for d in ('down', 'same', 'up')]
        click.echo(
            f'f5 dynamics: calibration a {f5.a:.3f}, c {f5.c:.3f}; lifts on val '
            + ', '.join(
                f'{n} {v:+.2f} ({c:.0f}/{e:.0f})' for n, v, c, e in zip(names, f5.lifts, f5.clicks, f5.expected)
            )
            + f'; test rows moved {np.mean(bucket >= 0):.1%} in {base.filter(pl.Series(bucket >= 0))["feed_id"].n_unique()} feeds'
        )
    if key is not None:
        blend = key
    if future_history:
        from .data import read_feeds
        from .future_history import COLUMNS, apply_boost, future_history_boost

        boost = future_history_boost(read_feeds(impression_files(cfg.paths.split('test')), COLUMNS))
        blend = apply_boost(base, blend, boost)
        up, down = boost.filter(pl.col('boost') > 0), boost.filter(pl.col('boost') < 0)
        click.echo(
            f'future history: {up["feed_id"].n_unique()} feeds, {up.height} candidates lifted ({int((up["boost"] == 2).sum())} by a '
            f'type-1 event); {down.height} re-shown candidates pushed down in {down["feed_id"].n_unique()} feeds'
        )
    click.echo(write_submission(base, blend, cfg.paths.template, out_path))


@main.command('submit')
@click.option('--model', 'model_path', type=click.Path(exists=True, path_type=Path), required=True)
@click.option('--features-file', default='features_test.parquet', show_default=True)
@click.option(
    '--pos-fill',
    type=float,
    multiple=True,
    help='override the position fill constant(s) (relative if the model uses pos_rel, else absolute); default: config',
)
@click.option('--out', 'out_path', type=click.Path(path_type=Path), required=True)
@click.option(
    '--scores-out',
    type=click.Path(path_type=Path),
    default=None,
    help='also save raw scores (feed_id, item_id, score) for blending with submit-scores',
)
@click.pass_obj
def submit(cfg, model_path, features_file, pos_fill, out_path, scores_out):
    """Score the test feature table with a saved LightGBM model (positions marginalised) and write a validated submission."""
    import lightgbm as lgb

    from .positions import fill_values, predict_marginal
    from .submission import write_submission

    booster = lgb.Booster(model_file=str(model_path))
    frame = pl.read_parquet(cfg.paths.artifacts / features_file)
    feats = booster.feature_name()
    fills = list(pos_fill) or fill_values(feats, cfg.pos_fill_values, cfg.pos_rel_fill_values)
    score = predict_marginal(
        lambda f: booster.predict(f.select(feats).to_numpy().astype(np.float32)), frame, feats, fills
    )
    click.echo(f'model {model_path.name}: {len(feats)} features, position fills {fills}')
    if scores_out is not None:
        frame.select('feed_id', 'item_id').with_columns(pl.Series('score', score, dtype=pl.Float32)).write_parquet(
            scores_out
        )
        click.echo(f'scores -> {scores_out}')
    click.echo(write_submission(frame, score, cfg.paths.template, out_path))


if __name__ == '__main__':
    main()
