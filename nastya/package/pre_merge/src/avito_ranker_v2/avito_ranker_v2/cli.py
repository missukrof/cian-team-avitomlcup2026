from __future__ import annotations

import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import click

from . import __version__

PASS = dict(ignore_unknown_options=True, allow_extra_args=True, help_option_names=[])


@click.group(help=__doc__)
@click.version_option(__version__)
def main() -> None:
    pass


@main.command()
@click.option('--need-cuda', is_flag=True, help='fail without a CUDA device')
@click.option('--expect', default='512,64,64', show_default=True, help='parquet files expected in train,val,test')
def check(need_cuda: bool, expect: str) -> None:
    """Versions, GPU, data files, RAM and disk."""
    from .checks import check as run

    if not run(need_cuda, expect)['ok']:
        sys.exit(1)


@main.command('build-store')
@click.argument('split', type=click.Choice(['train', 'val', 'test']))
@click.option('--files', default=None, help="range of the split's sorted parquet files, A:B")
@click.option('--global-emb', is_flag=True, help='no local embedding sub-table (server with enough RAM)')
@click.option('--force', is_flag=True, help='rebuild a finished store')
def build_store_cmd(split: str, files: str | None, global_emb: bool, force: bool) -> None:
    """One store (marker .done); candidate features are computed per batch, not stored."""
    from .store import build_store

    build_store(split, files, global_emb=global_emb, force=force)


def _build_chunk(args):
    from pathlib import Path
    from . import common as C
    from .store import build_store

    split, files, global_emb, data, store = args
    C.DATA, C.STORE = Path(data), Path(store)
    return str(build_store(split, files, global_emb=global_emb, log=lambda m: print(m, flush=True)))


@main.command('build-train')
@click.option('--chunk', default=32, show_default=True, help='train files per store')
@click.option('--nfiles', default=512, show_default=True, help='first N train files')
@click.option('--jobs', default=1, show_default=True, help='stores built in parallel (≈ 4 GB RAM each at chunk 32)')
@click.option('--global-emb', is_flag=True)
def build_train(chunk: int, nfiles: int, jobs: int, global_emb: bool) -> None:
    """All train stores train_<a>_<b> in chunks; finished ones are skipped. Prints the tags."""
    from . import common as C

    ranges = [f'{a}:{min(a + chunk, nfiles)}' for a in range(0, nfiles, chunk)]

    with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context('spawn')) as ex:
        futs = {ex.submit(_build_chunk, ('train', r, global_emb, str(C.DATA), str(C.STORE))): r for r in ranges}
        for f in as_completed(futs):
            f.result()
    print('train stores:', ' '.join('train_' + r.replace(':', '_') for r in ranges))


@main.command('build-xc')
@click.option('--workers', default=8, show_default=True, help='forked worker processes')
@click.option('--splits', default='train,val,test', show_default=True, help='stores of these splits (comma-separated)')
def build_xc_cmd(workers: int, splits: str) -> None:
    from . import common as C
    from .model import build_xc_cache

    want = set(splits.split(','))
    for p in sorted(
        C.STORE.iterdir(),
        key=lambda p: (p.name.split('_')[0], int(p.name.split('_')[1]) if p.name.count('_') == 2 else 0),
    ):
        if (p / '.done').exists() and (p / 'cand.npz').exists() and p.name.split('_')[0] in want:
            build_xc_cache(p, workers, log=lambda m: print(m, flush=True))


@main.command('build-stats')
@click.option('--files', default=None, help='range of train files A:B (default: all)')
@click.option('--chunk', default=32, show_default=True, help='train files per aggregation chunk')
@click.option('--force', is_flag=True, help='rebuild a finished table')
def build_stats_cmd(files: str | None, chunk: int, force: bool) -> None:
    from .stats import build_stats

    build_stats(files, chunk, force=force, log=lambda m: print(m, flush=True))


@main.command('build-synth')
@click.option('--train', 'tags', multiple=True, help='train store tag (repeat; default: every finished train store)')
@click.option('--k', default=4, show_default=True, help='synthetic samples drawn per train feed before matching')
@click.option(
    '--jmax', default=16, show_default=True, help='fresh feed clicks only: among the newest jmax history events'
)
@click.option(
    '--fit-stores', default=4, show_default=True, help='stores whose samples fit the density-ratio (matching) model'
)
@click.option('--no-stats', is_flag=True, help='match without the item statistics (no build-stats table)')
@click.option('--no-match', is_flag=True, help='accept every sample (ablation: the shortcut stays)')
@click.option(
    '--jobs',
    default=1,
    show_default=True,
    help='stores processed in parallel (≈ 3 GB RAM each, + 2 GB with statistics)',
)
@click.option('--seed', default=0, show_default=True)
@click.option('--force', is_flag=True, help='recompute the samples')
def build_synth_cmd(tags, k, jmax, fit_stores, no_stats, no_match, jobs, seed, force) -> None:
    from .synth import build_synth
    from .teacher import train_tags

    build_synth(
        list(tags) or train_tags(),
        stats=not no_stats,
        k=k,
        jmax=jmax,
        fit_stores=fit_stores,
        no_match=no_match,
        seed=seed,
        jobs=jobs,
        force=force,
        log=lambda m: print(m, flush=True),
    )


@main.command('synth-set')
@click.argument('name')
@click.option('--train', 'tags', multiple=True, help='train store tag (repeat; default: every finished train store)')
def synth_set_cmd(name, tags) -> None:
    from .synth import build_set
    from .teacher import train_tags

    build_set(list(tags) or train_tags(), name, log=lambda m: print(m, flush=True))


def _passthrough(name: str, module: str, help_text: str, fn: str = 'main') -> None:
    @main.command(name, context_settings=PASS, add_help_option=False, help=help_text)
    @click.argument('args', nargs=-1, type=click.UNPROCESSED)
    def cmd(args):
        import importlib

        getattr(importlib.import_module(f'avito_ranker_v2.{module}'), fn)(list(args))


_passthrough('train', 'train', 'Train the IRS model (all options: avito-ranker-v2 train --help).')
_passthrough('predict', 'predict', 'Score val/test with a saved model, write the checked submission.')
_passthrough(
    'adapt',
    'adapt',
    'Fine-tune a model on val labels with replay of recent train feeds; out-of-fold val scores (adapt --help).',
)
_passthrough(
    'tta',
    'infer',
    'Test-time averaging over history-dropout masks: scores, val gain on both halves (tta --help).',
    'tta_main',
)
_passthrough('report', 'report', 'Summary of finished runs + the decision rules fixed before the stage runs.')
_passthrough(
    'ensemble', 'ensemble', 'Average several v2 models (z-scores within the feed), write scores and the submission.'
)
_passthrough('blend', 'blend', 'A17 value of a v2 model as a key member (laptop, needs key8_*.parquet).')
_passthrough(
    'teacher', 'teacher', 'Soft labels of a v2 ensemble on the train stores, for `train --teacher` (self-distillation).'
)

_passthrough(
    'llm-fetch', 'llm_train', 'Download configured model (pinned commit) into the Hugging Face cache.', 'fetch_main'
)
_passthrough(
    'llm-check', 'llm_train', 'Invariance checks of the LLM ranker on the real weights + speed and ETA.', 'check_main'
)
_passthrough('llm-train', 'llm_train', 'Train the LLM ranker (all options: avito-ranker-v2 llm-train --help).')
_passthrough(
    'llm-predict',
    'llm_train',
    'Score val/test with a saved LLM ranker, write member files and the submission.',
    'predict_main',
)
_passthrough(
    'llm-phlora',
    'phlora',
    "PHLoRA: SVD-compress the ranker's weight deltas, choose the rank by the pre-registered rule.",
)
_passthrough(
    'llm-teacher',
    'llm_train',
    'Soft labels of an LLM ranker on the train stores, for `train --teacher` of IRS.',
    'teacher_main',
)
_passthrough(
    'llm-probe',
    'llm_probe',
    'Does avibe know anything that reaches our data: t1 (text questions) / t2 TAG (logit lens) / t3 TAG (item vectors).',
)


if __name__ == '__main__':
    main()
