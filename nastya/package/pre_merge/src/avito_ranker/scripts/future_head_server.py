from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def build(args: argparse.Namespace) -> None:
    from avito_ranker.data import impression_files
    from avito_ranker.future_model import FEATURES, build_worlds, load_worlds, read_split_feeds, test_horizons

    train = impression_files(args.train)
    print(f'BUILD kind={args.kind} world={args.world} files={len(train)}', flush=True)
    hz = None
    if args.kind == 'new':
        feeds = read_split_feeds(impression_files(args.test)).select('feed_id', 'timestamp')
        hz = test_horizons(feeds['timestamp'].to_numpy(), int(feeds['timestamp'].max()))['test']
        print(f'test horizons: {len(hz):,} feeds, median {np.median(hz) / 3600:.1f} h', flush=True)
    build_worlds(train, args.cache, args.rate, (args.world,), (), args.neg_keep, args.seed, log=print, hz=hz)
    x, y, feed = load_worlds(args.cache, [args.world])
    covered = float(np.isfinite(x[:, FEATURES.index('next_lgap')]).mean())
    print(
        f'DONE kind={args.kind} world={args.world} rows={len(y):,} feeds={len(np.unique(feed)):,} next_obs={covered:.4f}',
        flush=True,
    )


def train(args: argparse.Namespace) -> None:
    import os
    import torch

    from avito_ranker.nn.future_head import train_from_cache

    torch.set_num_threads(int(os.environ.get('TORCH_THREADS', '1')))
    horizon = None if args.horizon == 'old' else args.horizon
    info = train_from_cache(
        args.cache,
        [int(w) for w in args.worlds.split(',') if w.strip()],
        args.out,
        horizon=horizon,
        seeds=(args.seed,),
        epochs=args.epochs,
        hidden=args.hidden,
        batch_feeds=args.batch_feeds,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'train.json').write_text(json.dumps(info, indent=1))
    print(f'DONE train horizon={args.horizon} seed={args.seed} steps={info["steps"]} -> {args.out}', flush=True)


def _run(cmd: list[str], log: Path) -> int:
    import subprocess

    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('w') as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
    return proc.returncode


def pipeline(args: argparse.Namespace) -> None:
    """Build worlds four at a time, then fine-tune the twelve heads (four seeds × three setups) at once."""
    import sys
    from concurrent.futures import ThreadPoolExecutor, as_completed

    root = args.root
    py = sys.executable
    script = str(Path(__file__).resolve())
    logs = root / 'logs'
    (root / 'cache_new').mkdir(parents=True, exist_ok=True)
    (root / 'cache_old').mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    def build_cmd(kind: str, world: int, rate: int) -> tuple[list[str], Path]:
        return [
            py,
            '-u',
            script,
            'build',
            '--kind',
            kind,
            '--world',
            str(world),
            '--cache',
            str(root / f'cache_{kind}'),
            '--train',
            str(args.train),
            '--test',
            str(args.test),
            '--rate',
            str(rate),
            '--neg-keep',
            str(args.neg_keep),
            '--seed',
            str(args.seed),
        ], logs / f'build_{kind}_w{world}.log'

    jobs = [build_cmd('new', world, args.new_rate) for world in range(4)]
    jobs += [build_cmd('old', world, args.old_rate) for world in range(4)]
    print(
        f'building {len(jobs)} worlds, {args.build_jobs} at a time, new rate {args.new_rate}, old rate {args.old_rate}',
        flush=True,
    )
    failed = []
    with ThreadPoolExecutor(max_workers=args.build_jobs) as pool:
        fut = {pool.submit(_run, cmd, log): log for cmd, log in jobs}
        for done in as_completed(fut):
            code = done.result()
            print(f'build {fut[done].name} exit={code}', flush=True)
            if code != 0:
                failed.append(fut[done].name)
    if failed:
        raise SystemExit(f'world build failed: {failed}')

    worlds = '0,1,2,3'

    def train_cmd(horizon: str, seed: int) -> tuple[list[str], Path]:
        kind = 'old' if horizon == 'old' else 'new'
        out = root / 'runs' / f'{horizon}_s{seed}'
        return [
            py,
            '-u',
            script,
            'train',
            '--cache',
            str(root / f'cache_{kind}'),
            '--worlds',
            worlds,
            '--horizon',
            horizon,
            '--seed',
            str(seed),
            '--epochs',
            str(args.epochs),
            '--hidden',
            str(args.hidden),
            '--batch-feeds',
            str(args.batch_feeds),
            '--out',
            str(out),
        ], logs / f'train_{horizon}_s{seed}.log'

    jobs = [train_cmd(h, s) for h in ('public', 'private', 'old') for s in range(4)]
    print(f'training {len(jobs)} heads, {args.train_jobs} at a time', flush=True)
    with ThreadPoolExecutor(max_workers=args.train_jobs) as pool:
        fut = {pool.submit(_run, cmd, log): log for cmd, log in jobs}
        for done in as_completed(fut):
            code = done.result()
            print(f'train {fut[done].name} exit={code}', flush=True)
            if code != 0:
                failed.append(fut[done].name)
    if failed:
        raise SystemExit(f'training failed: {failed}')
    print('pipeline done', flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)

    b = sub.add_parser('build')
    b.add_argument('--kind', choices=['new', 'old'], required=True)
    b.add_argument('--world', type=int, required=True)
    b.add_argument('--cache', type=Path, required=True)
    b.add_argument('--train', type=Path, required=True)
    b.add_argument('--test', type=Path, required=True)
    b.add_argument('--rate', type=int, default=75)
    b.add_argument('--neg-keep', type=float, default=0.08)
    b.add_argument('--seed', type=int, default=0)
    b.set_defaults(func=build)

    t = sub.add_parser('train')
    t.add_argument('--cache', type=Path, required=True)
    t.add_argument('--worlds', required=True)
    t.add_argument('--horizon', choices=['public', 'private', 'old'], required=True)
    t.add_argument('--seed', type=int, required=True)
    t.add_argument('--out', type=Path, required=True)
    t.add_argument('--epochs', type=int, default=2)
    t.add_argument('--hidden', type=int, default=32)
    t.add_argument('--batch-feeds', type=int, default=64)
    t.set_defaults(func=train)

    a = sub.add_parser('pipeline')
    a.add_argument('--root', type=Path, required=True)
    a.add_argument('--train', type=Path, required=True)
    a.add_argument('--test', type=Path, required=True)
    a.add_argument(
        '--new-rate',
        type=int,
        default=16,
        help='new worlds: 1/rate of train, test horizons, aimed near Public next-obs 0.25',
    )
    a.add_argument(
        '--old-rate',
        type=int,
        default=10,
        help='old-world control: denser subsample, uniform horizon, aimed near next-obs 0.35',
    )
    a.add_argument('--neg-keep', type=float, default=0.08)
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--epochs', type=int, default=2)
    a.add_argument('--hidden', type=int, default=32)
    a.add_argument('--batch-feeds', type=int, default=64)
    a.add_argument('--build-jobs', type=int, default=4)
    a.add_argument('--train-jobs', type=int, default=12)
    a.set_defaults(func=pipeline)

    args = p.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
