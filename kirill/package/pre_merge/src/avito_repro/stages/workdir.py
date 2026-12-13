"""Create a working folder: frozen sources with the folder's own paths, empty outputs."""

import json
from pathlib import Path
import shutil

REPO = Path(__file__).resolve().parents[3]
SOURCES = REPO / 'vendor/source_snapshot/avito_claude'
UPSTREAM_V11 = REPO / 'vendor/original/upstream_v11'
FRESH = REPO / 'vendor/source_snapshot/fresh'
FRESH12 = REPO / 'vendor/source_snapshot/fresh12'

# Locations written inside the original scripts -> location inside the working folder.
ORIGINAL_DATA = 'work/avito_jupyter_bundle/work/data/competition'
ORIGINAL_PACKED = 'work/tmp/avito_claude/packed'
ORIGINAL_HOMES = ('work/avito_claude', '~/avito_claude')
# The fresh branch and the three networks of c10/c36: one folder per research directory of the pod.
FRESH_DIRS = (
    'fresh_1113',
    'fresh2_1117',
    'fresh3_1117',
    'fresh4_1118',
    'fresh5_1118',
    'fresh7_1120',
    'fresh9_1122',
    'fresh10_1123',
)
FRESH_HOME = 'work'
# Students of the avito_ranker package, their pools and the f5 models of c36 (fresh12_1126 on the pod).
FRESH12_HOME = 'work/fresh12_1126'
FRESH12_SUFFIXES = ('.py', '.cpp', '.sh', '.toml', '.lock', '.md', '')
FRESH_OUTPUT_FOLDERS = (
    'data/feat',
    'data/matching',
    'data/leak',
    'data/i2v',
    'runs',
    'logs',
    'subs',
    'preds',
)
OUTPUT_FOLDERS = (
    'runs',
    'logs',
    'ext',
    'research_claude/subs',
    'research_fable',
    'research_fable2/k3',
    '_adapted',
)


def substitutions(work, data):
    out = {ORIGINAL_DATA: str(data), ORIGINAL_PACKED: str(work / 'packed')}
    out.update({home: str(work / 'project') for home in ORIGINAL_HOMES})
    return out


def fresh_substitutions(work, data):
    out = {f'{FRESH_HOME}/{d}': str(work / 'fresh' / d) for d in FRESH_DIRS}
    out[ORIGINAL_DATA] = str(data)
    out.update({home: str(work / 'project') for home in ORIGINAL_HOMES})
    return out


def setup_fresh(work, data):
    """Copy the fresh sources into <work>/fresh/<dir>/src with the folder's own paths.

    polars 2.0.0 and lightgbm 4.7.0 are read from <work>/fresh/fresh_1113/pylib, as on the
    pod: pip install --target <work>/fresh/fresh_1113/pylib -r requirements-fresh-pylib.txt
    """
    replace = fresh_substitutions(work, data)
    copied = 0
    for path in sorted(FRESH.rglob('*')):
        if path.suffix not in ('.py', '.sh'):
            continue
        text = path.read_text()
        for old, new in replace.items():
            text = text.replace(old, new)
        target = work / 'fresh' / path.relative_to(FRESH)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        copied += 1
    for d in FRESH_DIRS:
        for folder in FRESH_OUTPUT_FOLDERS:
            (work / 'fresh' / d / folder).mkdir(parents=True, exist_ok=True)
    (work / 'fresh/fresh_1113/pylib').mkdir(exist_ok=True)
    root = work / 'fresh'
    layout = {
        'run_roots': [
            str(root / d / 'runs')
            for d in (
                'fresh10_1123',
                'fresh9_1122',
                'fresh7_1120',
                'fresh5_1118',
                'fresh4_1118',
                'fresh3_1117',
                'fresh2_1117',
                'fresh_1113',
            )
        ],
        'fresh_data': str(root / 'fresh_1113/data'),
        'f5corr_model': str(root / 'fresh_1113/data/f5corr_model.txt'),
        'zml': str(root / 'fresh_1113/data/leak/test_zml.npy'),
        'f5corr_models': str(work / 'fresh12/agy'),
        'pool_scores': str(work / 'fresh12/hv_scores'),
        'ranker_flat': str(work / 'fresh12/ranker/artifacts/data/flat/test'),
        'ranker_predictions': str(work / 'fresh12/agy/fresh_k3c3_sync/runs/predictions'),
        'cadg_predictions': str(work / 'fresh12/c46a/runs'),
        'zero_predictions': str(work / 'fresh12/zero_v3/runs'),
        'sample_submission': str(data / 'sample_submission.parquet'),
        'python_path': [str(root / 'fresh_1113/pylib')],
    }
    (work / 'final_layout.json').write_text(json.dumps(layout, indent=1) + '\n')
    return copied, replace


def setup_fresh12(work, data):
    """Copy the avito_ranker package, its recipes and the scripts of fresh12_1126 into <work>/fresh12.

    The ranker environment is made from the frozen lock (torch, numba, polars 2.2):
    UV_PROJECT_ENVIRONMENT=<work>/fresh12/ranker/env uv sync --frozen --project <work>/fresh12/ranker/code
    """
    replace = {FRESH12_HOME: str(work / 'fresh12'), **fresh_substitutions(work, data)}
    copied = 0
    for path in sorted(FRESH12.rglob('*')):
        if not path.is_file() or path.suffix not in FRESH12_SUFFIXES:
            continue
        text = path.read_text()
        for old, new in replace.items():
            text = text.replace(old, new)
        target = work / 'fresh12' / path.relative_to(FRESH12)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        copied += 1
    for folder in (
        'hv_scores',
        'logs',
        'ranker/artifacts/teachers',
        'ranker/artifacts/runs',
        'c46a/feat',
        'c46a/feat_k3',
        'c46a/runs',
        'zero_v3/cache',
        'zero_v3/runs',
    ):
        (work / 'fresh12' / folder).mkdir(parents=True, exist_ok=True)
    return copied, replace


def setup(work, data):
    """Copy sources into <work>/project and write <work>/workdir.json and layout.json.

    data is the competition folder with train/, val/, test/; it is only read.
    """
    work, data = Path(work).resolve(), Path(data).resolve()
    if work.exists():
        raise FileExistsError(work)
    if work.is_relative_to(data) or data.is_relative_to(work) or work.is_relative_to(REPO):
        raise ValueError('The working folder must be outside the data and the repository')
    for split in ('train', 'val', 'test'):
        if not (data / split / 'impressions').is_dir():
            raise FileNotFoundError(data / split / 'impressions')
    project = work / 'project'
    project.mkdir(parents=True)
    replace = substitutions(work, data)
    copied = 0
    for path in sorted(SOURCES.rglob('*.py')):
        text = path.read_text()
        for old, new in replace.items():
            text = text.replace(old, new)
        target = project / path.relative_to(SOURCES)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        copied += 1
    for path in sorted(UPSTREAM_V11.glob('*.py')):
        target = project / 'upstream_v11' / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    # training/upstream.py reads the V11 recipes from <work>/bundle, as in a plan v2 run.
    recipes = work / 'bundle/vendor/original/upstream_v11'
    recipes.mkdir(parents=True)
    for path in sorted(UPSTREAM_V11.glob('*.json')):
        shutil.copyfile(path, recipes / path.name)
    link = project / 'upstream_v11/work/data/competition'
    link.parent.mkdir(parents=True)
    link.symlink_to(data, target_is_directory=True)
    for folder in OUTPUT_FOLDERS:
        (project / folder).mkdir(parents=True, exist_ok=True)
    (work / 'stages').mkdir()
    layout = {
        'packed': str(work / 'packed'),
        'runs': str(project / 'runs'),
        'adjustments': str(project / 'research_fable'),
        'f5_buckets': str(project / 'research_fable'),
        'extra_root': str(project),
        'sample_submission': str(data / 'sample_submission.parquet'),
    }
    (work / 'layout.json').write_text(json.dumps(layout, indent=1) + '\n')
    fresh_copied, fresh_replace = setup_fresh(work, data)
    fresh12_copied, _ = setup_fresh12(work, data)
    info = {
        'data': str(data),
        'sources_copied': copied,
        'substitutions': replace,
        'fresh_sources_copied': fresh_copied,
        'fresh_substitutions': fresh_replace,
        'fresh12_sources_copied': fresh12_copied,
    }
    # plan.json with the data path is what the V11 branch reads (training/upstream.py).
    (work / 'plan.json').write_text(json.dumps({'data': str(data)}, indent=1) + '\n')
    (work / 'workdir.json').write_text(json.dumps(info, indent=1) + '\n')
    return info
