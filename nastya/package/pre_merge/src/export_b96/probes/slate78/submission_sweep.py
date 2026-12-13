from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from base import DATA, KEY, PUB_END, ROOT, base, scores

RUN = ROOT / 'a100_e4_2026-11-18/e4_audit_run'
EARLY = ROOT / 'a100_export_2026-11-18/e4_2026-11-18/artifacts'
WEIGHTS = (0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.40)
FILES = {
    'e4': (RUN / 'artifacts', 'e4_stats_calibrated_s17'),
    'refine': (RUN / 'refinement/artifacts', 'e4_stats_refine_full_s17'),
    'e4c3': (RUN / 'artifacts', 'e4_stats_calibrated_s17_c3'),
    'e4c2': (RUN / 'artifacts', 'e4_stats_calibrated_s17_c2'),
    'old_stats': (EARLY, 'e4_stats_s17'),
    'category': (EARLY, 'e4_category_s17'),
    'sfr_nearest': (ROOT / 'a100_export_2026-11-18/sfr_context_2026-11-18/runs', 'nearest'),
    'sfr_plain': (ROOT / 'a100_export_2026-11-18/sfr_context_2026-11-18/runs', 'plain'),
    'sfr_random': (ROOT / 'a100_export_2026-11-18/sfr_context_2026-11-18/runs', 'random'),
}
KEYS = {'k3': 'i415', 'k5': 'i421', 'k8': 'i423', 'k9': 'i425'}
REGIONS = ('short', 'medium', 'long')


@dataclass(frozen=True)
class Recipe:
    anchor: str
    model: str = ''
    method: str = 'z'
    stage: str = 'whole'
    weight: float = 0.0
    keep_top: int = 0

    def family(self):
        return self.anchor, self.model, self.method, self.stage, self.keep_top


CONTROL = Recipe('control')


def join_required_scores(rows, incoming, name):
    joined = rows.join(incoming, on=KEY, how='left', validate='1:1')
    if not joined.select(pl.col(name).is_finite().fill_null(False).all()).item():
        raise ValueError(f'{name} has missing or non-finite scores')
    return joined


def get_rows(split):
    val = split == 'val'
    d = base(split, all_val=True, full_test=not val)
    for key, folder in KEYS.items():
        tag = key.upper()
        path = f'tmp/{folder}/val_{tag}.parquet' if val else f'tmp/{folder}/test_{tag}_raw.parquet'
        d = join_required_scores(d, scores(path, 's60' if val else 'score', key), key)
    for key in ('k3', 'k5'):
        d = d.join(
            scores(f'a100_2026-11-16/lf_keys_final/stack_{key.upper()}_{split}.parquet', 'a', f'{key}_lf'),
            on=KEY,
            how='left',
            validate='1:1',
        )
    for old, col in (('a9', 'k9_lf'), ('a11', 'k9_lf11')):
        d = d.join(scores(f'tmp/i425/l4/stack_K9_{split}.parquet', old, col), on=KEY, how='left', validate='1:1')
    lf7 = None
    for tag in [*(f'lf_s{s}' for s in range(7, 13)), *(f'lfr_s{s}' for s in range(7, 10))]:
        member = scores(f'tmp/i423/out/lf_{tag}_K7_{split}.parquet', 'score', 'member')
        lf7 = (
            member
            if lf7 is None
            else lf7.join(member, on=KEY, validate='1:1').select(
                *KEY,
                (pl.col('member') + pl.col('member_right')).alias('member'),
            )
        )
    d = d.join(lf7.select(*KEY, (pl.col('member') / 9).alias('k7_lf')), on=KEY, how='left', validate='1:1')
    for name, (folder, stem) in FILES.items():
        path = folder / f'{stem}_{split}.parquet'
        if path.is_file():
            incoming = scores(path, 'score', name)
            d = d.join(incoming, on=KEY, validate='1:1', how='left')
            missing = d.filter(~pl.col(name).is_finite().fill_null(False))
            if missing.height and (not name.startswith('sfr_') or missing['m'].min() <= 40):
                raise ValueError(f'{name} misses required rows')
    if {'e4c3', 'e4c2'} <= set(d.columns):
        d = d.with_columns(
            ((2 * z(d, 'e4') + z(d, 'e4c3')) / 3).alias('e4_43'),
            ((3 * z(d, 'e4') + 2 * z(d, 'e4c3') + z(d, 'e4c2')) / 6).alias('e4_432'),
        )
    d = d.with_columns(((3 * z(d, 'e4') + z(d, 'refine')) / 4).alias('e4_refine'))
    return d.sort(KEY)


def z(rows, name):
    x = pl.col(name)
    return (x - x.mean().over('feed_id')) / x.std(ddof=0).over('feed_id').clip(lower_bound=1e-9)


class Region:
    def __init__(self, rows, region):
        m = pl.col('m')
        self.rows = rows.filter({'short': m <= 40, 'medium': (m > 40) & (m <= 120), 'long': m > 120}[region])
        self.region = region
        self.n = self.rows.height
        self.id = self.rows['feed_id'].to_numpy()
        self.start = np.r_[0, np.flatnonzero(self.id[1:] != self.id[:-1]) + 1]
        self.size = np.diff(np.r_[self.start, self.n])
        self.group = np.repeat(np.arange(len(self.size)), self.size)
        self.rank_pos = np.arange(self.n) - self.start[self.group]
        self.present = np.arange(self.size.max())[None, :] < self.size[:, None]
        self.discount = 1 / np.log2(self.rank_pos + 2)
        self.keep = self.rows['eval'].to_numpy()[self.start]
        self.late = (
            self.rows['b'].to_numpy()[self.start]
            if 'b' in self.rows.columns
            else (self.rows['timestamp'].to_numpy()[self.start] > PUB_END)
        )
        self.band = np.digitize(self.size, (20, 40, 64, 90, 120, 180, 240))
        self.y = self.rows['target'].to_numpy().astype(float) if 'target' in self.rows.columns else None
        if self.y is not None:
            ideal = np.r_[0, (1 / np.log2(np.arange(self.size.max()) + 2)).cumsum()]
            self.idcg = ideal[np.add.reduceat(self.y, self.start).astype(int)]
        self.normalized = {}
        self.anchors = {}
        self.early = {}
        self.reference = self.metric(CONTROL) if self.y is not None else None

    def order(self, value):

        padded = (
            np.full(self.present.shape, np.inf, dtype=value.dtype)
            if value.dtype.kind == 'f'
            else np.full(
                self.present.shape,
                np.iinfo(value.dtype).max,
                dtype=value.dtype,
            )
        )
        padded[self.present] = -value
        order = np.argsort(padded, axis=1, kind='stable')
        return order[self.present] + self.start[self.group]

    def ranks(self, value):
        rank = np.empty(self.n, dtype=np.int32)
        rank[self.order(value)] = self.rank_pos
        return rank

    def norm(self, value, method, include=None, cache_key=None):
        if cache_key in self.normalized:
            return self.normalized[cache_key]
        good = np.ones(self.n, dtype=bool) if include is None else include
        if method.startswith('rrf'):
            rank = self.ranks(np.where(good, value, -np.inf))
            zscore = 1 / (int(method[3:]) + 1 + rank)
        else:
            n = np.maximum(np.add.reduceat(good, self.start), 1)
            avg = np.add.reduceat(np.where(good, value, 0.0), self.start) / n
            delta = np.where(good, value - avg[self.group], 0.0)
            sd = np.sqrt(np.add.reduceat(delta * delta, self.start) / n)
            zscore = (delta / np.maximum(sd[self.group], 1e-9)).clip(-7, 7)
        if cache_key is not None:
            self.normalized[cache_key] = zscore
        return zscore

    def anchor(self, name):
        if name in self.anchors:
            return self.anchors[name]
        if name == 'replayed':
            full = self.rows['replayed'].to_numpy()
            pool = full > 5e5
            self.anchors[name] = (full, full - 1e6, pool, full)
            return self.anchors[name]
        key = ('k7' if self.region == 'short' else 'k6') if name == 'control' else name.replace('_11', '')
        raw = self.rows[key].to_numpy()
        lf_name = 'lf' if key == 'k6' else f'{key}_lf{"11" if name.endswith("_11") else ""}'
        lf = self.rows[lf_name].to_numpy() if self.region != 'short' else np.full(self.n, np.nan)
        pool = np.isfinite(lf)
        value = np.where(pool, 1e6 + lf, raw)
        self.anchors[name] = (raw, lf, pool, value)
        return self.anchors[name]

    def score(self, recipe):
        raw, lf, pool, final = self.anchor(recipe.anchor)
        if not recipe.model:
            return final
        pred = self.rows[recipe.model].to_numpy()
        stage, method, w = recipe.stage, recipe.method, recipe.weight
        if recipe.keep_top < 0 or (recipe.keep_top and stage != 'head'):
            raise ValueError('keep_top requires a non-negative count and a head blend')

        def mix(a, group, group_name):
            return (1 - w) * self.norm(a, method, group, (recipe.anchor, method, group_name, 'anchor')) + w * self.norm(
                pred, method, group, (recipe.model, method, group_name, recipe.anchor, 'expert')
            )

        if stage == 'whole':
            return mix(final, None, 'whole')
        if stage == 'raw':
            return mix(raw, None, 'raw')
        if stage == 'head':
            value = np.where(pool, 1e6 + mix(lf, pool, 'head'), raw)
            if recipe.keep_top:
                rank = self.ranks(final)
                value = np.where(rank < recipe.keep_top, 3e6 - rank, value)
            return value
        if stage == 'tail':
            return np.where(pool, final, mix(raw, ~pool, 'tail'))
        if stage == 'both':
            return np.where(pool, 1e6 + mix(lf, pool, 'head'), mix(raw, ~pool, 'tail'))
        limit = int(stage.removeprefix('top'))
        if (recipe.anchor, limit) not in self.early:
            self.early[recipe.anchor, limit] = self.ranks(final) < limit
        select = self.early[recipe.anchor, limit]
        return np.where(select, 2e6 + mix(lf, select, stage), final)

    def metric(self, recipe):
        order = self.order(self.score(recipe))
        dcg = np.add.reduceat(self.y[order] * self.discount, self.start)
        return np.where(self.idcg > 0, dcg / np.maximum(self.idcg, 1e-9), 1.0)

    def grid(self, models):
        yield CONTROL
        if self.region == 'short':
            for anchor in ('k6', 'k8', 'k9'):
                yield Recipe(anchor)
            for model in models:
                for anchor in ('control', 'k6', 'k8', 'k9'):
                    for method in ('z', 'rrf5', 'rrf10', 'rrf30'):
                        for w in WEIGHTS:
                            yield Recipe(anchor, model, method, 'whole', w)
        else:
            for anchor in ('k3', 'k5', 'k7', 'k9', 'k9_11'):
                yield Recipe(anchor)
            for model in models:
                for anchor in ('control', 'k9_11'):
                    for method in ('z', 'rrf10'):
                        for stage in ('head', 'tail', 'both', 'top5', 'top10', 'top20', 'raw'):
                            for w in WEIGHTS:
                                yield Recipe(anchor, model, method, stage, w)
                for w in WEIGHTS:
                    yield Recipe('control', model, 'rrf10', 'whole', w)


def projected_weights(region, target, late, target_late):
    """Reweight eval feeds by test length composition independently for each day."""
    target_sel = target.keep & (target.late == target_late)
    weights = np.zeros(len(region.size))
    n = max(1, target_sel.sum())
    for b, population in zip(*np.unique(target.band[target_sel], return_counts=True)):
        m = (region.late == late) & region.keep & (region.band == b)
        if not m.any():
            raise ValueError(f'val day {int(late)} has no feeds for target length band {b}')
        weights[m] = population / n / m.sum()
    return weights


def measure(region, target, recipes):
    m = region.keep
    da, db = m & ~region.late, m & region.late
    projections = np.stack(
        [projected_weights(region, target, source, dest) for dest in (False, True) for source in (False, True)]
    )
    report, grouped = [], defaultdict(list)
    for recipe in recipes:
        delta = region.metric(recipe) - region.reference
        a, b = float(delta[da].mean()), float(delta[db].mean())
        pa, pb, qa, qb = (projections * delta).sum(axis=1)
        value = dict(
            recipe=asdict(recipe),
            A=a,
            B=b,
            mean=(a + b) / 2,
            floor=min(a, b),
            public_A=pa,
            public_B=pb,
            private_A=qa,
            private_B=qb,
            paired_se=float(delta[m].std(ddof=1) / np.sqrt(m.sum())),
        )
        report.append(value)
        grouped[recipe.family()].append(value)
    families = []
    for values in grouped.values():
        a_pick = max(values, key=lambda v: v['A'])
        b_pick = max(values, key=lambda v: v['B'])
        best = max(values, key=lambda v: (v['floor'], v['mean']))
        family = dict(
            best,
            hold_A=b_pick['A'],
            hold_B=a_pick['B'],
            train_A_weight=a_pick['recipe']['weight'],
            train_B_weight=b_pick['recipe']['weight'],
        )
        families.append(family)
    families.sort(key=lambda x: (-min(x['floor'], x['hold_A'], x['hold_B']), -x['mean']))
    return {'count': len(report), 'families': families, 'grid': report}


def assembly_ranks(region, recipe):
    original = region.ranks(region.score(CONTROL))
    reference = region.ranks(region.rows['comparison'].to_numpy()) if 'comparison' in region.rows else original
    if recipe is None:
        return reference, reference
    if not np.array_equal(original, reference):
        raise ValueError(f'{region.region}: the supplied reference differs from #78 in this region')
    rank = region.ranks(region.score(Recipe(**recipe)))
    return rank, reference


def assemble(spec, outputs, replayed=None, reference=None):
    from avito_ranker_v2.infer import write_submission

    recipes = [Recipe(**recipe) for item in spec.values() for recipe in item.values() if recipe is not None]
    if all(recipe.anchor == 'control' and recipe.model in ('', 'e4') for recipe in recipes):
        columns = KEY + ['m', 'eval', 'timestamp', 'k6', 'k7', 'lf']
        d = base('test', full_test=True).select(columns)
        if any(recipe.model == 'e4' for recipe in recipes):
            folder, stem = FILES['e4']
            d = join_required_scores(d, scores(folder / f'{stem}_test.parquet', 'score', 'e4'), 'e4')
    else:
        d = get_rows('test')
    if replayed is not None:
        d = join_required_scores(d, scores(replayed.resolve(), 'score', 'replayed'), 'replayed')
    if reference is not None:
        comparison = scores(reference.resolve(), 'score', 'comparison')
        if comparison.height != d.height:
            raise ValueError('reference does not have the same number of rows as test')
        d = join_required_scores(d, comparison, 'comparison')
        if comparison.select('feed_id', 'comparison').n_unique() != comparison.height:
            raise ValueError('reference has tied scores within a feed')
    d = d.sort(KEY)
    regions = [Region(d, name) for name in REGIONS]
    del d
    target = pl.read_parquet(DATA / 'sample_submission.parquet').select(KEY)
    result = []
    for name, recipes in spec.items():
        pieces = []
        drift = dict(public_changes=0, public_feeds=0, private_changes=0, private_feeds=0)
        for region in regions:
            rank, orig = assembly_ranks(region, recipes[region.region])
            top = region.order(-rank)[region.start]
            old = region.order(-orig)[region.start]
            for label, mask in (('public', region.keep & ~region.late), ('private', region.keep & region.late)):
                drift[f'{label}_changes'] += int(np.count_nonzero((top != old) & mask))
                drift[f'{label}_feeds'] += int(mask.sum())
            pieces.append(region.rows.select(KEY).with_columns(pl.Series('score', -rank.astype('float32'))))
        path = outputs / f'{name}.parquet'
        if path.exists():
            raise FileExistsError(path)
        temporary = path.with_suffix('.tmp')
        try:
            sub = write_submission(pl.concat(pieces), temporary)
            check = pl.read_parquet(temporary)
            if not (check.equals(sub) and check.select(KEY).equals(target)):
                raise ValueError('written Parquet differs from assembly or sample keys')
            temporary.rename(path)
        finally:
            temporary.unlink(missing_ok=True)
        with path.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        result.append(dict(name=name, rows=check.height, sha256=digest, **drift))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--report', type=Path)
    mode.add_argument('--recipes', type=Path)
    p.add_argument('--replayed', type=Path, help='full test scores of an exact LF replay, if selected')
    p.add_argument('--reference', type=Path, help='frozen submission for null regions and drift checks')
    p.add_argument('--outputs', type=Path, default=ROOT / 'submissions')
    args = p.parse_args()
    if args.recipes:
        print(
            json.dumps(
                assemble(json.loads(args.recipes.read_text()), args.outputs, args.replayed, args.reference), indent=2
            )
        )
        return
    val, test = get_rows('val'), get_rows('test')
    models = [x for x in (*FILES, 'e4_43', 'e4_432', 'e4_refine') if x in val.columns and x in test.columns]
    result = {}
    for name in REGIONS:
        region = Region(val, name)
        other = Region(test, name)
        allowed = [x for x in models if name == 'short' or not x.startswith('sfr_')]

        if name != 'short':
            allowed = [x for x in allowed if x not in ('old_stats', 'category', 'e4c2')]
        result[name] = measure(region, other, region.grid(allowed))
        print(name, result[name]['count'], result[name]['families'][:4], flush=True)
    args.report.write_text(json.dumps(result, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()
