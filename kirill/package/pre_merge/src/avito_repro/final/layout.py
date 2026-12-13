"""Where the saved inputs of the final blend live; read from a JSON file, the keys are described in docs/FINAL.md."""

import json
import os
from dataclasses import dataclass
from pathlib import Path


REQUIRED_KEYS = ('run_roots', 'fresh_data', 'sample_submission')
OPTIONAL_PATHS = (
    'f5corr_model',
    'f5corr_models',
    'anchor',
    'future_anchor',
    'override_base',
    'zml',
    'pool_scores',
    'ranker_flat',
    'ranker_predictions',
    'cadg_predictions',
    'zero_predictions',
)


def expand(value: str) -> Path:
    """Path with environment variables and ~ expanded."""
    return Path(os.path.expandvars(value)).expanduser()


@dataclass(frozen=True)
class FinalLayout:
    """Folders and files of the final blend; an optional one is needed only by the manifests that use it."""

    run_roots: tuple[Path, ...]  # searched in this order for <run>/test_pred_<tag>.npy
    fresh_data: Path  # fresh_1113/data: feat/test_v1_{K,X}.npy, test/{ts,feed_id,c_item_id}.npy, leak/test_{X,hasf}.npy
    sample_submission: Path  # the competition sample_submission.parquet, row order of the output
    f5corr_model: Path | None = None  # LightGBM f5 correction of c_noG_u49 and c10 (fresh_1113/data/f5corr_model.txt)
    f5corr_models: Path | None = None  # folder of the f5corr_pure models of c36 (fresh12_1126/agy)
    anchor: Path | None = None  # parquet (feed_id, item_id, score) of anchor A, written by avito_repro.mix build
    future_anchor: Path | None = None  # anchor of the feeds with a known future if it is not A (c36: a6_new4d)
    override_base: Path | None = None  # f2_eq46_test.npy and f2_eq46_stack_test.npy for the override "frozen"
    zml: Path | None = None  # per-feed z of the leak model over the test rows for the override "zml"
    pool_scores: Path | None = None  # parquet scores of student pools (fresh12_1126/hv_scores)
    ranker_flat: Path | None = None  # flat test rows of ranker: feeds.parquet, cand_fidx.npy, cand_item_id.npy
    ranker_predictions: Path | None = None  # nn_<member>_<tag>_test.npy of ranker students
    cadg_predictions: Path | None = None  # folder of K=3 predictions for c46a (cadg_v1 and tabr_conv_v2)
    zero_predictions: Path | None = None  # folder of <member>/test_ema_4d_fr.npy for WarmC_p9_v33
    python_path: tuple[str, ...] = ()  # folders put first on sys.path (the pinned polars and lightgbm of the hub)

    @classmethod
    def load(cls, path: Path) -> 'FinalLayout':
        """Layout from JSON; unknown keys are ignored."""
        raw = json.loads(path.read_text())
        missing = [key for key in REQUIRED_KEYS if key not in raw]
        if missing:
            raise KeyError(f'Layout {path} lacks keys: {missing}')
        optional = {key: expand(raw[key]) for key in OPTIONAL_PATHS if raw.get(key)}
        return cls(
            run_roots=tuple(expand(root) for root in raw['run_roots']),
            fresh_data=expand(raw['fresh_data']),
            sample_submission=expand(raw['sample_submission']),
            python_path=tuple(str(expand(folder)) for folder in raw.get('python_path', ())),
            **optional,
        )

    def require(self, key: str) -> Path:
        """An optional path that the manifest needs; KeyError if the layout lacks it."""
        value = getattr(self, key)
        if value is None:
            raise KeyError(f'the layout lacks {key}, which the manifest needs')
        return value

    def head_file(self, run: str, tag: str) -> Path:
        """Saved test prediction of a run, from the first root that has the run."""
        for root in self.run_roots:
            if (root / run).is_dir():
                return root / run / f'test_pred_{tag}.npy'
        raise FileNotFoundError(f'run {run} not found in {self.run_roots}')
