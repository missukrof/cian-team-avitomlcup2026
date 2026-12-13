from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .positions import LEGACY_REL_FILLS


@dataclass(frozen=True)
class Paths:
    data_root: Path
    artifacts: Path
    template: Path

    def split(self, name: str) -> Path:
        return self.data_root / name


@dataclass(frozen=True)
class FeatureConfig:
    version: str = 'v0'
    half_life: float = 32.0
    n_event_types: int = 11


@dataclass(frozen=True)
class SampleConfig:
    train_files: int = 49
    max_negatives: int | None = 40
    seed: int = 2026
    stream: bool = False


@dataclass(frozen=True)
class ValidationConfig:
    val_b_from_day: int = 20720
    es_fraction: float = 0.2
    seed: int = 7


@dataclass(frozen=True)
class Config:
    paths: Paths
    features: FeatureConfig
    sample: SampleConfig
    validation: ValidationConfig
    lgbm: dict[str, Any]
    finetune: dict[str, Any]
    ips: dict[str, Any]
    pos_cut: int
    pos_fill_values: list[int]
    pos_rel_fill_values: list[float]
    stats: dict[str, Any] = field(default_factory=dict)
    nn: dict[str, Any] = field(default_factory=dict)
    catboost: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    root = path.parent.parent
    raw = yaml.safe_load(path.read_text())

    def resolve(p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else (root / q).resolve()

    paths = Paths(**{k: resolve(v) for k, v in raw['paths'].items()})
    return Config(
        paths=paths,
        features=FeatureConfig(**raw.get('features', {})),
        sample=SampleConfig(**raw.get('sample', {})),
        validation=ValidationConfig(**raw.get('validation', {})),
        lgbm=dict(raw['lgbm']),
        finetune=dict(raw.get('finetune', {})),
        ips=dict(raw.get('ips', {})),
        pos_cut=int(raw.get('pos_cut', 50)),
        pos_fill_values=list(raw.get('pos_fill_values', [0])),
        pos_rel_fill_values=list(raw.get('pos_rel_fill_values', LEGACY_REL_FILLS)),
        stats=dict(raw.get('stats', {})),
        nn=dict(raw.get('nn', {})),
        catboost=dict(raw.get('catboost', {})),
        raw=raw,
    )
