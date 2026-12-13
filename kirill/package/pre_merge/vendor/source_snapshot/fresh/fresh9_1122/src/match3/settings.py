from dataclasses import dataclass
from pathlib import Path


FLAT: Path = Path("work/fresh_1113/data")
RAW: Path = Path("work/avito_jupyter_bundle/work/data/competition")
ROOT: Path = Path("work/fresh9_1122")
FEATURES: Path = Path("work/fresh7_1120/data/matching")
TOKEN_BUDGET: int = 65_536
GPU_STORAGE_BYTES: int = 40 * 2**30
INPUT_WIDTHS: dict[str, int] = {"response": 6}


@dataclass(frozen=True)
class Recipe:
    """Вариант полной сети семьи C.

    Эпохи, dropout внимания, ширина FFN в долях ширины сети, снимки EMA, основной шаг (0 — финал), сид инициализации и
    порядка лент, предел шагов (0 — все эпохи; только для дымового теста), ширина сети и число голов внимания,
    дополнительные входы кандидата из FEATURES, β₂ AdamW, пиковый lr.
    """

    epochs: int
    attention_dropout: float
    ffn_multiplier: int
    snapshot_steps: tuple[int, ...]
    reference_step: int
    seed: int = 720
    width: int = 384
    heads: int = 6
    max_steps: int = 0
    extra_inputs: tuple[str, ...] = ()
    adam_beta2: float = 0.999
    peak_lr: float = 0.0004


RECIPES: dict[str, Recipe] = {
    "h811_smoke": Recipe(12, 0.15, 2, (100, 150), 150, max_steps=200),
    "h811_full": Recipe(
        12, 0.15, 2, (100_000, 110_000, 120_000, 130_000, 140_000), 120_000
    ),
    "h811_ep9": Recipe(9, 0.15, 2, (), 0),
    "h811_ffn4": Recipe(12, 0.15, 4, (), 0),
    "h811_s721": Recipe(12, 0.15, 2, (), 0, seed=721),
    "h811_resp": Recipe(12, 0.15, 2, (), 0, extra_inputs=("response",)),
    "h811_s721b": Recipe(12, 0.15, 2, (), 0, seed=721, adam_beta2=0.98),
    "h811_s721c": Recipe(12, 0.15, 2, (), 0, seed=721, adam_beta2=0.98, peak_lr=0.0003),
    "h811_s721r": Recipe(12, 0.15, 2, (), 0, seed=721),
}
