from dataclasses import dataclass
from pathlib import Path


FLAT: Path = Path("work/fresh_1113/data")
RAW: Path = Path("work/avito_jupyter_bundle/work/data/competition")
ROOT: Path = Path("work/fresh10_1123")
FEATURES: Path = Path("work/fresh7_1120/data/matching")
OWN_FEATURES: Path = ROOT / "data/own"
TOKEN_BUDGET: int = 65_536
GPU_STORAGE_BYTES: int = 40 * 2**30
INPUT_WIDTHS: dict[str, int] = {
    "response": 6,
    "audience": 6,
    "links": 6,
    "own_selected": 4,
    "own_pool": 4,
}


@dataclass(frozen=True)
class Recipe:
    """Вариант полной сети семьи D.

    Эпохи, dropout внимания, ширина FFN в долях ширины сети, снимки EMA, основной шаг (0 — финал), сид инициализации и
    порядка лент, предел шагов (0 — все эпохи; только для дымового теста), ширина сети и число голов внимания,
    дополнительные входы кандидата (из FEATURES, links — по таблице пар, own_* — из OWN_FEATURES), β₂ AdamW, пиковый lr,
    порог нормы градиента, LayerNorm запросов и ключей внимания по всей ширине (QK-norm), логиты учителя на train
    (путь от ROOT/data; учитель прибавляется к клику только в обучении — X2), история только из кликов (D3),
    внимание кандидата к истории только своей категории (D4), softmax по каждому клику против некликнутых (D6), вес
    обращённого градиента различителя «train или val ∪ test» (X3, DANN), Muon для весов линейных слоёв и lr постоянный
    до последних 20% шагов (H-B), каталог статистик объявления train в ROOT/data с зазором как у test (H-G, пусто —
    штатные из FEATURES), статистики объявления во входах (D7 без них), признаки f1–f5 во входах (D9 без них).
    """

    epochs: int = 12
    attention_dropout: float = 0.15
    ffn_multiplier: int = 2
    snapshot_steps: tuple[int, ...] = ()
    reference_step: int = 0
    seed: int = 722
    width: int = 384
    heads: int = 6
    max_steps: int = 0
    extra_inputs: tuple[str, ...] = ()
    adam_beta2: float = 0.98
    peak_lr: float = 0.0004
    gradient_clip: float = 1.0
    qk_norm: bool = False
    teacher: str = ""
    click_history: bool = False
    category_cross: bool = False
    per_click: bool = False
    domain_weight: float = 0.0
    muon: bool = False
    statistics: str = ""
    item_statistics: bool = True
    numeric_inputs: bool = True


ASTRA_INPUTS: tuple[str, ...] = ("response", "audience", "links")

RECIPES: dict[str, Recipe] = {
    "d_smoke": Recipe(snapshot_steps=(100, 150), reference_step=150, max_steps=200),
    "d_smoke_astra": Recipe(max_steps=200, extra_inputs=ASTRA_INPUTS),
    "scr_qk": Recipe(qk_norm=True),
    "scr_lr2": Recipe(peak_lr=0.0002),
    "spd_ctrl": Recipe(max_steps=1500),
    "d0_ctrl": Recipe(qk_norm=True),
    "d1_astra": Recipe(qk_norm=True, extra_inputs=ASTRA_INPUTS),
    "d2_own": Recipe(qk_norm=True, extra_inputs=(*ASTRA_INPUTS, "own_selected")),
    "x2_student_e1": Recipe(epochs=1, qk_norm=True, teacher="x2/oof.npy"),
    "x3_dann": Recipe(qk_norm=True, domain_weight=0.1),
    "hb_muon": Recipe(qk_norm=True, muon=True),
    "d3_click_mu": Recipe(qk_norm=True, muon=True, click_history=True),
    "d4_catmask": Recipe(qk_norm=True, category_cross=True),
    "d5_w512": Recipe(qk_norm=True, width=512, heads=8),
    "d6_gap": Recipe(qk_norm=True, statistics="stale"),
    "d7_nostat": Recipe(qk_norm=True, item_statistics=False),
    "d7_nostat_mu": Recipe(qk_norm=True, item_statistics=False, muon=True),
    "d9_content": Recipe(qk_norm=True, item_statistics=False, numeric_inputs=False),
    "d10_pool": Recipe(qk_norm=True, extra_inputs=("own_pool",)),
    "d0_s723": Recipe(qk_norm=True, seed=723),
    "d5_s723": Recipe(qk_norm=True, width=512, heads=8, seed=723),
    "d0_s724": Recipe(qk_norm=True, seed=724),
    "d_smoke_views": Recipe(
        max_steps=200,
        qk_norm=True,
        click_history=True,
        category_cross=True,
        per_click=True,
        domain_weight=0.1,
        teacher="x2/smoke_full.npy",
    ),
}


@dataclass(frozen=True)
class PretrainRecipe:
    """X1: каузальный трансформер по историям всех лент, цель — содержание следующего события.

    Эпохи, предел шагов (0 — все эпохи), слои, ширина, головы, последовательностей в пакете, отрицательных примеров
    на пакет (половина — цели того же пакета, половина — случайные строки таблицы содержания), температура, пиковый
    lr, сид.
    """

    epochs: int = 8
    max_steps: int = 0
    layers: int = 8
    width: int = 512
    heads: int = 8
    batch_sequences: int = 256
    negatives: int = 16_384
    temperature: float = 0.05
    peak_lr: float = 0.0005
    seed: int = 722


PRETRAIN_RECIPES: dict[str, PretrainRecipe] = {
    "x1_smoke": PretrainRecipe(
        epochs=1, max_steps=300, batch_sequences=64, negatives=4096
    ),
    "x1_kill": PretrainRecipe(epochs=6),
}
