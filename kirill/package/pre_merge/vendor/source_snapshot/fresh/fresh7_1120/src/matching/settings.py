from pathlib import Path


FLAT: Path = Path("work/fresh_1113/data")
RAW: Path = Path("work/avito_jupyter_bundle/work/data/competition")
ROOT: Path = Path("work/fresh7_1120")
FEATURES: Path = ROOT / "data/matching"
SEED: int = 720
WIDTH: int = 384
HEADS: int = 6
EPOCHS: int = 12
TOKEN_BUDGET: int = 65_536
EXTRA_INPUTS: frozenset[str] = frozenset({"links", "audience", "pulse", "response"})
