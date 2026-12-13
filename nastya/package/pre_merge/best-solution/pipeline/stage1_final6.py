import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths as P

sys.path.insert(0, str(P.SRC))
import stacker.build_final6 as builder
import stacker.final6_components as comp

for name, mod in list(sys.modules.items()):
    if name.startswith('stacker') and getattr(mod, '__file__', None):
        assert Path(mod.__file__).resolve().is_relative_to(P.SRC), f'{name} loaded from {mod.__file__}'


comp.ROOT = comp.R6 = P.SCORES
comp.STORE = builder.STORE = P.STORE
comp.SUB_DIR = builder.SUB_DIR = P.OUTPUTS
builder.R6 = P.INPUTS

if __name__ == '__main__':
    P.OUTPUTS.mkdir(parents=True, exist_ok=True)
    builder.main()

    audit = json.loads(P.FINAL6_AUDIT.read_text())
    audit['path'] = str(P.FINAL6.relative_to(P.BEST))
    P.FINAL6_AUDIT.write_text(json.dumps(audit, indent=2))
