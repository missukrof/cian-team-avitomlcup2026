"""External branch V11 inside a working folder: python -m avito_repro.stages.v11 KIND WORK.

KIND is v11_tree, v11_neural or v11_combine; the code is avito_repro.training.upstream.
The result is <work>/project/ext/codex_v11.parquet. Not yet run end to end.
"""

from pathlib import Path
import sys

from avito_repro.training import upstream


def main():
    kind, work = sys.argv[1], Path(sys.argv[2]).resolve()
    if kind not in ("v11_tree", "v11_neural", "v11_combine"):
        raise SystemExit(__doc__)
    sys.path.insert(0, str(work / "project"))
    getattr(upstream, kind)(work)


if __name__ == "__main__":
    main()
