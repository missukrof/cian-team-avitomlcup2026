"""Command line of the final blend; CPU only.

python -m avito_repro.final build --layout L.json --config configs/final/NAME.json --out DIR
    [--override frozen|zml] [--anchor A.parquet] [--future-anchor A.parquet] [--reference SUB.parquet]
    [--skip-input-check] [--no-reference]
"""

import argparse
import dataclasses
import json
import logging
import sys
from pathlib import Path

from . import build as final_build
from .layout import FinalLayout


logger = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """Arguments of the build command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    build = commands.add_parser('build', help='write the submission and compare it with the reference')
    build.add_argument('--layout', type=Path, required=True)
    build.add_argument('--config', type=Path, required=True)
    build.add_argument('--out', type=Path, required=True)
    build.add_argument('--override', choices=('frozen', 'zml'), default='frozen')
    build.add_argument('--anchor', type=Path, help="anchor parquet instead of the layout's")
    build.add_argument('--future-anchor', type=Path, help="anchor of the feeds with a known future, not the layout's")
    build.add_argument('--reference', type=Path, help='a submitted parquet to compare with')
    build.add_argument('--skip-input-check', action='store_true')
    build.add_argument(
        '--no-reference', action='store_true', help='newly trained inputs: report, do not require the reference numbers'
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', stream=sys.stdout)
    arguments = parse_arguments()
    layout = FinalLayout.load(arguments.layout)
    if arguments.anchor:
        layout = dataclasses.replace(layout, anchor=arguments.anchor)
    if arguments.future_anchor:
        layout = dataclasses.replace(layout, future_anchor=arguments.future_anchor)
    if layout.anchor is None:
        sys.exit('no anchor: give it in the layout or with --anchor')
    sys.path[:0] = list(layout.python_path)
    config = final_build.load_config(arguments.config)
    if not arguments.skip_input_check:
        mismatch = final_build.check_inputs(layout, config)
        if mismatch:
            logger.info('inputs_md5 mismatch: %s', json.dumps(mismatch, indent=1))
            if not arguments.no_reference:
                sys.exit(3)
    report = final_build.build(layout, config, arguments.out, arguments.override)
    report['matches_reference'] = final_build.compare(report, config, arguments.reference)
    (arguments.out / f'{config["name"]}.json').write_text(json.dumps(report, indent=1) + '\n')
    sys.stdout.write(json.dumps(report, indent=1) + '\n')
    checks = report['matches_reference']
    max_abs_tol = float(config['reference'].get('max_abs_tol', 0.0))
    exact = [checks['rows']]
    if max_abs_tol == 0.0:
        exact.append(checks['scores_md5'])
    if 'reference_max_abs_diff' in checks:
        exact.append(checks['reference_keys'])
        exact.append(checks['reference_max_abs_diff'] <= max_abs_tol)
    if arguments.override == 'frozen' and not arguments.no_reference and not all(exact):
        sys.exit(2)


if __name__ == '__main__':
    main()
