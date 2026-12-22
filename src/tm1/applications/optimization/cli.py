from __future__ import annotations

import argparse
from pathlib import Path

from tm1.applications.cli.cli_options import add_run_control_arguments

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog='main.py optimize',
        description='Continue a saved optimization study (optimization_v1 or optimization_parametric_v1), '
                    'or start a new study with its fixed input.')
    parser.add_argument('input', type=Path,
                        help='optimization.json (continue) or optimization-input.json (new search)')
    parser.add_argument('output', type=Path, help='new search directory')
    parser.add_argument('--workers', type=int,
                        help='condition processes for each design; default: one for each two CPU threads, at most 4')
    add_run_control_arguments(parser)
    args = parser.parse_args(argv)
    if args.input.name not in ('optimization.json', 'optimization-input.json'):
        parser.error('select optimization.json or optimization-input.json')
    return args
