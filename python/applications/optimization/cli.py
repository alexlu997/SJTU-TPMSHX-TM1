"""Command-line route for optimization studies: ``python main.py optimize``.

The input is a file of a saved search. ``optimization.json`` continues that search.
``optimization-input.json`` (format ``optimization_v1`` or ``optimization_parametric_v1``)
starts a new search with the same fixed input. The output must be a new directory
outside the saved search. Torch loads only when the search uses a BO method (not Sobol).

Ctrl+C asks for a pause. The condition processes ignore the signal; this process
pauses them at a safe boundary. Exit codes are 0 for a completed search, 2 for a
failed search, 3 for a saved pause, and 130 for cancellation. Parsing and file
errors exit nonzero.
"""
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
