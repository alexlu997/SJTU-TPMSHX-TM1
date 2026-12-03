"""Generate the heavy-test manifest from pytest call durations.

Run the suite with ``--durations=0 --durations-min=0`` to record all durations.
From the repository root, run::

    python -m tm1.development.runs.tools.build_fast_tier_manifest --log <census.log>

At collection, pytest marks each listed test as heavy. The default threshold
is 30 seconds of call time. Keep the census log with the measurement record.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parents[3]
_TESTS = _PACKAGE.parent / 'tests/python' if _PACKAGE.name == 'python' else _PACKAGE / 'development/tests'
_DEF_OUT = _TESTS / '_fast_tier_manifest.txt'


def parse_call_durations(log_path: Path) -> list[tuple[float, str]]:
    txt = log_path.read_text(encoding='utf-8', errors='replace').replace('\x00', '')
    rows = []
    for match in re.finditer(r'^[ \t]*([0-9.]+)s[ \t]+call[ \t]+(\S.*)$', txt, re.M):
        rows.append((float(match.group(1)), match.group(2)))
    return sorted(rows, reverse=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='build fast-tier heavy manifest')
    ap.add_argument('--log', required=True, help='durations census log')
    ap.add_argument('--threshold', type=float, default=30.0,
                    help='seconds; call-duration >= this → heavy (default 30)')
    ap.add_argument('--out', default=str(_DEF_OUT))
    args = ap.parse_args(argv)

    rows = parse_call_durations(Path(args.log))
    if not rows:
        raise SystemExit(f'no duration rows parsed from {args.log} — '
                         f'was it produced with --durations=0?')
    heavy = [(t, n) for t, n in rows if t >= args.threshold]
    total = sum(t for t, _ in rows)
    hsum = sum(t for t, _ in heavy)

    lines = [
        '# Generated heavy-test manifest. Regenerate it from a pytest duration log.',
        '# Regenerate with python -m tm1.development.runs.tools.build_fast_tier_manifest '
        f'--log <census.log> --threshold {args.threshold:g}',
        f'# Census: {args.log} | call >= {args.threshold:g} s | '
        f'{len(heavy)} heavy tests of {len(rows)} timed calls',
    ]
    lines += [n for _, n in heavy]
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'wrote {args.out}: {len(heavy)} heavy nodeids '
          f'(>= {args.threshold:g}s; {100 * hsum / total:.0f}% of call-compute)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
