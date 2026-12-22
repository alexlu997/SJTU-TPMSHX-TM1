"""Send a validated TM1 result as a length-prefixed header and little-endian arrays."""
import json
from pathlib import Path
import struct
import sys

import numpy as np

from tm1.file_io.metrics_io import load_metrics
from tm1.file_io.result_io import load_result_field, load_result_header


def pack(folder, stream):
    path = folder / 'results.h5'
    header = load_result_header(path)
    report = load_metrics(folder / 'metrics.json')
    if report.source_result_id != header.result_id:
        raise ValueError('Metrics belong to another result')
    grid = header.grid
    axes = tuple(grid['axis_order'])
    if grid['length_unit'] != 'm' or axes not in (('x', 'y'), ('x', 'y', 'z')):
        raise ValueError('Unknown coordinate system')
    edges = [grid[a + '_edges'] for a in axes]
    shape = tuple(len(axis) - 1 for axis in edges)
    if any(not np.isfinite(e).all() or np.any(np.diff(e) <= 0) for e in edges):
        raise ValueError('Invalid grid')
    arrays = []
    for name in ('Ta', 'Tb', 'Ts'):
        field = load_result_field(path, name)
        if (field.source_result_id != header.result_id or field.axes != axes or field.unit != 'K'
                or field.shape != shape or field.association != 'cell' or not np.isfinite(field.values).all()):
            raise ValueError(f'Inconsistent temperature: {name}')
        arrays.append(field.values)
    verdict = report.qualification['design']
    meta = dict(result_id=header.result_id, shape=shape, converged=header.run_status['converged'],
                status=verdict['status'], requirements=dict(verdict['requirements']),
                warnings=list(header.metadata['diagnostics']['warnings_list']),
                metrics={k: dict(value=v.value, unit=v.spec.unit, status=v.status)
                         for k, v in report.metrics.items()
                         if k in ('Q', 'dP_A', 'dP_B', 'T_out_A', 'T_out_B', 'energy_imbalance_rel')},
                limits=[min(float(a.min()) for a in arrays), max(float(a.max()) for a in arrays)])
    payload = json.dumps(meta, allow_nan=False, ensure_ascii=False).encode('utf-8')
    stream.write(struct.pack('<Q', len(payload)))
    stream.write(payload)
    stream.write(bytes(-len(payload) % 8))
    for a in edges + arrays:
        stream.write(np.ascontiguousarray(a, dtype='<f8').tobytes())


if __name__ == '__main__':
    pack(Path(sys.argv[1]), sys.stdout.buffer)
