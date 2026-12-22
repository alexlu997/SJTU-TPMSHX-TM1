"""Compare saved runs and the actual WebView wire digest with independent API runs."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests.python.worker.client import HELLO, worker
from tests.python.worker.test_m02_contracts import _shanghai_config
from tm1.applications.worker.job_store import TERMINAL
from tm1.compute import compute
from tm1.file_io.config_io import load_config
from tm1.file_io.metrics_io import load_metrics
from tm1.file_io.result_io import load_result
from tm1.run_control.module_ports import RunControl

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ['TM1_ROOT'])
NATIVE = os.environ['TPMSHX_NATIVE_SOLVER_EXTENSION']
TABLES = HERE / 'tmp' / 'd2-empty-tables'
TABLES.mkdir(exist_ok=True)
SHAPES = ((20, 40), (8, 6, 4), (84, 24), (92, 14, 10))


def reference(i):
    if i < 2:
        return load_config(ROOT / f'examples/cases/air_{i+2}d.json')
    return _shanghai_config(is_3d=i == 3)


def verify(folder, i, wire=None):
    control = RunControl(cpu_threads=1, native_library=NATIVE, native_table_directory=str(TABLES))
    _, direct, metrics = compute(reference(i), case_id='reference', control=control)
    saved = load_result(folder / 'results.h5')
    report = load_metrics(folder / 'metrics.json')
    assert saved.result_id == report.source_result_id
    assert saved.fields['Ta'].shape == SHAPES[i]
    assert direct.run_status == saved.run_status
    assert metrics.metrics == report.metrics
    design = metrics.qualification['design']
    assert design == report.qualification['design']
    assert direct.fields.keys() == saved.fields.keys()
    for k in direct.fields:
        np.testing.assert_array_equal(saved.fields[k], direct.fields[k], err_msg=k)
    arrays = []
    for axis in direct.grid['axis_order']:
        edges = direct.grid[axis + '_edges']
        np.testing.assert_array_equal(edges, saved.grid[axis + '_edges'])
        arrays.append(edges)
    arrays.extend(direct.fields[k] for k in ('Ta', 'Tb', 'Ts'))
    digest = hashlib.sha256(b''.join(np.asarray(a, dtype='<f8').tobytes(order='C') for a in arrays)).hexdigest()
    if wire is not None:
        desc = wire['descriptor']
        assert tuple(desc['cell_shape']) == SHAPES[i] and desc['result_id'] == saved.result_id
        assert wire['sha256'] == digest, (i, wire['sha256'], digest)
        assert wire['status'] == design['status'] and wire['requirements'] == design['requirements']
        assert wire['converged'] == bool(direct.run_status['converged'])
        for name, m in wire['metrics'].items():
            v = metrics.metrics[name]
            assert m == dict(value=v.value, status=v.status, unit=v.spec.unit), name
    assert not any(TABLES.iterdir())
    print(SHAPES[i], 'fields:', len(saved.fields), 'metrics:', len(metrics.metrics), 'wire:', digest,
          'Q:', metrics.metrics['Q'].value, 'design:', design['status'], flush=True)


@pytest.mark.parametrize('i', range(4))
def test_pipeline(tmp_path, i):
    request = reference(i).to_dict()
    with worker(tmp_path / 'jobs', native_library=NATIVE, native_table_directory=TABLES) as client:
        assert 'result.export_field_block' in client.call('protocol.hello', HELLO)['operations']
        preview = client.call('case.preview_grid', {'config': request})
        assert tuple(preview['actual_shape']) == SHAPES[i]
        job = client.call('job.submit', dict(route='run.full', cpu_limit=1, idempotency_key='test',
            args=dict(config=request, output_dir=str(tmp_path / 'run'), checkpoint_interval_s=60)))
        job = client.wait_state(job['job_id'], TERMINAL)
        assert job['state'] == 'completed', job
    verify(tmp_path / 'run', i)


def check_webview(dest):
    report = json.loads((dest / 'self-check.json').read_text(encoding='utf-8'))
    assert report['passed'], report.get('error')
    assert len(report['cases']) == 4
    files = list((dest / 'runs').glob('*/run-*/metrics.json'))
    by_id = {load_metrics(p).source_result_id: p.parent for p in files}
    for i, item in enumerate(report['cases']):
        wire = item['wire']
        verify(by_id[wire['descriptor']['result_id']], i, wire)
    assert not any((dest / 'exchange').iterdir())
    assert not list((dest / 'runs').glob('*/tables/*'))


if __name__ == '__main__':
    check_webview(HERE)
