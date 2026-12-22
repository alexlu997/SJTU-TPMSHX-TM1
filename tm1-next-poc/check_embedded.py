"""Run with the installed interpreter in the sandbox root, without developer imports."""
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter

from tm1.applications.protocol.framing import ProtocolError
from tm1.applications.worker.field_exchange import FieldExchange
from tm1.applications.worker.surface_mesh import (
    GeometryCache, _extract_cached, export_lattice_mesh, export_surface_mesh,
)
from tm1.cpp_interface import extensions
from tm1.file_io.metrics_io import load_metrics


root = Path.cwd().resolve()
assert Path(sys.executable).resolve().is_relative_to(root)
assert all(Path(p).resolve().is_relative_to(root) for p in sys.path), sys.path
absent = ['pyvista', 'vtk', 'vtkmodules', 'CoolProp', 'scipy']
assert all(importlib.util.find_spec(name) is None for name in absent)
packages = sorted(f'{d.name}=={d.version}' for d in importlib.metadata.distributions())
abi = extensions.load('geometry').module.INTERFACE_VERSION
assert abi == 5
cfg = json.loads(Path('engine/examples/cases/air_3d.json').read_text(encoding='utf8'))
cache = GeometryCache()
params = dict(topology='Gyroid', domain_m=(.06, .03, .03), L_mm=7., t_mm=.6, delta=0., phase='S', detail='medium')
start = perf_counter()
cold = _extract_cached(cache, **params)
mid = perf_counter()
hot = _extract_cached(cache, **params)
end = perf_counter()
assert cold is hot and cache.hits == cache.misses == 1
assert cache.size_bytes == cold.nbytes and cache.size_bytes > 0
cache.clear()
assert cache.size_bytes == 0
exchange = FieldExchange(root / 'exchange', cap_bytes=cold.nbytes)
try:
    desc = export_lattice_mesh(exchange, cache, config=cfg, phase='S')
    assert desc['byte_length'] == cold.nbytes
    huge = dict(cfg, geometry=dict(cfg['geometry'], L_dom_m=10.0))
    for case, code in [(cfg, 'block.busy'), (huge, 'mesh.too_large')]:
        try:
            export_lattice_mesh(exchange, cache, config=case, phase='S')
        except ProtocolError as exc:
            assert exc.data['code'] == code, exc.data
        else:
            raise AssertionError(code)
    assert exchange._reserved_bytes == cold.nbytes
    assert exchange.release(desc['resource_id']) == {'released': True}
    assert exchange.release(desc['resource_id']) == {'released': False}
    empty = dict(cfg, geometry=dict(cfg['geometry'], delta_levelset=10.))
    ed = export_lattice_mesh(exchange, cache, config=empty, phase='B')
    assert ed['resource_id'] is None and ed['bounds_m'] is None and ed['byte_length'] == 0
    assert not any(a['byte_length'] for a in ed['arrays'].values())
    assert exchange._reserved_bytes == 0 and not list(exchange.session_dir.glob('*.bin'))
    cache.clear()
    wire = json.loads(Path('self-check.json').read_text(encoding='utf8'))['cases'][1]['wire']['descriptor']
    metrics = next(p for p in Path('runs').glob('*/run-*/metrics.json')
                   if load_metrics(p).source_result_id == wire['result_id'])
    job = dict(job_id=wire['job_id'], route='run.full', state='completed',
               outputs=dict(metrics=metrics, result=metrics.with_name('results.h5')))
    before = (cache.hits, cache.misses)
    for field in ('Ts', 'Ta'):
        d = export_surface_mesh(exchange, cache, job_snapshot=job, expected_result_id=wire['result_id'],
                                phase='S', field=field, detail='low')
        assert exchange.release(d['resource_id']) == {'released': True}
    assert (cache.hits, cache.misses) == (before[0] + 1, before[1] + 1)
    for name, code in [('result', 'result.invalid'), ('metrics', 'result.invalid'), ('identity', 'result.identity_mismatch')]:
        broken = exchange.session_dir / 'test-input'
        broken.write_bytes(b'truncated')
        outputs = dict(job['outputs'])
        if name != 'identity':
            outputs[name] = broken
        snapshot = dict(job, outputs=outputs)
        expected = 'wrong-id' if name == 'identity' else wire['result_id']
        for kind in ('field', 'surface'):
            try:
                if kind == 'field':
                    exchange.export_job(snapshot, expected_result_id=expected)
                else:
                    export_surface_mesh(exchange, cache, job_snapshot=snapshot, expected_result_id=expected,
                                        phase='S', field='Ts', detail='low')
            except ProtocolError as exc:
                assert exc.data['code'] == code, exc.data
            else:
                raise AssertionError((name, kind))
            assert exchange._reserved_bytes == 0 and not list(exchange.session_dir.glob('*.bin'))
        broken.unlink()
    d = exchange.export_job(job)
    path = exchange.session_dir / (d['resource_id'] + '.bin')
    with path.open('r+b') as stream:
        stream.truncate(d['byte_length'] - 8)
    assert exchange.release(d['resource_id']) == {'released': True}
    assert exchange._reserved_bytes == 0 and not list(exchange.session_dir.glob('*.bin'))
finally:
    exchange.close()
assert not any((root / 'exchange').iterdir())
print(json.dumps(dict(packages=packages, absent=absent, geometry_abi=abi, geometry_bytes=cold.nbytes,
                      cold_ms=(mid-start)*1000, hot_ms=(end-mid)*1000, result_cache_hits=1,
                      reserved_bytes=exchange._reserved_bytes,
                      checks=['block.busy', 'mesh.too_large', 'empty', 'repeat release', 'cache clear', 'Ts to Ta',
                              'bad HDF5', 'bad metrics', 'wrong identity', 'truncated block release'])))
