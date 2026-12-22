from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tm1.applications.design.sensitivity import SCOPE_NOTE, sweep_axis, sweep_row
from tm1.applications.worker import query
from tm1.applications.protocol.framing import ProtocolError
from tm1.cpp_interface import extensions
from tm1.data_types.compute_config import ComputeConfig, Sco2NuConfig
from tm1.physical_models import co2_correlations, tpms_calc
from tm1.physical_models.design_fluids import nu_re_window
from tm1.physical_models.grid import suggest_grid_3d
from tm1.preprocess.api import resolve_inlet_flow_config
from tm1.preprocess.preflight import preflight_config
from tm1.run_control.module_ports import RunControl, resolve_control
from .client import HELLO, worker

GEOMETRY = dict(topology='Gyroid', L_cell_mm=7., t_wall_mm=.6, k_s_W_mK=16., geometry_model='tpms')
GRID = dict(dimension=2, L_dom_m=.182, H_dom_m=.042, D_h_m=.003, alpha=.4)
POINT = dict(topology='Gyroid', L_cell_mm=7., t_wall_mm=.6, k_s_W_mK=16., u_mps=12., T_in_K=365.,
             P_in_Pa=101325., fluid='air', sco2_nu=asdict(Sco2NuConfig()), co2_geometry=False, df_mode='cfd_smooth')
SWEEP = dict(topology='Gyroid', fixed=dict(u_A_mps=12., T_in_K=365., P_in_Pa=101325.),
             x_axis='L_cell_mm', y_axis='t_wall_mm', metric='ratio', steps=3)

def test_hello_and_queries_match_the_owners(tmp_path):
    cfg = ComputeConfig()
    cfg.geometry.Lz_m = .042
    cfg.fluid_A.mass_flow_kg_s = .001
    with worker(tmp_path) as client:
        answer = client.call('protocol.hello', HELLO)
        assert answer['operations'] == client.catalog.operations and 'optimization.load_design' in answer['operations']
        assert answer['routes'] == client.catalog.routes
        assert not any(name.startswith(('child.', 'sys.')) for name in answer['operations'])
        paths = {name: extensions._path(name, None) for name in ('geometry', 'preparation', 'result')}
        paths['solver'] = Path(resolve_control(RunControl()).native_library)
        versions = dict(geometry=5, preparation=5, solver=3, result=3)
        for row in answer['native_libraries']:
            name = row['name']
            revision = None
            path = paths[name]
            record = path.with_name('build.json' if name == 'solver' else name + '-build.json')
            if record.is_file():
                source = json.loads(record.read_text(encoding='utf-8'))
                with path.open('rb') as stream:
                    if source.get('sha256') == hashlib.file_digest(stream, 'sha256').hexdigest():
                        revision = source.get('source_commit')
            assert row == dict(name=name, abi_version=versions.pop(name), source_commit=revision)
        assert not versions
        for model in ('co2', 'tpms'):
            params = dict(GEOMETRY, geometry_model=model)
            direct = (co2_correlations if model == 'co2' else tpms_calc).geometry('Gyroid', 7., .6, 16.)
            assert client.call('model.tpms_geometry', params) == {
                'porosity_frac': direct['epsilon'], 'porosity_A_frac': direct['epsilon_A'],
                'porosity_B_frac': direct['epsilon_B'], 'a_s_1_m': direct['A_0'],
                'D_h_m': direct['D_h'], 'K_ss_W_mK': direct['K_ss']}
        nx, ny = tpms_calc.adaptive_grid(.182, .042, .003, .4)
        assert client.call('model.suggest_grid', GRID) == dict(Nx=nx, Ny=ny, Nz=1)
        grid3 = dict(dimension=3, L_dom_m=.182, H_dom_m=.042, Lz_m=.042, D_h_m=.003)
        assert client.call('model.suggest_grid', grid3) == dict(zip(('Nx', 'Ny', 'Nz'),
               suggest_grid_3d(.182, .042, .042, .003), strict=True))
        direct = tpms_calc.compute('Gyroid', 7., .6, 12., 365., 101325., 16.)
        result = client.call('model.tpms_point', POINT)
        assert result.pop('re_window') == list(nu_re_window('air'))
        assert result == {query.POINT_KEYS[key]: value for key, value in direct.items()}
        flow = resolve_inlet_flow_config(cfg)
        assert client.call('case.resolve_inlet_flow', {'config': cfg.to_dict()}) == dict(
            u_A_mps=flow.fluid_A.u_mps, u_B_mps=flow.fluid_B.u_mps)
        report = preflight_config(cfg)
        assert client.call('case.preflight', {'config': cfg.to_dict()}) == {
            name: [dict(code=None, message=text, details={}) for text in getattr(report, name)]
            for name in ('errors', 'warnings', 'info')}
        result = client.call('design.sensitivity_sweep', SWEEP)
        fixed = dict(tpms='Gyroid', u_A=12., T_in=365., P_in=101325.)
        xs, ys = sweep_axis('L_cell', 3), sweep_axis('t', 3)
        expected = np.column_stack([sweep_row(fixed, 'L_cell', x, 't', ys, 'ratio')[0] for x in xs])
        np.testing.assert_array_equal(np.asarray(result['grid']).view(np.uint64), expected.view(np.uint64))
        assert (result['xs'], result['ys'], result['failure_count'], result['first_failure'], result['scope_note']) == (
            list(xs), list(ys), 0, '', SCOPE_NOTE)
        with pytest.raises(ProtocolError):
            client.catalog.validate('case.preflight', 'params', {})
        assert client.call('sys.shutdown', {}) == {}

def test_warm_query_reuses_its_geometry_cache():
    from tm1.physical_models.tpms_geometry import compute_geometry
    compute_geometry.cache_clear()
    query.warm_geometry()
    warm = compute_geometry.cache_info()
    query.geometry(**GEOMETRY)
    after = compute_geometry.cache_info()
    assert warm.misses > 0 and after.misses == warm.misses and after.hits > warm.hits

def test_removed_wall_refinement_is_a_config_error_on_worker_wire(tmp_path):
    with worker(tmp_path) as client:
        for method in ('case.preflight', 'case.resolve_inlet_flow'):
            for name, value in [('port_wall_refine', True), ('port_wall_refine', False), ('wall_refine_3d', True)]:
                params = {'config': {'flags': {name: value}}}
                error = client.response(client.send(method, params))['error']
                assert (error['code'], error['data']['code']) == (-32000, 'input.invalid')
                assert error['data']['details']['field'] == 'config'
                assert f'flags.{name}' in error['message']
        client.call('sys.shutdown', {})

def test_geometry_and_inlet_domain_errors_on_worker_wire(tmp_path):
    geometry, point = 'model.tpms_geometry', 'model.tpms_point'
    with worker(tmp_path) as client:
        def reject(method, params, code):
            client.catalog.validate(method, 'params', params)
            error = client.response(client.send(method, params))['error']
            assert (error['code'], error['data']['code']) == (-32000, code)
            return error['data']['details']

        for method, params in [(geometry, GEOMETRY), (point, dict(POINT, fluid='co2', co2_geometry=True))]:
            for wall in (7., 8.):
                details = reject(method, dict(params, t_wall_mm=wall), 'input.invalid')
                assert details['field'] == 't_wall_mm'
        pore = reject(geometry, dict(GEOMETRY, t_wall_mm=3.5), 'input.invalid')
        assert pore['field'] == 'geometry' and pore['causes'][0]['details']['reason'] == 'no_pore'
        reject(point, dict(POINT, fluid='water', T_in_K=600.), 'fluid.water_state')
        for fluid, temperature, topology, size in [('air', 600., 'Gyroid', 7), ('air', 300., 'Gyroid', 7.0),
                                                  ('water', 300., 'Diamond', 7), ('air', 450., 'Diamond', 7.0)]:
            result = client.call(point, dict(POINT, topology=topology, L_cell_mm=size, t_wall_mm=.4,
                                             u_mps=10., fluid=fluid, T_in_K=temperature))
            assert result['Re'] > 0 and result['re_window'] == list(nu_re_window(fluid))
        client.call('sys.shutdown', {})

@pytest.mark.parametrize('method,owner,params,field', [
    ('model.tpms_geometry', 'geometry', GEOMETRY, 'geometry'),
    ('model.tpms_point', 'compute', POINT, 'inlet'),
])
def test_only_physical_input_errors_get_a_field_correction(monkeypatch, method, owner, params, field):
    from queue import Queue

    from tm1.applications.protocol.catalog import Catalog
    from tm1.applications.protocol.framing import FrameDecoder
    from tm1.applications.worker.control import _queries

    def fail(*args, **kwargs):
        raise problem

    monkeypatch.setattr(tpms_calc, owner, fail)
    for problem, number, code in [(ValueError('outside model range'), -32000, 'input.invalid'),
                                  (RuntimeError('backend fault'), -32603, 'internal.error')]:
        requests, events = Queue(), Queue()
        requests.put(('test', method, params))
        requests.put(None)
        _queries(Catalog(), None, requests, events)
        kind, frame = events.get_nowait()
        reply, = FrameDecoder().feed(frame)
        error = reply['error']
        assert (kind, error['code'], error['data']['code']) == ('reply', number, code)
        if code == 'input.invalid':
            assert error['data']['details']['field'] == field

@pytest.mark.parametrize('stage', ['preparation', 'result', 'solver'])
def test_hello_keeps_the_verified_record_and_rejects_a_republished_image(tmp_path, stage):
    import shutil
    import subprocess
    import sys

    selected = extensions.load(stage, resolve_control(RunControl()).native_library if stage == 'solver' else None)
    image = tmp_path / selected.path.name
    shutil.copy2(selected.path, image)
    record = image.with_name('build.json' if stage == 'solver' else f'{stage}-build.json')
    record.write_text(json.dumps(dict(sha256=selected.sha256, source_commit='a' * 40)), encoding='utf-8')
    subprocess.run([sys.executable, '-c', '''
import json, os, sys
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from tm1.applications.protocol.catalog import Catalog
from tm1.applications.protocol.framing import FrameDecoder
from tm1.applications.worker.control import _queries
from tests.python.worker.client import HELLO
image, stage = Path(sys.argv[1]), sys.argv[2]
def select(path):
    global solver
    solver = str(path) if stage == 'solver' else None
    if stage != 'solver':
        os.environ[f'TPMSHX_{stage.upper()}_EXTENSION'] = str(path)
select(image)
def hello():
    requests, responses = Queue(), Queue()
    requests.put(('hello', 'protocol.hello', HELLO))
    requests.put(None)
    _queries(Catalog(), SimpleNamespace(native_library=solver, native_table_directory=None), requests, responses)
    kind, frame = responses.get_nowait()
    assert kind == 'reply'
    response, = FrameDecoder().feed(frame)
    return response
def commit():
    return next(row for row in hello()['result']['native_libraries'] if row['name'] == stage)['source_commit']
assert commit() == 'a' * 40
record = image.with_name('build.json' if stage == 'solver' else f'{stage}-build.json')
new = json.loads(record.read_text(encoding='utf-8'))
record.write_text(json.dumps(dict(new, source_commit='b' * 40)), encoding='utf-8')
assert commit() == 'a' * 40
other = image.with_name('new-' + image.name)
other.write_bytes(b'different published image')
if os.name == 'nt':
    select(other)
else:
    other.replace(image)
reply = hello()
assert 'new process' in reply['error']['message'] and 'result' not in reply
''', image, stage], check=True)

@pytest.mark.parametrize('missing,expected', [
    (('solver', 'geometry'), 'solver-absent'),
    (('preparation', 'geometry'), 'preparation-absent'),
])
def test_hello_preserves_first_error_order_for_missing_images(tmp_path, missing, expected):
    import subprocess
    import sys

    suffix = '.pyd' if sys.platform == 'win32' else '.abi3.so'
    absent = {name: str(tmp_path / f'{name}-absent{suffix}') for name in missing}
    valid_solver = resolve_control(RunControl()).native_library
    subprocess.run([sys.executable, '-c', '''
import json, os, sys
from queue import Queue
from types import SimpleNamespace
from tm1.applications.protocol.catalog import Catalog
from tm1.applications.protocol.framing import FrameDecoder
from tm1.applications.worker.control import _queries
from tests.python.worker.client import HELLO

absent = json.loads(sys.argv[1])
valid_solver, expected = sys.argv[2], sys.argv[3]
solver = absent.get('solver', valid_solver)
if 'geometry' in absent:
    os.environ['TPMSHX_GEOMETRY_EXTENSION'] = absent['geometry']
if 'preparation' in absent:
    os.environ['TPMSHX_PREPARATION_EXTENSION'] = absent['preparation']
requests, responses = Queue(), Queue()
requests.put(('hello', 'protocol.hello', HELLO))
requests.put(None)
_queries(Catalog(), SimpleNamespace(native_library=solver, native_table_directory=None), requests, responses)
kind, frame = responses.get_nowait()
assert kind == 'reply'
reply, = FrameDecoder().feed(frame)
assert 'error' in reply and 'result' not in reply
assert expected in reply['error']['message'], reply
''', json.dumps(absent), str(valid_solver), expected], check=True)
