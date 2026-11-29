"""Public native QD handoff, failure semantics and isolation with the qualified driver."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import linecache
import os
from pathlib import Path
import platform
import subprocess
import sys
from types import SimpleNamespace
from uuid import UUID
import warnings

import numpy as np
import pytest

from tm1.run_control.cancellation import CancelledError
from tm1.run_control.module_ports import RunControl
from tm1.file_io.case_io import load_case, save_case
from tm1.file_io.metrics_io import load_metrics
from tm1.file_io.result_io import load_result, save_result
from tm1.physical_models.fluid_props import WaterStateError, QuickDesignWaterFieldError
from tm1.postprocess.api import evaluate
from tm1.solvers.api import run_case
from tests.python.native import test_quick_design_driver as qd
from tests.python.native.test_quick_design_driver import prepared

ROOT = Path(__file__).resolve().parents[3]
quick_design_native = qd.quick_design_native
temperature_native = qd.temperature_native
temperature_driver = qd.temperature_driver


@pytest.fixture(scope='module')
def native_control():
    system = 'macos' if sys.platform == 'darwin' else ('windows' if os.name == 'nt' else 'linux')
    arch = platform.machine().lower()
    if arch in ('amd64', 'x86_64'):
        arch = 'x64' if os.name == 'nt' else 'x86_64'
    name = ('tpmshx_solver_shared.dll' if os.name == 'nt' else
            'libtpmshx_solver_shared.' + ('dylib' if sys.platform == 'darwin' else 'so'))
    path = Path(os.environ.get('TPMSHX_SOLVER_LIBRARY',
        str(ROOT / '.cache/native-deps/build' / f'pilot-{system}-{arch}' / name))).resolve()
    if not path.is_file():
        message = f'native solver qualification library is not built: {path}'
        if os.environ.get('TPMSHX_REQUIRE_NATIVE_DEPS_TESTS') == '1' or 'TPMSHX_SOLVER_LIBRARY' in os.environ:
            pytest.fail(message)
        pytest.skip(message)
    return RunControl(backend='cpp', native_library=str(path))


def compare_results(actual, raw, case):
    assert raw['code'] == 0, raw['error']
    plane = len(case.grid['dz']) == 1
    rtol, atol = (2e-12, 2e-10) if plane else (2e-11, 2e-9)
    assert actual.backend_id == 'cpp'
    status, values = raw['status'], raw['metrics']
    p, op = case.parameters, case.parameters['operating_point']
    count = 2 if p['prop_model'] == 'mean' else 1
    assert status[1] == count
    assert actual.run_status['converged'] == (status[0] == 0)
    assert actual.run_status['physical_validation'] == 'not_established'
    assert len(actual.run_status['passes']) == count
    for index, item in enumerate(actual.run_status['passes']):
        assert item['iterations'] == status[6+index*2]
        assert item['converged'] == (status[5+index*2] == 0)
        assert item['delegated_to_2d'] == plane
        assert item['residual'] == pytest.approx(values[40+index*2],rel=rtol,abs=atol)
    for key,field in zip(('Ta','Tb','Ts'), raw['fields']):
        np.testing.assert_allclose(actual.fields[key],field,rtol=rtol,atol=atol)
        assert actual.field_metadata[key]['unit'] == 'K'
    expected = {}
    for side,(name,suffix) in enumerate(zip('AB',('h','c'))):
        props = values[20*(count-1)+10*side:20*(count-1)+10*side+10]
        speed, hv, conductivity = props[7:10]
        velocity = (speed,0.,0.) if side == 0 else (0.,speed,0.) if p['arrangement']=='cross' else (-speed,0.,0.)
        for key,value in zip(('uc','vc','wc'),velocity):
            np.testing.assert_allclose(actual.fields[key+name],value,rtol=2e-10,atol=0.)
            assert actual.field_metadata[key+name]['unit'] == 'm/s'
        for key,value in (('h_v',hv),('K_ff',conductivity)):
            np.testing.assert_allclose(actual.fields[key+name],value,rtol=2e-10,atol=0.)
        for key,value in zip(('rho','mu','k','cp','Pr'),props[1:6]):
            assert actual.metadata['properties'][name][key] == pytest.approx(value,rel=2e-10)
        assert dict(actual.pressure_evidence[name]) == dict(inlet_absolute_Pa=values[44+side*2],
            outlet_absolute_Pa=values[45+side*2],choked=bool(status[9+side]),model='inlet_state_analytic_df')
        boundary = dict(mass_flow_kg_s=op['mdot_'+suffix],inlet_temperature_K=op['T_in_'+suffix],
                        cp_J_kgK=props[4],velocity_m_s=speed,density_kg_m3=props[1])
        assert actual.boundary_fluxes[name].keys() == boundary.keys()
        for key,value in boundary.items():
            assert actual.boundary_fluxes[name][key] == pytest.approx(value,rel=2e-10)
        outlet = (raw['fields'][0][-1].mean() if side == 0 else
                  (raw['fields'][1][:,-1] if p['arrangement']=='cross' else raw['fields'][1][0]).mean())
        expected['T_out_'+name] = outlet
        expected['Q' if side == 0 else 'Q_cold'] = op['mdot_'+suffix]*props[4]*(op['T_in_'+suffix]-outlet)*(1 if side == 0 else -1)
        expected['dP_'+name] = values[44+side*2]-values[45+side*2]
        expected['Re_'+name] = props[6]
        expected['mass_flow_'+name] = op['mdot_'+suffix]
    for key in ('K_ss','eps'):
        np.testing.assert_array_equal(actual.fields[key],case.design_fields[key])
    expected['energy_imbalance_rel'] = abs(expected['Q']-expected['Q_cold'])/max(abs(expected['Q']),abs(expected['Q_cold']),1e-30)
    metrics = evaluate(actual).metrics
    for key,value in expected.items():
        assert metrics[key].status == 'available', key
        assert metrics[key].value == pytest.approx(value,rel=2e-10,abs=2e-8)


@pytest.mark.parametrize('arrangement', ['cross', 'counter'])
@pytest.mark.parametrize('mode', ['const', 'mean'])
@pytest.mark.parametrize('pair,topology', [('air_water', 'Diamond'), ('water_air', 'Gyroid'),
                                         ('sco2_sco2', 'Diamond')])
def test_public_fields_metrics_and_pass_contract(native_control, quick_design_native, temperature_driver,
                                                arrangement, mode, pair, topology):
    case = prepared(arrangement, mode, pair, topology)
    # One bridge run serves the independent pass audit and the public result comparison.
    raw = qd.check_prepared(case, quick_design_native, temperature_driver)
    actual = run_case(case, native_control)
    compare_results(actual, raw, case)


def test_saved_width_sequence_and_integral_direction(native_control, tmp_path):
    case = prepared('counter', 'const')
    expected = run_case(case, native_control)
    params = dict(case.parameters, controls=dict(case.parameters['controls'], dirB=1.0))
    case = replace(case, grid=dict(case.grid, dx=case.grid['dx'].tolist()), parameters=params)
    path = tmp_path / 'case.h5'
    save_case(case, path)
    actual = run_case(load_case(path), native_control)
    for key in expected.fields:
        np.testing.assert_array_equal(actual.fields[key], expected.fields[key])


@pytest.mark.parametrize('bad_property, error, reason', [
    (True, AttributeError, "'numpy.ndarray' object has no attribute 'encode'"),
    (False, KeyError, 'topology'),
], ids=('array-property-mode', 'missing-text-keys'))
def test_saved_quick_text_reports_first_error(native_control, tmp_path, bad_property, error, reason):
    case = prepared('counter', 'const')
    parameters = dict(case.parameters, controls={**case.parameters['controls'], 'dirB': 3})
    if bad_property:
        parameters['prop_model'] = np.array([0, 1])
    else:
        del parameters['prop_model'], parameters['topology']
    path = tmp_path / 'invalid-text.h5'
    save_case(replace(case, parameters=parameters), path)
    case = load_case(path)
    with pytest.raises(error) as failure:
        run_case(case, native_control)
    assert failure.value.args == (reason,)


@pytest.mark.parametrize('changes, reason', [
    ({'maxit': 0}, 'invalid quick-design numerical controls'),
    ({'chunk': 0, 'dirB': 3}, 'invalid quick-design numerical controls'),
    ({'maxit': 2**64, 'chunk': 0}, 'iteration budget exceeds native size_t'),
    ({'chunk': 2**64, 'dirB': 3}, 'iteration budget exceeds native size_t'),
    ({'dirB': 3}, 'flow direction disagrees with arrangement'),
    # The binding packs only a direction that uint32 holds without loss.
    ({'dirB': 1.5}, 'flow direction disagrees with arrangement'),
    ({'dirB': '1'}, 'flow direction disagrees with arrangement'),
])
def test_saved_quick_control_errors_in_input_order(native_control, tmp_path, changes, reason):
    case = prepared('counter', 'const')
    controls = {**case.parameters['controls'], **changes}
    path = tmp_path / 'invalid-controls.h5'
    save_case(replace(case, parameters={**case.parameters, 'controls': controls}), path)
    case = load_case(path)
    with pytest.raises(ValueError, match=reason):
        run_case(case, native_control)


@pytest.mark.parametrize('name', ['K_ss', 'eps', 'eps_A'])
def test_saved_text_fields_are_rejected(native_control, tmp_path, name):
    case = prepared('counter', 'mean')
    values = dict(case.design_fields)
    values[name] = values[name].astype(str).tolist()
    path = tmp_path / 'invalid-fields.h5'
    save_case(replace(case, design_fields=values), path)
    with pytest.raises(TypeError, match='real numeric field'):
        run_case(load_case(path), native_control)


def test_pressure_evidence_copies_native_output(native_control, monkeypatch):
    from tm1.cpp_interface import quick_design
    case = prepared('counter', 'const')
    load = quick_design.ct.CDLL
    library = load(native_control.native_library)
    native_call = library.tpmshx_run_quick_design_v3
    sentinel = ((310123.25, 270456.5, 1), (420789.75, 410987.125, 0))
    calls = []

    def substitute_pressure(*args):
        native_call.argtypes, native_call.restype = substitute_pressure.argtypes, substitute_pressure.restype
        status = native_call(*args)
        assert status == 0
        result = quick_design.ct.cast(args[3], quick_design.ct.POINTER(quick_design._StageResult)).contents.raw
        assert result.stop in (0, 1) and result.completed_passes == 1
        calls.append(tuple((side.inlet, side.outlet, side.choked) for side in result.pressure))
        for side, values in zip(result.pressure, sentinel):
            side.inlet, side.outlet, side.choked = values
        return status

    monkeypatch.setattr(library, 'tpmshx_run_quick_design_v3', substitute_pressure)

    def observed_library(path, *args, **kwargs):
        if Path(path).resolve() == Path(native_control.native_library):
            return library
        return load(path, *args, **kwargs)

    monkeypatch.setattr(quick_design.ct, 'CDLL', observed_library)
    actual = run_case(case, native_control)
    assert len(calls) == 1 and calls[0] != sentinel
    for side, (inlet, outlet, choked) in zip(('A', 'B'), sentinel):
        assert dict(actual.pressure_evidence[side]) == dict(
            inlet_absolute_Pa=inlet, outlet_absolute_Pa=outlet,
            model='inlet_state_analytic_df', choked=bool(choked))


def test_stage_preserves_saved_grid_types_and_owned_output(native_control, monkeypatch):
    from tm1.preprocess import api
    from tm1.cpp_interface import quick_design
    case = prepared('counter', 'const')
    fixed = {key: np.array(value, dtype=np.float32) for key, value in case.design_fields.items()}
    grid = {**case.grid, 'dx': np.array(case.grid['dx'])}
    grid['dx'][:2] += [1e-7, -1e-7]
    grid['x_edges'] = np.concatenate(([0.], np.cumsum(grid['dx'])))
    op = {**case.parameters['operating_point'], 'T_in_h': np.int64(380), 'mdot_h': np.float32(.04)}
    case = replace(case, design_fields=fixed, grid=grid,
                   parameters={**case.parameters, 'operating_point': op})
    load = quick_design.ct.CDLL
    library = load(native_control.native_library)
    call, release = library.tpmshx_run_quick_design_v3, library.tpmshx_quick_run_release_v1
    observed = []
    released_fields = []
    released_declarations = []

    def run(*args):
        call.argtypes, call.restype = run.argtypes, run.restype
        view = quick_design.ct.cast(args[1], quick_design.ct.POINTER(quick_design._PreparedV2)).contents
        assert view.owner is None
        np.testing.assert_array_equal(np.ctypeslib.as_array(view.widths[0].data,
                                      shape=(view.widths[0].size,)), case.grid['dx'])
        status = call(*args)
        output = quick_design.ct.cast(args[3], quick_design.ct.POINTER(quick_design._StageResult)).contents
        assert status == 0 and output.owner
        observed.append(output.evidence.result_id.decode())
        return status

    def free(pointer):
        release.argtypes, release.restype = free.argtypes, free.restype
        output = quick_design.ct.cast(pointer, quick_design.ct.POINTER(quick_design._StageResult)).contents
        snapshot = {}
        for item in output.evidence.fields[:output.evidence.field_count]:
            key = item.name.decode()
            if key in ('K_ss', 'eps'):
                continue
            array = np.ctypeslib.as_array(
                quick_design.ct.cast(item.value.data, quick_design.ct.POINTER(quick_design.ct.c_double)),
                shape=(case.design_fields['eps'].size,))
            snapshot[key] = array.tobytes()
            array.fill(np.nan)
        released_fields.append(snapshot)
        declarations = {}
        for item in output.evidence.field_metadata[:output.evidence.field_metadata_count]:
            declarations[item.name.decode()] = (item.unit.decode(), item.state.decode())
            item.unit, item.state = b'released-unit', b'released-state'
        released_declarations.append(declarations)
        release(pointer)
        assert quick_design.ct.cast(pointer, quick_design.ct.POINTER(quick_design._StageResult)).contents.owner is None
        observed.append('released')

    def forbidden(*args, **kwargs):
        pytest.fail('saved Quick Design execution prepared the case again')

    monkeypatch.setattr(api, 'prepare_quick_design', forbidden)
    monkeypatch.setattr(library, 'tpmshx_run_quick_design_v3', run)
    monkeypatch.setattr(library, 'tpmshx_quick_run_release_v1', free)
    monkeypatch.setattr(quick_design.ct, 'CDLL', lambda path: library if Path(path).resolve()
                        == Path(native_control.native_library) else load(path))
    actual = run_case(case, native_control)
    assert observed == [actual.result_id, 'released']
    for key in ('K_ss', 'eps'):
        assert actual.fields[key].dtype == np.float32
        assert np.shares_memory(actual.fields[key], case.design_fields[key])
        np.testing.assert_array_equal(actual.fields[key], case.design_fields[key])
    for key in case.grid:
        np.testing.assert_array_equal(actual.grid[key], case.grid[key])
    for key, source in (('inlet_temperature_K', 'T_in_h'), ('mass_flow_kg_s', 'mdot_h')):
        original = case.parameters['operating_point'][source]
        assert type(actual.boundary_fluxes['A'][key]) is type(original)
        assert actual.boundary_fluxes['A'][key] == original
    assert np.isfinite(actual.fields['Ta']).all()
    cooler = replace(case, parameters={**case.parameters, 'operating_point': {**op, 'T_in_h': 375.}})
    second = run_case(cooler, native_control)
    assert actual.result_id != second.result_id
    assert UUID(actual.result_id).version == UUID(second.result_id).version == 4
    assert actual.fields['Ta'].tobytes() != second.fields['Ta'].tobytes()
    assert observed == [actual.result_id, 'released', second.result_id, 'released']
    for result, snapshot, declarations in zip((actual, second), released_fields, released_declarations, strict=True):
        assert set(snapshot) == set(result.fields) - {'K_ss', 'eps'}
        assert {key: (item['unit'], item['state']) for key, item in result.field_metadata.items()} == declarations
        for key, data in snapshot.items():
            assert result.fields[key].tobytes() == data
            assert result.field_metadata[key]['axes'] == ('x', 'y', 'z')
            assert not np.shares_memory(actual.fields[key], second.fields[key])


def test_unscoped_air_notice_uses_solver_call_site_once(native_control, monkeypatch):
    from tm1.physical_models import nu_correlations
    from tm1.solvers import quick_design

    case = prepared('counter', 'const', 'water_air')
    op = {**case.parameters['operating_point'], 'T_in_h': 380., 'P_in_h': 3e6, 'mdot_c': .001}
    case = replace(case, parameters={**case.parameters, 'operating_point': op})
    monkeypatch.setattr(nu_correlations, '_EXTRAP_WARNED', set())
    monkeypatch.setattr(quick_design, '__warningregistry__', {}, raising=False)
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter('default')
        quick_design.run_case(case, native_control)
        quick_design.run_case(case, native_control)
        # Exercise the Python filter after the model permits the notice again.
        nu_correlations.reset_extrap_warn_registry()
        quick_design.run_case(case, native_control)
    assert len(emitted) == 1
    notice = emitted[0]
    assert notice.category is UserWarning
    assert str(notice.message) == ('[Nu extrap] Diamond: Re=[82,82] outside fit window [400,16000]. '
                                   'Suppressing further warnings for this (tpms, side).')
    assert Path(notice.filename).resolve() == Path(quick_design.__file__).resolve()
    assert linecache.getline(notice.filename, notice.lineno).lstrip().startswith('record_native_design_ranges(')


@pytest.mark.parametrize('termination', ['cancel', 'callback', 'native_error'])
def test_stage_releases_output_on_errors(native_control, monkeypatch, termination):
    from tm1.cpp_interface import quick_design
    case = prepared('counter', 'const')
    load = quick_design.ct.CDLL
    library = load(native_control.native_library)
    release = library.tpmshx_quick_run_release_v1
    released = []

    def free(pointer):
        release.argtypes, release.restype = free.argtypes, free.restype
        release(pointer)
        released.append(True)

    def fail(_):
        raise LookupError('stage callback failed')

    control = native_control
    if termination == 'cancel':
        progress = []
        control = replace(control, progress=progress.append, cancel_check=lambda: bool(progress))
        exception, message = CancelledError, 'Solver cancelled by user'
    elif termination == 'callback':
        control = replace(control, progress=fail)
        exception, message = LookupError, 'stage callback failed'
    else:
        op = {**case.parameters['operating_point'], 'T_in_c': 500.}
        case = replace(case, parameters={**case.parameters, 'operating_point': op})
        exception, message = WaterStateError, 'water'
    monkeypatch.setattr(library, 'tpmshx_quick_run_release_v1', free)
    monkeypatch.setattr(quick_design.ct, 'CDLL', lambda path: library if Path(path).resolve()
                        == Path(native_control.native_library) else load(path))
    with pytest.raises(exception, match=message):
        run_case(case, control)
    assert released == [True]


def test_stage_symbol_is_required(native_control, monkeypatch):
    from tm1.cpp_interface import quick_design
    case = prepared('counter', 'const')
    library = quick_design.ct.CDLL(native_control.native_library)

    class MissingStage:
        def __getattr__(self, name):
            if name == 'tpmshx_run_quick_design_v3':
                raise AttributeError(name)
            return getattr(library, name)

    monkeypatch.setattr(quick_design.ct, 'CDLL', lambda _: MissingStage())
    with pytest.raises(ValueError, match='lacks the Quick Design v3 stage'):
        run_case(case, native_control)


def test_saved_case_then_release_symbol_then_warm_start(native_control, tmp_path, monkeypatch):
    from tm1.cpp_interface import quick_design

    case = prepared('counter', 'const')
    path = tmp_path / 'invalid-seed.h5'
    save_case(replace(case, parameters={**case.parameters, 'initial_fields': (1., 2., 3.)}), path)
    case = load_case(path)
    with pytest.raises(ValueError, match='warm start disagrees with prepared grid'):
        run_case(case, native_control)
    library = quick_design.ct.CDLL(native_control.native_library)

    class MissingRelease:
        def __getattr__(self, name):
            if name == 'tpmshx_quick_run_release_v1':
                raise AttributeError(name)
            return getattr(library, name)

    monkeypatch.setattr(quick_design.ct, 'CDLL', lambda _: MissingRelease())
    with pytest.raises(AttributeError, match='tpmshx_quick_run_release_v1'):
        run_case(case, native_control)
    bad_model = replace(case, metadata={**case.metadata, 'model': 'invalid'})
    with pytest.raises(ValueError, match='unsupported quick-design physical model'):
        run_case(bad_model, native_control)


def test_failed_range_query_keeps_completed_side(native_control, monkeypatch):
    from tm1.cpp_interface import quick_design as wire
    from tm1.run_control.run_warnings import warning_scope
    from tm1.solvers import quick_design

    case = prepared('counter', 'mean', 'water_air')
    library = wire.ct.CDLL(native_control.native_library)
    query = library.tpmshx_quick_run_ranges_v2
    seen = []

    def missing_second_side(output, index, side):
        seen.append((index, side))
        if side == 1:
            return wire._Ranges()
        query.argtypes, query.restype = missing_second_side.argtypes, missing_second_side.restype
        return query(output, index, side)

    monkeypatch.setattr(library, 'tpmshx_quick_run_ranges_v2', missing_second_side)
    monkeypatch.setattr(wire.ct, 'CDLL', lambda _: library)
    with warning_scope({}) as records, pytest.raises(RuntimeError, match='no pass ranges'):
        quick_design.run_case(case, native_control)
    assert seen == [(0, 0), (0, 1)]
    assert {key[-1] for key in records if key[0] == 'nu'} == {('A', 'design-inlet-pass', 'scalar')}


def test_warnings_use_native_pass_evidence_without_python_numerics(native_control, quick_design_native, monkeypatch):
    from tm1.physical_models import design_fluids, fluid_props
    from tm1.cpp_interface import quick_design
    case = prepared('counter', 'mean', 'water_air')
    p = case.parameters
    case = replace(case, parameters={**p, 'operating_point': {
        **p['operating_point'], 'T_in_h':380., 'P_in_h':3e6, 'mdot_c':.001}})
    raw = quick_design_native(case)
    def forbidden(*args, **kwargs):
        pytest.fail('native execution called a Python property implementation')
    monkeypatch.setattr(design_fluids, 'fluid_props', forbidden)
    monkeypatch.setattr(fluid_props, 'check_water_state', forbidden)
    samples = []
    original = quick_design._pass_records
    def observe(library, output, index, side):
        row = output.raw.passes[index].sides[side]
        samples.append((index, side, row.evaluation_temperature, row.reynolds))
        return original(library, output, index, side)
    monkeypatch.setattr(quick_design, '_pass_records', observe)
    actual = run_case(case, native_control)
    assert len(samples) == 4
    for ordinal, (index, side, temperature, reynolds) in enumerate(samples):
        assert (index, side) == divmod(ordinal, 2)
        offset = index*20 + side*10
        np.testing.assert_allclose([temperature,reynolds],raw['metrics'][[offset,offset+6]],rtol=2e-10)
    warnings = actual.metadata['diagnostics']['warnings_list']
    assert any('water_cp' in message for message in warnings)
    assert any('design-inlet-pass' in message for message in warnings)
    assert any('design-mean-pass' in message for message in warnings)
    compare_results(actual, raw, case)


@pytest.mark.parametrize('arrangement,pressure,stage,index', [
    ('cross', 100200., 'inlet', (0, 39, 0)), ('cross', 102400., 'mean', (0, 39, 0)),
    ('counter', 51700., 'inlet', (0, 0, 0)), ('counter', 53500., 'mean', (0, 0, 0)),
])
def test_water_failure_retains_executed_pass_and_cell(native_control, arrangement, pressure, stage, index):
    from tests.python.design.test_forward import _case
    from tm1.preprocess.quick_design import prepare_quick_design
    op = replace(_case(), T_in_h=550., mdot_c=.2, P_in_c=pressure)
    case = prepare_quick_design(op, 'Diamond', 7., .5, .084, .025, arrangement,
                                case_id='water-field', prop_model='mean')
    with pytest.raises(QuickDesignWaterFieldError) as caught:
        run_case(case, native_control)
    error = caught.value
    details = error.details
    assert (details['pass'], details['phase'], details['side'], details['cell_index']) == (stage, 'thermal_return', 'B', index)
    assert details['layout'] == ('plane' if arrangement == 'cross' else 'volume')
    assert details['P_abs_Pa'] == pressure and details['T_K'] > op.T_in_c
    assert f"T={details['T_K']:.6g} K" in str(error)
    passes = ('inlet',) if stage == 'inlet' else ('inlet', 'mean')
    assert [(s['property_pass'], s['side']) for s in details['pass_samples']] == [
        (name, side) for name in passes for side in 'AB']
    assert isinstance(error.__cause__, WaterStateError) and details['causes'] == (error.__cause__.diagnostic,)


@pytest.mark.parametrize('failure', ['cancel', 'callback_error', 'water_input', 'water_field'])
def test_failed_run_then_success_and_warm_input_preserved(native_control, failure):
    case = prepared('cross', 'mean')
    p = case.parameters
    shape = tuple(len(case.grid['d' + axis]) for axis in 'xyz')
    seed = tuple(np.full(shape, t) for t in (340., 330., 335.))
    bad = replace(case, parameters={**p, 'initial_fields': seed})
    control = native_control
    if failure == 'water_input':
        bad = replace(bad, parameters={**bad.parameters,
            'operating_point': {**p['operating_point'], 'T_in_c': 500.}})
        exception = WaterStateError
    elif failure == 'water_field':
        seed[1][0, 0, 0] = 500.
        bad = replace(bad, parameters={**p, 'initial_fields': seed})
        exception = QuickDesignWaterFieldError
    elif failure == 'cancel':
        progressed = []
        control = replace(control, progress=progressed.append, cancel_check=lambda: bool(progressed))
        exception = CancelledError
    else:
        def failing_callback(percent):
            raise LookupError('callback did not complete')
        control = replace(control, progress=failing_callback)
        exception = LookupError
    saved = [value.copy() for value in bad.parameters['initial_fields']]
    with pytest.raises(exception) as caught:
        run_case(bad, control)
    if failure == 'water_field':
        from pickle import dumps, loads
        details = caught.value.details
        assert caught.value.diagnostic['code'] == 'quick.water_field'
        assert (details['pass'], details['side'], details['cell_index'], details['T_K']) == (
            'external_warm_start', 'B', (0, 0, 0), 500.)
        assert details['P_abs_Pa'] == p['operating_point']['P_in_c']
        assert details['causes'][0]['code'] == 'fluid.water_state'
        assert details['causes'][0]['message'] == str(caught.value.__cause__)
        assert loads(dumps(caught.value)).details == details
    for actual, expected in zip(bad.parameters['initial_fields'], saved):
        np.testing.assert_array_equal(actual, expected)
    assert run_case(case, native_control).run_status['converged']


def test_budget_exhaustion_is_saved_as_unconverged(native_control, tmp_path):
    case = prepared('cross', 'mean')
    p = case.parameters
    case = replace(case, parameters={**p, 'controls': {**p['controls'], 'maxit': 7, 'chunk': 5}})
    result = run_case(case, native_control)
    assert not result.run_status['converged']
    assert [item['iterations'] for item in result.run_status['passes']] == [7, 7]
    settings = result.metadata['effective_settings']
    assert settings['route'] == 'quick_design'
    assert settings['thermal']['chunk_iterations'] == 5 and settings['thermal']['max_iterations'] == 7
    assert settings['execution']['completed_passes'] == 2 and settings['execution']['stop'] == 1
    assert settings['thermal']['algorithm'] == result.metadata['native']['temperature_algorithm']
    assert result.metadata['diagnostic_records'][-1]['code'] == 'quick.thermal_budget'

    save_result(result, tmp_path / 'unconverged.h5')
    restored = load_result(tmp_path / 'unconverged.h5')
    assert restored.run_status == result.run_status
    assert restored.metadata['native']['solver_abi'] == 1


def test_water_error_preserves_a_truncated_native_cause():
    from tm1.cpp_interface.quick_design import _quick_error, _WaterFailure
    from tm1.run_control.diagnostics import QuickDesignWaterFieldError

    failure = _WaterFailure(cause=b'water state \xe6\xb0')
    error = _quick_error(3, 'external warm start', failure, (2, 3, 1))
    assert isinstance(error, QuickDesignWaterFieldError)
    assert str(error.__cause__) == 'water state \ufffd'


def test_quick_sco2_diagnostics_follow_each_pass_and_native_budget_notice(native_control):
    case = prepared('counter', 'mean', 'sco2_sco2')
    case = replace(case, parameters={**case.parameters,
        'controls': {**case.parameters['controls'], 'maxit': 7, 'chunk': 5}})
    result = run_case(case, native_control)
    records = result.metadata['diagnostic_records']
    for stage in ('design-inlet-pass', 'design-mean-pass'):
        for side in 'AB':
            codes = [row['code'] for row in records if row['details'].get('stage') == stage
                     and row['details'].get('side') == side and row['code'] in ('nu.representative_pr', 'nu.re_range')]
            assert codes == ['nu.representative_pr', 'nu.re_range']
    # The native stage gives the notice with the stop and pass of the last thermal pass.
    assert [row['code'] for row in records].count('quick.thermal_budget') == 1
    notice = records[-1]
    assert notice['code'] == 'quick.thermal_budget'
    assert notice['message'] == 'Quick-design thermal solve did not converge.'
    assert (notice['details']['stop'], notice['details']['pass'], notice['details']['iterations']) == (1, 'mean', 7)
    assert notice['details']['stop'] == result.metadata['effective_settings']['execution']['stop']
    assert result.metadata['diagnostics']['warnings_list'].count(notice['message']) == 1
    assert [item['converged'] for item in result.run_status['passes']] == [False, False]


@pytest.mark.parametrize('change,reason', [
    ('version', 'unknown model resource: fluid@0'),
    ('fluid', 'quick-design fluid resource disagrees with operating point'),
    # A value that is not text never gets a valid resource identity.
    ('fluid_number', 'quick-design fluid resource disagrees with operating point'),
    ('fluid_array', 'quick-design fluid resource disagrees with operating point'),
    ('name_path', 'quick-design fluid resource disagrees with operating point'),
    ('version_path', 'unknown model resource: fluid@0'),
    ('closure', 'quick-design closure takes no fixed parameters'),
    ('count', 'quick-design model resources are incomplete'),
    ('empty', 'quick-design model resources are incomplete'),
])
def test_native_stage_rejects_changed_saved_models(native_control, change, reason):
    from tm1.data_types.model_refs import ModelRef

    case = prepared('cross', 'const')
    closure, hot, cold = case.model_refs
    refs = {'version': (closure, hot, replace(cold, version='0')),
            'fluid': (closure, hot, ModelRef('fluid', cold.version, {'fluid': 'air'})),
            'fluid_number': (closure, hot, ModelRef('fluid', cold.version, {'fluid': 123})),
            'fluid_array': (closure, replace(hot, parameters={'fluid': np.array([214, 215])}), cold),
            'name_path': (closure, replace(hot, name=Path('fluid')), cold),
            'version_path': (closure, replace(hot, version=Path('0')), cold),
            'closure': (ModelRef(closure.name, closure.version, {'fluid': 'air'}), hot, cold),
            'count': (closure, hot), 'empty': ()}[change]
    progress = []
    with pytest.raises(ValueError) as caught:
        run_case(replace(case, model_refs=refs), replace(native_control, progress=progress.append))
    assert str(caught.value) == reason and progress == []
    if change != 'empty':
        # Only the saved-case host keeps the empty list check: native count zero selects installed models.
        assert caught.value.diagnostic['code'] == 'stage.invalid_input'


def test_two_runs_cancel_only_one(native_control, quick_design_native):
    first, second = prepared('cross', 'mean'), prepared('counter', 'mean', 'sco2_sco2')
    progressed = []
    cancelled_control = replace(native_control, progress=progressed.append,
                                cancel_check=lambda: bool(progressed))
    with ThreadPoolExecutor(max_workers=2) as workers:
        cancelled = workers.submit(run_case, first, cancelled_control)
        completed = workers.submit(run_case, second, native_control)
        with pytest.raises(CancelledError):
            cancelled.result()
        result = completed.result()
    compare_results(result, quick_design_native(second), second)


@pytest.mark.parametrize('invalid', ['missing', 'relative', 'wrong_abi', 'unknown_mode', 'unknown_3d_mode', 'dimension'])
def test_library_and_capability_errors_are_explicit(native_control, tmp_path, monkeypatch, invalid):
    from tm1.cpp_interface import quick_design
    case = prepared()
    control = native_control
    if invalid == 'missing':
        control = replace(control, native_library=str(tmp_path / 'missing'))
        exception, match = FileNotFoundError, 'missing'
    elif invalid == 'relative':
        control = replace(control, native_library='relative.dll')
        exception, match = FileNotFoundError, 'relative.dll'
    elif invalid == 'wrong_abi':
        monkeypatch.setattr(quick_design.ct, 'CDLL', lambda path: SimpleNamespace(tpmshx_solver_abi_version=lambda: 99))
        exception, match = ValueError, 'ABI: 99'
    elif invalid in ('unknown_mode', 'unknown_3d_mode'):
        case = replace(case, metadata={**case.metadata, 'mode': 'unknown'})
        if invalid == 'unknown_3d_mode':
            case = replace(case, grid={**case.grid, 'dimension': 3})
        exception, match = ValueError, 'unsupported solver mode'
    else:
        case = replace(case, metadata={**case.metadata, 'mode': 'full'},
                       grid={**case.grid, 'dimension': 4})
        exception, match = ValueError, 'unsupported physical dimension'
    with pytest.raises(exception, match=match):
        run_case(case, control)


def test_fresh_process_replays_saved_case_without_python_kernels(native_control, tmp_path):
    case_path, result_path = tmp_path / 'case.h5', tmp_path / 'result.h5'
    save_case(prepared('counter', 'mean', 'sco2_sco2'), case_path)
    code = '''
from pathlib import Path
import os
import sys
from unittest.mock import patch
images = []
def capture(event, args):
    if event == 'ctypes.dlopen' and args[0] and 'tpmshx_' in Path(args[0]).name.lower():
        images.append(Path(args[0]).resolve())
sys.addaudithook(capture)
missing = str(Path(sys.argv[1]).parent / 'absent-library')
with patch.dict(os.environ, {f'TPMSHX_{stage}_LIBRARY': missing for stage in ('RESULT', 'PREPARATION', 'GEOMETRY')}):
    from tm1.file_io.case_io import load_case
    from tm1.run_control.module_ports import RunControl
    from tm1.solvers.api import run_case
    result = run_case(load_case(sys.argv[1]), RunControl(backend='cpp', native_library=sys.argv[3]))
if images != [Path(sys.argv[3]).resolve()]:
    raise AssertionError(images)
from tm1.file_io.result_io import save_result
from tm1.postprocess.api import evaluate
assert result.run_status['converged'] and evaluate(result).metrics['Q'].status == 'available'
save_result(result, sys.argv[2])
forbidden = ('numba', 'tm1.solvers.ltne_', 'tm1.solvers.simple_',
             'tm1.solvers._kernels', 'tm1.solvers.backends.python.quick_design')
assert not [name for name in sys.modules if name.startswith(forbidden)]
'''
    process = subprocess.run([sys.executable, '-c', code, str(case_path), str(result_path),
                              native_control.native_library], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert process.returncode == 0, process.stdout + process.stderr
    restored = load_result(result_path)
    assert restored.backend_id == 'cpp' and restored.run_status['converged']


def test_parallel_selection_keeps_native_backend_and_infeasible_candidates(
        native_control, monkeypatch, tmp_path):
    from threading import Lock
    from tm1.applications.design import select
    from tm1.applications.design.cases import DesignCase

    # The 4 mm cell exceeds this inlet-pressure limit even at the largest
    # build width; the 8 mm cell completes the real sizing search and solve.
    cases = [DesignCase(1, 'air', 688.23, 1088700., .2855, 'water', 320.,
                        200000., .5, 30., 2e-5, .05)]
    nodes = dict(topo=['Diamond'], l=[4., 8.], t=[.4])
    library = native_control.native_library
    table_directory = str(tmp_path / 'tables')
    Path(table_directory).mkdir()
    parent_pid = os.getpid()
    progress, lock = [], Lock()

    def report(percent):
        # A real host callback can own unpicklable state (for example Qt).
        with lock:
            progress.append(percent)

    control = replace(native_control, native_table_directory=table_directory,
                      progress=report)

    def traced_sizing(log_directory):
        def size(*args, **kwargs):
            from unittest.mock import patch
            from tm1.applications.design.sizing import size_fixed_cell
            from tm1.solvers import api

            child = kwargs['control']
            assert child.backend == 'cpp'
            assert child.native_library == library
            assert child.native_table_directory == table_directory
            if os.getpid() != parent_pid:
                assert all(getattr(child, name) is None for name in (
                    'progress', 'cancel_check', 'iteration', 'outer_iteration', 'residual'))
            calls = []
            original = api.run_case

            def run(prepared_case, control):
                result = original(prepared_case, control)
                assert result.backend_id == 'cpp'
                calls.append(result.backend_id)
                return result

            with patch.object(api, 'run_case', run):
                design = size_fixed_cell(*args, **kwargs)
            (log_directory / f'{design.l}.json').write_text(json.dumps(dict(
                pid=os.getpid(), calls=calls, feasible=design.feasible)))
            return design
        return size

    results = []
    for n_jobs in (1, 2):
        log_directory = tmp_path / str(n_jobs)
        log_directory.mkdir()
        monkeypatch.setattr(select, 'size_fixed_cell', traced_sizing(log_directory))
        completed = []
        designs, best = select.enumerate_select(
            cases, nodes=nodes, n_jobs=n_jobs, control=control, completed=completed)
        assert designs is completed and len(designs) == 2
        assert [design.feasible for design in designs] == [False, True]
        assert designs[0].reason == 'dP>lim@s_max' and best is designs[1]
        assert designs[0].code == 'quick.pressure_at_max_span' and designs[1].code is None
        traces = [json.loads((log_directory / f'{l}.json').read_text()) for l in nodes['l']]
        assert not traces[0]['calls'] and traces[1]['calls']
        if n_jobs == 1:
            assert all(trace['pid'] == parent_pid for trace in traces)
        else:
            assert all(trace['pid'] != parent_pid for trace in traces)
        results.append(designs)
        if n_jobs == 1:
            assert progress
            serial_progress_count = len(progress)
    assert len(progress) == serial_progress_count
    assert results[1] == results[0]


@pytest.mark.parametrize('exhausted', [False, True])
def test_saved_qd_cpp_cli_solve_postprocess_and_replay(native_control, tmp_path, exhausted):
    case = prepared('cross', 'mean')
    if exhausted:
        case = replace(case, parameters={**case.parameters, 'controls': {
            **case.parameters['controls'], 'maxit': 7, 'chunk': 5}})
    source, tables = tmp_path / 'case.h5', tmp_path / 'tables'
    save_case(case, source)
    original = source.read_bytes()
    expected = run_case(case, native_control)
    outputs = []
    for attempt in range(2):
        output = tmp_path / f'result-{attempt}.h5'
        command = [sys.executable, str(ROOT / 'main.py'), 'solve',
                   str(source), str(output), '--backend', 'cpp',
                   '--native-library', native_control.native_library,
                   '--native-table-directory', str(tables)]
        process = subprocess.run(command, cwd=ROOT, capture_output=True, encoding='utf-8', timeout=60)
        assert process.returncode == (2 if exhausted else 0), process.stdout + process.stderr
        result = load_result(output)
        assert result.backend_id == 'cpp' and result.run_status == expected.run_status
        assert result.run_status['converged'] is (not exhausted)
        for name in expected.fields:
            np.testing.assert_array_equal(result.fields[name], expected.fields[name])
        assert result.pressure_evidence == expected.pressure_evidence
        assert native_control.native_library not in str(result.metadata)
        assert str(tables) not in str(result.metadata)
        outputs.append(output)
    assert source.read_bytes() == original
    metrics_path = tmp_path / 'metrics.json'
    process = subprocess.run([
        sys.executable, str(ROOT / 'main.py'), 'postprocess',
        str(outputs[1]), str(metrics_path)], cwd=ROOT, capture_output=True, encoding='utf-8', timeout=60)
    assert process.returncode == 0, process.stdout + process.stderr
    performance = load_metrics(metrics_path)
    assert performance.source_result_id == load_result(outputs[1]).result_id
    assert performance.metrics == evaluate(expected).metrics


def test_cpp_cli_missing_library_preserves_existing_result(native_control, tmp_path):
    source, output = tmp_path / 'case.h5', tmp_path / 'result.h5'
    save_case(prepared(), source)
    output.write_bytes(b'previous result')
    missing = tmp_path / 'missing-library'
    process = subprocess.run([
        sys.executable, str(ROOT / 'main.py'), 'solve', str(source), str(output),
        '--backend', 'cpp', '--native-library', str(missing)],
        cwd=ROOT, capture_output=True, encoding='utf-8', timeout=60)
    assert process.returncode != 0 and 'missing-library' in process.stderr
    assert output.read_bytes() == b'previous result'


@pytest.mark.parametrize('mode', ['fixed', 'auto'])
def test_design_cli_performs_real_native_sizing(native_control, tmp_path, monkeypatch, mode):
    import openpyxl
    from tm1.applications.design import cli
    from tm1.solvers import api

    source, output = tmp_path / 'spec.csv', tmp_path / 'design.xlsx'
    source.write_text(
        'case,hot_fluid,T_in_h_K,P_in_h_kPa,mdot_h,cold_fluid,T_in_c_K,P_in_c_kPa,'
        'mdot_c,Q_kW,dPlim_h,dPlim_c\n'
        '1,air,688.23,1088.7,0.2855,water,320,200,0.5,0.03,0.00002,0.05\n')
    before = source.read_bytes()
    observed = []
    original = api.run_case

    def run(prepared_case, control):
        result = original(prepared_case, control)
        assert result.backend_id == 'cpp'
        observed.append(result)
        return result

    monkeypatch.setattr(api, 'run_case', run)
    arguments = ['--xlsx', str(source), '--mode', mode, '--out', str(output),
                 '--jobs', '1', '--backend', 'cpp',
                 '--native-library', native_control.native_library]
    arguments += (['--cell', 'Diamond,8,0.4'] if mode == 'fixed' else
                  ['--nodes', 'Diamond:4,8:0.4'])
    assert cli.run(arguments) == 0 and observed
    assert observed[-1].run_status['converged']
    assert source.read_bytes() == before
    workbook = openpyxl.load_workbook(output, read_only=True, data_only=True)
    try:
        summary = list(workbook['构型汇总'].values)
        feasibility = summary[0].index('可行')
        assert [row[feasibility] for row in summary[1:]] == (
            ['是'] if mode == 'fixed' else ['否', '是'])
        detail = list(workbook['算例明细'].values)
        assert len(detail) == 2  # Only the completed feasible design has case evidence.
        assert native_control.native_library not in str(summary + detail)
    finally:
        workbook.close()


@pytest.mark.parametrize('termination', ['completed', 'host_cancel', 'qt_cancel', 'callback_error'])
def test_real_qt_worker_native_sizing_and_terminal_signals(native_control, tmp_path, termination):
    source = tmp_path / 'spec.csv'
    source.write_text(
        'case,hot_fluid,T_in_h_K,P_in_h_kPa,mdot_h,cold_fluid,T_in_c_K,P_in_c_kPa,'
        'mdot_c,Q_kW,dPlim_h,dPlim_c\n'
        '1,air,688.23,1088.7,0.2855,water,320,200,0.5,0.03,0.00002,0.05\n')
    # Check the real worker in a fresh process to audit its imports.
    code = '''
import gc
import json
import math
import sys
from threading import Event, get_ident
import time
from unittest.mock import patch

from PySide6.QtCore import QObject, Slot
from PySide6.QtWidgets import QApplication
from tm1.applications.gui.controllers import main_thread_gc
from tm1.run_control.module_ports import RunControl
from tm1.solvers import api
from tm1.applications.gui.ui.quick_design_job import QuickDesignJob

app = QApplication(['native-qd-worker', '-platform', 'offscreen'])
main_thread_gc.install(app)
source, library, termination = sys.argv[1:]
main_thread = get_ident()
progress, callback_threads, calls, native_results = [], [], [], []
stop = Event()

class Receiver(QObject):
    def __init__(self):
        super().__init__()
        self.results, self.errors, self.threads = [], [], []
        self.cancel_count, self.finished_count = 0, 0

    @Slot(object)
    def result(self, value):
        self.threads.append(get_ident())
        self.results.append(value)

    @Slot(str)
    def error(self, value):
        self.threads.append(get_ident())
        self.errors.append(value)

    @Slot()
    def cancelled(self):
        self.threads.append(get_ident())
        self.cancel_count += 1

    @Slot()
    def finished(self):
        self.threads.append(get_ident())
        self.finished_count += 1

def report(percent):
    progress.append(percent)
    callback_threads.append(get_ident())
    # Enter a real native numerical chunk before requesting either kind of
    # cancellation or raising through the ctypes callback error boundary.
    if percent > 0:
        if termination == 'host_cancel':
            stop.set()
        elif termination == 'qt_cancel':
            worker.requestInterruption()
        elif termination == 'callback_error':
            raise LookupError('native Qt progress failed')

control = RunControl(backend='cpp', native_library=library,
                     progress=report, cancel_check=stop.is_set)
params = dict(file=source, mode='fixed', cell=('Diamond', 8., .4),
              arrangement='cross', rho_s=7900., k_s=16., prop_model='const',
              height=None, refine=False)
worker = QuickDesignJob(params, control=control)
receiver = Receiver()
worker.finished_with_result.connect(receiver.result)
worker.error_signal.connect(receiver.error)
worker.cancelled.connect(receiver.cancelled)
worker.finished.connect(receiver.finished)
original_run = api.run_case

def traced_run(case, control):
    calls.append(dict(backend=control.backend, library=control.native_library,
                      thread=get_ident()))
    result = original_run(case, control)
    native_results.append(result)
    assert result.backend_id == 'cpp'
    return result

# Use the fixed production Quick grid for real worker completion.
with patch.object(api, 'run_case', traced_run):
    assert not gc.isenabled()
    started = time.monotonic()
    worker.start()
    # The fixed production grid can exceed 50 seconds on Windows CI.
    deadline = started + (240 if termination == 'completed' else 50)
    while not receiver.finished_count and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.001)
    timed_out = not receiver.finished_count
    if timed_out:
        worker.requestInterruption()
    assert worker.wait(5000), 'native Qt worker did not exit after interruption'
    app.processEvents()
    elapsed_s = time.monotonic() - started

assert not timed_out, ('native Qt worker exceeded its test deadline', termination, elapsed_s)
assert receiver.finished_count == 1
assert calls and all(c['backend'] == 'cpp' and c['library'] == library for c in calls)
assert all(c['thread'] != main_thread for c in calls)
assert progress and max(progress) > 0
assert all(t != main_thread for t in callback_threads)
assert receiver.threads and all(t == main_thread for t in receiver.threads)
if termination == 'callback_error':
    assert receiver.errors == ['LookupError: native Qt progress failed'], receiver.errors
    assert not receiver.results and receiver.cancel_count == 0
elif termination in ('host_cancel', 'qt_cancel'):
    assert not receiver.errors and receiver.cancel_count == 1
    result, = receiver.results
    assert result['termination_reason'] == 'cancelled' and result['partial']
    assert result['all'] == [] and result['best'] is None
else:
    assert not receiver.errors and receiver.cancel_count == 0, (receiver.errors, receiver.cancel_count)
    result, = receiver.results
    assert result['termination_reason'] == 'completed' and not result['partial']
    assert len(result['all']) == 1 and result['all'] == result['feasible']
    best = result['best']
    assert best is result['all'][0] and best.feasible
    assert native_results and native_results[-1].run_status['converged']
    assert native_results[-1].metadata['native']['capability'] == 'quick_design_v1'
    assert all(math.isfinite(row['Q_W']) and row['Q_W'] >= 30 for row in best.percase)

forbidden = ('numba', 'tm1.solvers.ltne_', 'tm1.solvers.simple_',
             'tm1.solvers._kernels', 'tm1.solvers.backends.python.quick_design')
assert not [name for name in sys.modules if name.startswith(forbidden)]
print('QD_QT_RESULT=' + json.dumps(dict(termination=termination, native_calls=len(calls),
    completed_native_calls=len(native_results), progress_count=len(progress),
    terminal_results=len(receiver.results), errors=receiver.errors,
    cancelled=receiver.cancel_count, finished=receiver.finished_count, no_numba=True,
    elapsed_s=elapsed_s, timed_out=timed_out,
    selected_Q_W=([float(row['Q_W']) for row in result['best'].percase]
                  if termination == 'completed' else []))))
'''
    process = subprocess.run([sys.executable, '-c', code, str(source),
                              native_control.native_library, termination],
                             cwd=ROOT, capture_output=True, text=True,
                             timeout=260 if termination == 'completed' else 60)
    assert process.returncode == 0, process.stdout + process.stderr
    report = next(line.removeprefix('QD_QT_RESULT=') for line in process.stdout.splitlines()
                  if line.startswith('QD_QT_RESULT='))
    report = json.loads(report)
    assert report['termination'] == termination and report['no_numba']
    assert report['native_calls'] > 0 and report['finished'] == 1
    print('QD_QT_RESULT=' + json.dumps(report, sort_keys=True))
