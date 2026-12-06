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
    name = '_tm1_solver.pyd' if os.name == 'nt' else '_tm1_solver.abi3.so'
    path = Path(os.environ.get('TPMSHX_SOLVER_EXTENSION',
        str(ROOT / '.cache/native-deps/build' / f'pilot-{system}-{arch}' / name))).resolve()
    if not path.is_file():
        message = f'native solver qualification library is not built: {path}'
        if os.environ.get('TPMSHX_REQUIRE_NATIVE_DEPS_TESTS') == '1' or 'TPMSHX_SOLVER_EXTENSION' in os.environ:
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
    plane = len(case.grid['dz']) == 1
    if arrangement == 'cross' and plane:
        assert actual.metadata['native']['temperature_algorithm'] == 'quick_fv_cc2d_tminmod_newton_gmres_ilut_v1'
        settings = actual.metadata['effective_settings']
        assert settings['thermal']['iteration_unit'] == 'coupled_field_step'
        for item, report in zip(actual.run_status['passes'], settings['execution']['passes'], strict=True):
            assert 1 <= report['numeric_factorizations'] <= item['iterations']
            assert 0 < report['krylov_iterations'] <= 120 * item['iterations']
    else:
        method = 'shared_fv_cc2d_tminmod_guarded_line_v1' if plane else 'shared_fv_cc3d_tminmod_guarded_line_v1'
        assert actual.metadata['native']['temperature_algorithm'] == method
    assert len(actual.fields) == 15 and actual.run_status['converged']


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


@pytest.mark.parametrize('target', ['dx', 'x_edges', 'eps_A', 'initial_fields', 'A_0', 'D_h',
    'dirB', 'alpha', 'qtol', 'maxit', 'chunk', 'inlet_pressure_fractions', 'mdot_h'])
def test_saved_quick_rejects_boolean_before_numeric_conversion(native_control, target):
    case = prepared('counter', 'const')
    parameters = dict(case.parameters)
    if target in ('dx', 'x_edges'):
        values = case.grid[target].tolist()
        values[0] = False
        case = replace(case, grid={**case.grid, target: values})
    elif target in ('eps_A', 'initial_fields'):
        values = case.design_fields['eps_A'].tolist()
        values[0][0][0] = np.bool_(True)
        if target == 'eps_A':
            case = replace(case, design_fields={**case.design_fields, target: values})
        else:
            parameters[target] = (values,) * 3
    elif target == 'inlet_pressure_fractions':
        parameters[target] = {**parameters[target], 'B': True}
    elif target == 'mdot_h':
        parameters['operating_point'] = {**parameters['operating_point'], target: True}
    elif target in parameters['controls']:
        parameters['controls'] = {**parameters['controls'], target: True}
    else:
        parameters[target] = True
    with pytest.raises(TypeError):
        run_case(replace(case, parameters=parameters), native_control)


def test_module_requires_typed_widths_fields_and_counts(native_control, monkeypatch):
    from tm1.cpp_interface import extensions

    case = prepared('counter', 'const')
    module = extensions.load('solver', native_control.native_library).module
    native = module.run_quick

    def check(*args):
        for index, wrong in ((1, (args[1][0].astype(np.float32), *args[1][1:])),
                             (2, (args[2][0].ravel(), *args[2][1:])), (8, 1.5)):
            with pytest.raises(TypeError):
                native(*args[:index], wrong, *args[index+1:])
        return native(*args)

    monkeypatch.setattr(module, 'run_quick', check)
    assert run_case(case, native_control).run_status['converged']


def test_python_thread_runs_during_native_quick_solve(native_control, monkeypatch):
    from tests.python.native_thread_support import with_python_thread
    from tm1.cpp_interface import extensions

    case = prepared('counter', 'const')
    module = extensions.load('solver', native_control.native_library).module
    solve = module.run_quick
    statuses = []

    def observed(*args):
        def exercise(call):
            run = call(solve, *args[:-2], lambda: False, lambda percent: None)
            assert run.status == 0
            return run

        run = with_python_thread(exercise, attempts=1)
        statuses.append(run.status)
        return run

    monkeypatch.setattr(module, 'run_quick', observed)
    run_case(case, native_control)
    assert statuses == [0]


def test_quick_run_releases_its_python_objects(native_control, monkeypatch):
    import gc
    import weakref
    from tm1.cpp_interface import extensions

    case = prepared('counter', 'const')
    module = extensions.load('solver', native_control.native_library).module
    solve = module.run_quick
    class CyclicWidth(np.ndarray):
        pass

    widths_in_use, references = [], []

    def observed(labels, widths, *args):
        width = widths[0].copy().view(CyclicWidth)

        def cancelled():
            return False

        def progress(percent):
            pass

        references.extend(weakref.ref(obj) for obj in (width, cancelled, progress))
        run = solve(labels, (width, *widths[1:]), *args[:-2], cancelled, progress)
        width.owners = (width, run, cancelled, progress)
        widths_in_use.append(width)
        return run

    monkeypatch.setattr(module, 'run_quick', observed)
    assert run_case(case, native_control).run_status['converged']
    assert len(widths_in_use) == 1 and all(ref() is not None for ref in references)
    widths_in_use.clear()
    gc.collect()
    assert all(ref() is None for ref in references)


def test_pressure_evidence_copies_native_output(native_control, monkeypatch):
    from tm1.cpp_interface import extensions

    case = prepared('counter', 'const')
    module = extensions.load('solver', native_control.native_library).module
    native_run = module.run_quick
    sentinel = ((310123.25, 270456.5, True), (420789.75, 410987.125, False))

    def substitute_pressure(*args):
        run = native_run(*args)
        assert run.status == 0 and tuple(run.pressure) != sentinel
        return SimpleNamespace(status=0, pressure=sentinel, passes=run.passes, ranges=run.ranges,
                               fields=run.fields, algorithm=run.algorithm, report=run.report)

    monkeypatch.setattr(module, 'run_quick', substitute_pressure)
    actual = run_case(case, native_control)
    for side, (inlet, outlet, choked) in zip(('A', 'B'), sentinel):
        assert dict(actual.pressure_evidence[side]) == dict(
            inlet_absolute_Pa=inlet, outlet_absolute_Pa=outlet,
            model='inlet_state_analytic_df', choked=bool(choked))


def test_stage_preserves_saved_grid_types_and_owned_output(native_control, monkeypatch):
    from tm1.preprocess import api
    from tm1.cpp_interface import extensions
    case = prepared('counter', 'const')
    fixed = {key: np.array(value, dtype=np.float32) for key, value in case.design_fields.items()}
    grid = {**case.grid, 'dx': np.array(case.grid['dx'])}
    grid['dx'][:2] += [1e-7, -1e-7]
    grid['x_edges'] = np.concatenate(([0.], np.cumsum(grid['dx'])))
    op = {**case.parameters['operating_point'], 'T_in_h': np.int64(380), 'mdot_h': np.float32(.04)}
    case = replace(case, design_fields=fixed, grid=grid,
                   parameters={**case.parameters, 'operating_point': op})
    module = extensions.load('solver', native_control.native_library).module
    native_run = module.run_quick
    field_snapshots = []
    declarations = []

    def observe(*args):
        np.testing.assert_array_equal(args[1][0], grid['dx'])
        run = native_run(*args)
        assert run.status == 0 and len(run.fields) == 15
        field_snapshots.append({name: data for name, _, _, data in run.fields if data is not None})
        declarations.append({name: (unit, state) for name, unit, state, _ in run.fields})
        return run

    def forbidden(*args, **kwargs):
        pytest.fail('saved Quick Design execution prepared the case again')

    monkeypatch.setattr(api, 'prepare_quick_design', forbidden)
    monkeypatch.setattr(module, 'run_quick', observe)
    actual = run_case(case, native_control)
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
    for result, snapshot, metadata in zip((actual, second), field_snapshots, declarations, strict=True):
        assert set(snapshot) == set(result.fields) - {'K_ss', 'eps'}
        assert {key: (item['unit'], item['state']) for key, item in result.field_metadata.items()} == metadata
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


def test_first_callback_exception_survives_cancellation(native_control):
    case = prepared('counter', 'const')
    first = LookupError('progress callback failed')
    calls = []

    def fail(percent):
        calls.append(percent)
        raise first

    with pytest.raises(LookupError) as caught:
        run_case(case, replace(native_control, progress=fail, cancel_check=lambda: bool(calls)))
    assert caught.value is first and len(calls) == 1


def test_saved_model_precedes_warm_start_validation(native_control, tmp_path):
    case = prepared('counter', 'const')
    path = tmp_path / 'invalid-seed.h5'
    save_case(replace(case, parameters={**case.parameters, 'initial_fields': (1., 2., 3.)}), path)
    case = load_case(path)
    with pytest.raises(ValueError, match='warm start disagrees with prepared grid'):
        run_case(case, native_control)
    bad_model = replace(case, metadata={**case.metadata, 'model': 'invalid'})
    with pytest.raises(ValueError, match='unsupported quick-design physical model'):
        run_case(bad_model, native_control)


def test_failed_range_query_keeps_completed_side(native_control, monkeypatch):
    from tm1.cpp_interface import quick_design as wire
    from tm1.run_control.run_warnings import warning_scope
    from tm1.solvers import quick_design

    case = prepared('counter', 'mean', 'water_air')
    query = wire._ranges
    seen = []

    def missing_second_side(run, index, side):
        seen.append((index, side))
        if side == 1:
            raise RuntimeError('native Quick Design returned no pass ranges')
        return query(run, index, side)

    monkeypatch.setattr(wire, '_ranges', missing_second_side)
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
    original = quick_design._ranges

    def observe(run, index, side):
        values = run.passes[index][3][side]
        samples.append((index, side, values[0], values[6]))
        return original(run, index, side)

    monkeypatch.setattr(quick_design, '_ranges', observe)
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
        # The first cell stays valid, so the check must reach a later warm-start cell.
        seed[1][0, 1, 0] = 500.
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
            'external_warm_start', 'B', (0, 1, 0), 500.)
        assert details['P_abs_Pa'] == p['operating_point']['P_in_c']
        assert details['causes'][0]['code'] == 'fluid.water_state'
        assert details['causes'][0]['message'] and details['causes'][0]['message'] == str(caught.value.__cause__)
        assert loads(dumps(caught.value)).details == details
    for actual, expected in zip(bad.parameters['initial_fields'], saved):
        np.testing.assert_array_equal(actual, expected)
    # A valid external warm start (hot, cold, and mean solid temperatures) converges after the failure.
    # The first thermal pass starts from the external fields, so it must also converge.
    hot, cold = p['operating_point']['T_in_h'], p['operating_point']['T_in_c']
    warm = tuple(np.full(shape, t) for t in (hot, cold, (hot + cold) / 2.))
    status = run_case(replace(case, parameters={**p, 'initial_fields': warm}), native_control).run_status
    assert status['passes'][0]['converged'] and status['converged']


@pytest.mark.parametrize('budget,converged', [(7, True), (1, False)])
def test_budget_exhaustion_is_saved_as_unconverged(native_control, tmp_path, budget, converged):
    case = prepared('cross', 'mean')
    p = case.parameters
    case = replace(case, parameters={**p, 'controls': {**p['controls'], 'maxit': budget, 'chunk': 5}})
    result = run_case(case, native_control)
    assert result.run_status['execution'] == 'completed' and result.run_status['converged'] is converged
    settings = result.metadata['effective_settings']
    assert settings['route'] == 'quick_design'
    assert settings['thermal']['chunk_iterations'] == 1 and settings['thermal']['max_iterations'] == budget
    assert settings['execution']['completed_passes'] == 2 and settings['execution']['stop'] == int(not converged)
    assert settings['thermal']['algorithm'] == result.metadata['native']['temperature_algorithm']
    notices = [r for r in result.metadata['diagnostic_records'] if r['code'] == 'quick.thermal_budget']
    for item in result.run_status['passes']:
        assert item['converged'] is converged and 0 < item['iterations'] <= budget
    if converged:
        assert not notices
    else:
        assert [item['iterations'] for item in result.run_status['passes']] == [1, 1]
        assert len(notices) == 1 and notices[0]['details']['iterations'] == 1

    save_result(result, tmp_path / 'result.h5')
    restored = load_result(tmp_path / 'result.h5')
    assert restored.run_status == result.run_status
    assert restored.metadata['effective_settings'] == settings
    assert restored.metadata['native']['solver_abi'] == 2


def test_water_error_preserves_a_truncated_native_cause():
    from tm1.cpp_interface.quick_design import _quick_error
    from tm1.run_control.diagnostics import QuickDesignWaterFieldError

    failure = SimpleNamespace(phase=0, side=0, index=(0, 0, 0), temperature_K=500., pressure_Pa=2e5,
                              eos_failure=False, cause=b'water state \xe6\xb0')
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
        # The saved-case host checks the empty list before the native model check.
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


@pytest.mark.parametrize('invalid', ['missing', 'relative', 'unknown_mode', 'unknown_3d_mode', 'dimension'])
def test_library_and_capability_errors_are_explicit(native_control, tmp_path, invalid):
    case = prepared()
    control = native_control
    if invalid == 'missing':
        control = replace(control, native_library=str(tmp_path / 'missing'))
        exception, match = FileNotFoundError, 'missing'
    elif invalid == 'relative':
        control = replace(control, native_library='relative.dll')
        exception, match = FileNotFoundError, 'relative.dll'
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
    if event == 'ctypes.dlopen' and args[0] and any(key in Path(args[0]).name.lower() for key in ('tpmshx_', '_tm1_')):
        images.append(Path(args[0]).resolve())
sys.addaudithook(capture)
missing = str(Path(sys.argv[1]).parent / 'absent-image')
with patch.dict(os.environ, {'TPMSHX_PREPARATION_EXTENSION': missing, 'TPMSHX_GEOMETRY_EXTENSION': missing,
                             'TPMSHX_RESULT_EXTENSION': missing}):
    from tm1.file_io.case_io import load_case
    from tm1.run_control.module_ports import RunControl
    from tm1.solvers.api import run_case
    result = run_case(load_case(sys.argv[1]), RunControl(backend='cpp', native_library=sys.argv[3]))
if images:
    raise AssertionError(images)
extensions = [name for name in sys.modules if name.startswith('tm1.cpp_interface._tm1_')]
if extensions != ['tm1.cpp_interface._tm1_solver']:
    raise AssertionError(extensions)
if Path(sys.modules['tm1.cpp_interface._tm1_solver'].__file__).resolve() != Path(sys.argv[3]).resolve():
    raise AssertionError(sys.modules['tm1.cpp_interface._tm1_solver'].__file__)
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


@pytest.mark.parametrize('budget,expected_exit', [(None, 0), (7, 0), (1, 2)])
def test_saved_qd_cpp_cli_solve_postprocess_and_replay(native_control, tmp_path, budget, expected_exit):
    case = prepared('cross', 'mean')
    if budget is not None:
        case = replace(case, parameters={**case.parameters, 'controls': {
            **case.parameters['controls'], 'maxit': budget, 'chunk': 5}})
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
        assert process.returncode == expected_exit, process.stdout + process.stderr
        result = load_result(output)
        assert result.backend_id == 'cpp' and result.run_status == expected.run_status
        assert result.run_status['converged'] is (expected_exit == 0)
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
    from tm1.applications.cli import design as cli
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
    assert cli.main(arguments) == 0 and observed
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


@pytest.mark.parametrize('termination', ['completed', 'host_cancel', 'callback_error'])
def test_route_handler_native_sizing_and_terminal_outcomes(native_control, tmp_path, termination):
    source = tmp_path / 'spec.csv'
    source.write_text(
        'case,hot_fluid,T_in_h_K,P_in_h_kPa,mdot_h,cold_fluid,T_in_c_K,P_in_c_kPa,mdot_c,Q_kW,dPlim_h,dPlim_c\n'
        '1,air,688.23,1088.7,0.2855,water,320,200,0.5,0.03,0.00002,0.05\n')
    # Run the route handler as a job child does, in a fresh process to audit its imports.
    code = '''
from contextlib import ExitStack
import json
import math
import sys
from threading import Event
import time
from unittest.mock import patch

from tm1.applications.protocol.catalog import Catalog
from tm1.applications.records import read_record
from tm1.applications.design import record
from tm1.applications.worker.job_child import RouteContext
from tm1.run_control.module_ports import RunControl
from tm1.solvers import api

source, library, termination, output = sys.argv[1:]
progress, calls, native_results = [], [], []
stop = Event()

def report(percent):
    progress.append(percent)
    # Enter a real native numerical chunk before requesting cancellation or
    # raising an exception from the nanobind progress callback.
    if percent > 0:
        if termination == 'host_cancel':
            stop.set()
        elif termination == 'callback_error':
            raise LookupError('native progress callback failed')

control = RunControl(backend='cpp', native_library=library, progress=report, cancel_check=stop.is_set)
args = dict(cases_file=source, mode='fixed', cell=dict(topology='Diamond', L_cell_mm=8., t_wall_mm=.4),
            nodes=None, arrangement='cross', rho_s_kg_m3=7900., k_s_W_mK=16., prop_model='const',
            height_m=None, refine=False, jobs=None, output_dir=output)
original_run = api.run_case

def traced_run(case, control):
    calls.append(dict(backend=control.backend, library=control.native_library))
    result = original_run(case, control)
    native_results.append(result)
    assert result.backend_id == 'cpp'
    return result

catalog = Catalog()
catalog.validate('quick_design.search', 'args', args)
with patch.object(api, 'run_case', traced_run), ExitStack() as stack:
    started = time.monotonic()
    outcome = catalog.handler('quick_design.search')(args, RouteContext(control, None, None, stack))
    elapsed_s = time.monotonic() - started

assert calls and all(c['backend'] == 'cpp' and c['library'] == library for c in calls)
assert progress and max(progress) > 0
view = read_record(outcome['outputs']['record'])
designs = [record.design(row) for row in view['body']['rows']]
if termination == 'callback_error':
    assert outcome['state'] == 'failed' and designs == []
    assert outcome['error']['details']['type'] == 'LookupError', outcome['error']
    assert outcome['error']['message'] == 'native progress callback failed'
elif termination == 'host_cancel':
    assert outcome['state'] == 'cancelled' and outcome['error'] is None and designs == []
else:
    assert outcome['state'] == 'completed' and outcome['error'] is None
    best, = designs
    assert best.feasible and view['body']['rows'][0]['claims']['screening'] is True
    assert native_results and native_results[-1].run_status['converged']
    assert native_results[-1].metadata['native']['capability'] == 'quick_design_v1'
    assert all(math.isfinite(row['Q_W']) and row['Q_W'] >= 30 for row in best.percase)

forbidden = ('numba', 'tm1.solvers.ltne_', 'tm1.solvers.simple_',
             'tm1.solvers._kernels', 'tm1.solvers.backends.python.quick_design', 'PySide6')
assert not [name for name in sys.modules if name.startswith(forbidden)]
print('QD_ROUTE_RESULT=' + json.dumps(dict(termination=termination, state=outcome['state'],
    native_calls=len(calls), completed_native_calls=len(native_results), progress_count=len(progress),
    rows=len(designs), no_numba=True, elapsed_s=elapsed_s,
    selected_Q_W=[float(row['Q_W']) for row in designs[0].percase] if designs else [])))
'''
    process = subprocess.run([sys.executable, '-c', code, str(source), native_control.native_library,
                              termination, str(tmp_path / 'search')],
                             cwd=ROOT, capture_output=True, text=True,
                             timeout=260 if termination == 'completed' else 60)
    assert process.returncode == 0, process.stdout + process.stderr
    report = next(line.removeprefix('QD_ROUTE_RESULT=') for line in process.stdout.splitlines()
                  if line.startswith('QD_ROUTE_RESULT='))
    report = json.loads(report)
    assert report['termination'] == termination and report['no_numba']
    assert report['native_calls'] > 0
    print('QD_ROUTE_RESULT=' + json.dumps(report, sort_keys=True))
