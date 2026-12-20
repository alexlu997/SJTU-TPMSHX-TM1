"""Public prepared-case handoff to the saved full native 3D stage."""
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest

from tm1.data_types.compute_config import FluidConfig, ZoneInputConfig
from tm1.run_control.module_ports import RunControl
from tm1.run_control.cancellation import CancelledError
from tm1.run_control.run_warnings import warning_scope
from tm1.preprocess.api import prepare_case
from tm1.physical_models.envelope import R_AIR_DEFAULT
from tm1.postprocess.api import evaluate, evaluate_physical_balance
from tm1.solvers.api import run_case as cpp_run
from tests.python.native.test_native_execution import _config
from tests.python.native.test_full_3d import ROOT
from tests.python.native.full_result_audit import physical_gates
from tests.python.native.shared_library import library_path
from tests.python.native.stage_interception import run_stage


@pytest.fixture(scope='module')
def native_path():
    return library_path()


def case(pair='air-air', cap=30):
    cfg=_config(3,True)
    def fluid(name,side):
        return FluidConfig(type=name,u_mps=3. if name=='air' else .2,
            T_in_K=(350. if name=='water' else 500.) if side==0 else 300.,
            P_in_Pa=12e6 if name=='sco2' else (2e6 if name=='water' else 2e5))
    cfg=replace(cfg,fluid_A=fluid(pair.split('-')[0],0),fluid_B=fluid(pair.split('-')[1],1),
                solver=replace(cfg.solver,max_outer_ltne=cap))
    return prepare_case(cfg,case_id='full-native-'+pair)


def saved_case(pair='air-air', *, prepared_values=(), environment=(), directions=None, counts=None, mesh=None,
               lz_m=None, full_z=False, **parameters):
    """Return a prepared 3D case with changed saved parameters, environment and run limits."""
    from tm1.data_types.portable_data import mutable_data
    from tests.python.native.test_full_3d import prepared_case
    base = prepared_case(pair, directions=directions, counts=counts, mesh=mesh, lz_m=lz_m, full_z=full_z)
    values = mutable_data(base.parameters)
    values.update(parameters)
    values['prepared'].update(prepared_values)
    values['_environment'].update(environment)
    return replace(base, parameters=values)


def native_run(saved, *args, **kwargs):
    """Return the raw native capture of one saved-stage run."""
    return run_stage(saved, *args, **kwargs).native


def control(path,**kwargs):
    # Match full 2D fixtures: this loaded library owns one EOS directory.
    return RunControl(backend='cpp',native_library=str(path),native_table_directory=str(ROOT/'.cache/native-deps/tables'),**kwargs)


def compare(actual,expected,path=''):
    if isinstance(expected,Mapping):
        assert actual.keys()==expected.keys(),path
        for key,value in expected.items():compare(actual[key],value,path+'/'+str(key))
    elif isinstance(expected,(tuple,list)):
        assert len(actual)==len(expected),path
        for i,value in enumerate(expected):compare(actual[i],value,path+'/'+str(i))
    elif isinstance(expected,(np.ndarray,float,np.floating)):
        if isinstance(expected,np.ndarray):
            assert np.shape(actual)==expected.shape,path
            if expected.dtype.kind in 'biu':
                np.testing.assert_array_equal(actual,expected,err_msg=path)
                return
        rtol,atol=2e-7,1e-6
        np.testing.assert_allclose(actual,expected,rtol=rtol,atol=atol,equal_nan=True,err_msg=path)
    else:
        assert actual==expected,path


def test_bootstrap_trace_records_recursive_caps_without_changing_legacy_summary(native_path):
    prepared = saved_case('air-air', counts=(26, 26, 26), use_coarse_bootstrap=True, coarse_bootstrap_max_iter=3,
                          max_iter_simple=1, prepared_values=dict(max_outer=1, ltne_max_iter=1))
    actual = native_run(prepared, control(native_path))
    for side, flow in zip('AB', actual['flow']):
        trace = actual['bootstrap_trace'][side]
        assert [row['depth'] for row in trace['levels']] == [1, 2]
        assert [row['coarse_shape'] for row in trace['levels']] == [(13, 13, 13), (6, 6, 6)]
        assert [row['iteration_cap'] for row in trace['levels']] == [3, 200]
        assert trace['actual_levels'] == 2 and trace['started_cap_sum'] == 203
        assert trace['total_charged_iterations'] == sum(row['charged_iterations'] for row in trace['levels']) > 3
        assert flow['bootstrap']['coarse_iters'] == trace['levels'][0]['charged_iterations'] == 3


def test_native_deep_bootstrap_cancel_keeps_partial_trace_without_field_result(native_path):
    prepared = saved_case('air-air', counts=(26, 26, 26), use_coarse_bootstrap=True,
                          coarse_bootstrap_max_iter=7, max_iter_simple=1)
    checkpoints = []

    def cancel():
        checkpoints.append(True)
        # run_case entry, saved-run entry, native entry, deepest SIMPLE entry,
        # first sweep, then cancel before its second sweep. No extra checkpoint is added.
        return len(checkpoints) == 6

    with pytest.raises(CancelledError) as caught:
        cpp_run(prepared, control(native_path, cancel_check=cancel))
    trace = caught.value.coarse_bootstrap_trace['A']
    assert len(checkpoints) == 6
    assert trace['decision'] == 'cancelled'
    assert [row['solve_started'] for row in trace['levels']] == [False, True]
    assert [row['charged_iterations'] for row in trace['levels']] == [0, 1]
    assert [row['stop'] for row in trace['levels']] == ['cancelled', 'cancelled']
    assert trace['actual_levels'] == 1 and trace['started_cap_sum'] == 200
    assert trace['total_charged_iterations'] == 1
    assert caught.value.coarse_bootstrap_trace['B']['actual_levels'] == 0


@pytest.mark.parametrize('enabled', [False, True])
def test_public_bootstrap_trace_roundtrip_and_old_diagnostics_remain_readable(native_path, tmp_path, enabled):
    from tm1.file_io.result_io import load_result, save_result
    prepared = case('air-air', 2)
    prepared = replace(prepared, parameters=dict(prepared.parameters, use_coarse_bootstrap=enabled,
                                                 coarse_bootstrap_max_iter=7))
    actual = cpp_run(prepared, control(native_path))
    trace = actual.metadata['diagnostics']['coarse_bootstrap_trace']
    for value in trace.values():
        assert value['decision'] == ('coarse-too-small' if enabled else 'disabled')
        assert value['actual_levels'] == value['started_cap_sum'] == value['total_charged_iterations'] == 0
    path = tmp_path / 'result.h5'
    save_result(actual, path)
    compare(load_result(path).metadata['diagnostics']['coarse_bootstrap_trace'], trace)
    # Old saved diagnostics have no new key and remain readable unchanged.
    diagnostics = dict(actual.metadata['diagnostics'])
    del diagnostics['coarse_bootstrap_trace']
    old = replace(actual, metadata=dict(actual.metadata, diagnostics=diagnostics))
    old_path = tmp_path / 'old-result.h5'
    save_result(old, old_path)
    restored = load_result(old_path)
    assert 'coarse_bootstrap_trace' not in restored.metadata['diagnostics']
    compare(restored.fields, old.fields)
    compare(restored.run_status, old.run_status)


def test_full3d_library_missing_binding_has_explicit_capability_error(native_path, monkeypatch):
    from types import SimpleNamespace
    from tm1.cpp_interface import full_3d_stage
    prepared = case(cap=2)
    monkeypatch.setattr(full_3d_stage.extensions, 'load', lambda *args: SimpleNamespace(module=SimpleNamespace()))
    progress = []
    with pytest.raises(ValueError, match='native solver lacks Run3D'):
        cpp_run(prepared, control(native_path, progress=progress.append))
    assert not progress


def run_observed(prepared, native_path):
    stage = run_stage(prepared, control(native_path))
    return stage.result, stage


def check_portable(actual, stage, prepared):
    """Compare the published result with the raw native capture of the same run."""
    raw, arrays = stage.native, stage.arrays
    assert actual.backend_id == 'cpp' and actual.case_id == prepared.case_id
    compare(actual.grid, prepared.grid, 'grid')
    compare(actual.metadata['parameters'], prepared.parameters, 'parameters')
    compare(actual.metadata['design_fields'], prepared.design_fields, 'design')
    assert actual.run_status == dict(execution='completed', converged=raw['converged'], outer_index=raw['outer_index'])
    for name, value in zip(('Ta', 'Tb', 'Ts'), arrays['temperature']):
        np.testing.assert_array_equal(actual.fields[name], value)
        assert actual.field_metadata[name]['unit'] == 'K'
    from tests.python.native.result_reference.shared_math import pressure_face_values
    drops = []
    for side, name in enumerate('AB'):
        flow, real = raw['flow'][side], arrays['flow'][side]
        np.testing.assert_array_equal(actual.fields['P_thermal_'+name], arrays['thermal_pressure'][side])
        np.testing.assert_array_equal(actual.fields['P_report_'+name], real['pressure_real'])
        np.testing.assert_array_equal(actual.fields['h_v'+name], arrays['hv'][side])
        for key, value in zip(('uc', 'vc', 'wc'), real['velocity_real']):
            np.testing.assert_array_equal(actual.fields[key+name], value)
            assert actual.field_metadata[key+name]['unit'] == 'm/s'
        for kind in ('mass', 'face_velocity'):
            compare(actual.boundary_fluxes[kind+'_'+name], raw[kind][side], kind)
        inlet, outlet = pressure_face_values(flow['pressure'], flow['widths'][1])
        area = flow['widths'][0][:,None]*flow['widths'][2][None,:]
        drops.append(np.average(inlet, weights=area*flow['inlet_opening'])
            - np.average(outlet, weights=area*flow['outlet_opening']))
        detail = actual.metadata['diagnostics']['convergence_detail']['simple_'+name]
        for key in ('final_res_mom', 'final_res_mass_local', 'final_res_mass_global', 'outlet_backflow_frac'):
            assert detail[key] == flow['last'][key]
    from tests.python.native.enthalpy_fv_audit import sou_advection
    duties, masses, outlets = [], [], []
    for index, side in enumerate('AB'):
        if raw['mode'] == 'model_h':
            ledger = raw['model_h']['_native_model_h'][side]
            compare(actual.boundary_fluxes['model_h'][side], ledger, 'heat faces')
            duties.append(-sum(float(np.sum(face)) for face in ledger.values()))
        else:
            state = raw['true_h']['_native_state']
            duties.append(sou_advection(state['h_'+side], state['h_in_'+side], raw['mass'][index],
                tuple(prepared.grid['d'+axis] for axis in 'xyz'))[1])
        mass = raw['mass'][index]
        masses.append(sum(float(np.maximum(-sign*np.take(face,end,axis=axis),0.).sum())
            for axis,face in enumerate(mass) for end,sign in ((0,-1),(-1,1))))
        direction = prepared.parameters['fluid_'+side+'_cfg']['dir']
        axis, end, sign = direction//2, (-1 if direction%2==0 else 0), (1 if direction%2==0 else -1)
        weights = np.maximum(sign*np.take(mass[axis],end,axis=axis),0.)
        outlets.append(np.average(np.take(arrays['temperature'][index],end,axis=axis),weights=weights))
    metrics = evaluate(actual).metrics
    expected = dict(Q=abs(duties[0]), Q_A=duties[0], Q_B=duties[1],
        dP_A=drops[0], dP_B=drops[1], T_out_A=outlets[0], T_out_B=outlets[1],
        mass_flow_A=masses[0], mass_flow_B=masses[1],
        energy_imbalance_rel=abs(sum(duties))/max(*(abs(x) for x in duties),1e-30))
    for key,value in expected.items():
        assert metrics[key].status == 'available', key
        compare(metrics[key].value, value, key)
    audit = evaluate_physical_balance(actual)['energy']
    assert audit['status'] == 'available' and abs(audit['telescoping_error']) < 1e-6


@pytest.mark.parametrize('pair',['air-air','air-water','water-air','air-sco2','sco2-water'])
def test_public_case_fields_native_ledgers_and_postprocess(native_path, pair):
    prepared = case(pair)
    actual, raw = run_observed(prepared, native_path)
    check_portable(actual, raw, prepared)
    physical_gates(actual)
    samples = actual.metadata['property_sampling']
    for label, fluid in zip('AB', pair.split('-')):
        hv = [r for r in samples if r['side'] == label and r['stage'] == 'thermal_hv' and r['quantity'] == 'conductivity']
        assert len(hv) == 1 and hv[0]['outer_index'] == actual.run_status['outer_index']
        assert hv[0]['pressure'] == ('current_flow' if fluid == 'air' else 'inlet')
        assert hv[0]['temperature'] == 'previous_thermal_or_seed'
        assert hv[0]['operation'] == 'local_evaluation'
    assert actual.metadata['input_resolution']['source'] == 'CaseData.parameters'
    assert actual.metadata['execution_record']['property_sampling']['version'] == 'full_sampling_v1'


def test_public_sou_strict_v3_reports_executed_final_and_outer_settings(native_path):
    cfg = _config(3, True)
    cfg = replace(cfg, solver=replace(cfg.solver, max_outer_ltne=2,
        enthalpy_algorithm='temperature_sou', ltne_enthalpy_outer=1000,
        ltne_enthalpy_nsweep=25, ltne_enthalpy_omega=.6, ltne_enthalpy_tol=1e-6,
        ltne_enthalpy_coupled_energy_tol=1e-5, ltne_enthalpy_equation_energy_tol=1e-5))
    prepared = prepare_case(cfg, case_id='sou-strict-full3d')
    actual = cpp_run(prepared, control(native_path))
    diagnostics = actual.metadata['diagnostics']
    assert actual.backend_id == 'cpp' and actual.backend_version == 'full_3d_v5'
    assert actual.metadata['thermal_mode'] == 'conservative_energy'
    assert diagnostics['native_full_3d']['entry_version'] == 5
    history = diagnostics['_ltne_info']
    assert len(history) == 2
    expected = dict(update_tol=1e-6, coupled_energy_tol=1e-5, equation_energy_tol=1e-5,
        max_iterations=1000, sweeps=25, omega=.6, energy_algorithm='temperature_sou',
        require_enthalpy_update_on_temperature=False,
        effective_settings_source='native_completed_thermal_call', driver_abi=5)
    for balance in [diagnostics['true_h_balance'], *(row['true_h_balance'] for row in history)]:
        settings = balance['effective_settings']
        assert {key: settings[key] for key in expected} == expected
        assert settings['temperature_update_tol_K'] == 1e-8
        assert balance['converged'] and balance['exit_reason'] == 'converged'
        assert np.isfinite(balance['residual']) and balance['residual'] < 1e-6
        for key in ('coupled_energy_balance', 'equation_energy_balance'):
            assert np.isfinite(balance[key]['ratio']) and balance[key]['ratio'] <= 1e-5
        assert max(balance['enthalpy_clip_counts']['total']) == 0


def test_capped_public_keeps_distinct_pressure_states(native_path):
    prepared = case('air-sco2', 2)
    actual, raw = run_observed(prepared, native_path)
    check_portable(actual, raw, prepared)
    assert not actual.run_status['converged']
    balance = actual.metadata['diagnostics']['true_h_balance']
    assert balance['post_after_last_thermal']
    assert np.max(np.abs(actual.fields['P_report_A']-actual.fields['P_thermal_A'])) > 1e-5
    for side, name in enumerate('AB'):
        assert balance['P_'+name+'_offset_Pa'] == raw.native['outer'][-1]['pressure_reference'][side]
        compare(balance['P_'+name+'_range_Pa'], raw.native['outer'][-1]['pressure_range'][side])


def test_pre_cancelled_case_skips_preparation_and_library_load(tmp_path):
    prepared = case()
    with patch('tm1.solvers.full_3d.validate_saved_case',
               side_effect=AssertionError('cancelled case prepared for execution')), \
            patch('tm1.cpp_interface.full_3d_stage.StageDriver',
                  side_effect=AssertionError('cancelled case loaded a library')):
        with pytest.raises(CancelledError):
            cpp_run(prepared, control(tmp_path/'missing.dll', cancel_check=lambda: True))


@pytest.mark.parametrize('during',[False,True])
def test_native_cancellation_never_returns_a_field_result(native_path,during):
    calls=[]
    def cancel():
        calls.append(1)
        return len(calls)>= (100 if during else 1)
    with pytest.raises(CancelledError):cpp_run(case(),control(native_path,cancel_check=cancel))


def tracked_release(monkeypatch, native_path):
    """Record each closed saved 3D run handle after verifying it rejects subsequent access."""
    from tm1.cpp_interface import full_3d_stage
    module = full_3d_stage.StageDriver(native_path).module
    close, released = module.Run3D.close, []

    def tracked(run):
        close(run)
        with pytest.raises(ValueError, match='closed'):
            _ = run.phase
        released.append(None)

    monkeypatch.setattr(module.Run3D, 'close', tracked)
    return released


def test_interrupt_after_native_return_releases_owner(native_path, monkeypatch):
    from tm1.cpp_interface import full_3d_stage
    released = tracked_release(monkeypatch, native_path)
    require_completed = full_3d_stage._require_completed

    def interrupted(capture, operation):
        require_completed(capture, operation)
        raise KeyboardInterrupt('native-return')
    monkeypatch.setattr(full_3d_stage, '_require_completed', interrupted)
    with pytest.raises(KeyboardInterrupt, match='native-return'):
        cpp_run(case(cap=2), control(native_path))
    assert released == [None]


def test_outer_and_progress_callback_exception_propagates(native_path):
    def fail(*_):raise RuntimeError('user callback sentinel')
    with pytest.raises(RuntimeError,match='user callback sentinel'):
        cpp_run(case(),control(native_path,outer_iteration=fail))


def test_owned_fields_survive_subsequent_and_parallel_calls(native_path):
    prepared=case();first=cpp_run(prepared,control(native_path));ta=first.fields['Ta'].copy()
    with ThreadPoolExecutor(2) as pool:
        results=list(pool.map(lambda _:cpp_run(prepared,control(native_path)),range(2)))
    np.testing.assert_array_equal(first.fields['Ta'],ta)
    for r in results:compare(r.fields,first.fields)


@pytest.mark.parametrize('dimension', [2, 3])
@pytest.mark.parametrize('failure', ['cancel', 'callback'])
@pytest.mark.parametrize('solid_dtype', [np.float64, np.float32])
def test_native_call_borrows_case_arrays_and_recovers(native_path, monkeypatch, dimension, failure, solid_dtype):
    from tm1.cpp_interface import full_2d_stage, full_3d_stage
    from tests.python.native.test_full_2d import configuration

    config = configuration(outer=2) if dimension == 2 else _config(3, True)
    config = replace(config, fluid_A=replace(config.fluid_A, T_in_K=300.),
                     fluid_B=replace(config.fluid_B, type='water', T_in_K=300., P_in_Pa=2e5))
    if dimension == 2:
        config.zones = ZoneInputConfig(enabled=True, axis='continuous', config={
            'x_decision': [6.8, 7., 7.1, 7.2, .5, .52, .55, .58],
            'n_ctrl_x': 2, 'n_ctrl_y': 2, 'symmetric_y': False,
            'spline_order': 1, 'L_bounds': [4., 8.], 't_bounds': [.3, .6]})
    prepared = prepare_case(config, case_id='borrowed-native-input')
    solid_key = 'K_ss_arr' if dimension == 2 else 'K_ss'
    prepared = replace(prepared, design_fields={**prepared.design_fields,
        solid_key: prepared.design_fields[solid_key].astype(solid_dtype)})
    before = {key: value.copy() for key, value in prepared.design_fields.items()
              if isinstance(value, np.ndarray)}
    copied = replace(prepared, design_fields={**prepared.design_fields, **before})
    reference = cpp_run(copied, control(native_path))
    entered = []

    table = control(native_path).native_table_directory
    if dimension == 2:
        driver = full_2d_stage.StageDriver(native_path, table_directory=table)
        monkeypatch.setattr(full_2d_stage, 'StageDriver', lambda *args, **kwargs: driver)
        create = driver.run_type
        def observe_plane(saved, *args):
            values = {**saved['design'], 'K_ffA_arr': saved['conductivity'][0], 'K_ffB_arr': saved['conductivity'][1]}
            for key in ('K_ffA_arr', 'K_ffB_arr', 'K_ss_arr', 'eps_arr'):
                source = prepared.design_fields[key]
                assert np.shares_memory(source, values[key]) == (source.dtype == np.float64)
                np.testing.assert_array_equal(values[key], source)
            entered.append(True)
            return create(saved, *args)
        monkeypatch.setattr(driver, 'run_type', observe_plane)
    else:
        driver = full_3d_stage.StageDriver(native_path, table_directory=table)
        monkeypatch.setattr(full_3d_stage, 'StageDriver', lambda *args, **kwargs: driver)
        create = driver.run_type
        def observe_volume(saved, *args):
            fields = saved['fields']
            assert fields['area_density'].size == fields['hydraulic_diameter'].size == 1
            for axis, width in zip('xyz', saved['widths']):
                assert np.shares_memory(width, prepared.grid['d'+axis])
            for key, field in (
                    ('eps_arr', 'epsilon'), ('eps_A', 'epsilon_a'), ('eps_B', 'epsilon_b'),
                    ('K_m2', 'permeability'), ('cF_per_m', 'forchheimer'),
                    ('K_ss', 'solid_conductivity'), ('L_field_m', 'cell_length')):
                source = prepared.design_fields[key]
                assert np.shares_memory(source, fields[field]) == (source.dtype == np.float64)
                np.testing.assert_array_equal(fields[field], source)
            entered.append(True)
            return create(saved, *args)
        monkeypatch.setattr(driver, 'run_type', observe_volume)

    def fail(*_):
        raise RuntimeError('borrow callback sentinel')

    options = {'cancel_check': lambda: bool(entered)} if failure == 'cancel' else {'outer_iteration': fail}
    with pytest.raises(CancelledError if failure == 'cancel' else RuntimeError,
                       match='cancelled' if failure == 'cancel' else 'borrow callback sentinel'):
        cpp_run(prepared, control(native_path, **options))
    assert entered
    result = cpp_run(prepared, control(native_path))
    compare(result.fields, reference.fields)
    compare(result.run_status, reference.run_status)
    for key, expected in before.items():
        np.testing.assert_array_equal(prepared.design_fields[key], expected)
        assert not prepared.design_fields[key].flags.writeable


@pytest.mark.parametrize('pair',['air-air','air-sco2','sco2-water'])
def test_opt_in_audit_exports_final_capped_state_and_nu_observations(native_path, pair):
    prepared = case(pair, 2)
    prepared = replace(prepared, parameters=dict(prepared.parameters, _emit_audit=True))
    actual, stage = run_observed(prepared, native_path)
    check_portable(actual, stage, prepared)
    raw = stage.native
    diagnostics = actual.metadata['diagnostics']
    compare(diagnostics['sco2_nu_observations'], raw['nu_observations'])
    compare(diagnostics['envelope_reasons'], raw['envelope_reasons'])
    for side, name in enumerate('AB'):
        face = diagnostics['_audit_s'+name+'_face']
        for target, source in (('u','u'), ('v','v'), ('w','w'), ('rho','density'), ('eps','epsilon'),
                               ('inlet_frac','inlet_opening'), ('outlet_frac','outlet_opening')):
            np.testing.assert_array_equal(face[target], raw['flow'][side][source])
        for axis, width in zip('xyz', raw['flow'][side]['widths']):
            np.testing.assert_array_equal(face['d'+axis], width)
        assert diagnostics['_audit_m_dot_'+name+'_simple'] == raw['inlet_mass'][side]
        assert diagnostics['_audit_cp_'+name] == raw['inlet_cp'][side]
    assert diagnostics['_audit_m_dot_B_phys_in'] == raw['physical_mass_in'][1]
    assert diagnostics['_audit_m_dot_B_phys_out'] == raw['physical_mass_out'][1]


@pytest.mark.parametrize('design_mode',['grid','continuous','continuous_xyz','asymmetric'])
def test_prepared_spatial_and_asymmetric_geometry(native_path,design_mode):
    cfg=_config(3,True)
    cfg=replace(cfg,fluid_A=replace(cfg.fluid_A,type='air'),fluid_B=replace(cfg.fluid_B,type='air',u_mps=2.,P_in_Pa=2e5))
    if design_mode=='grid':
        cells=[dict(x0=0.,x1=.5,y0=0.,y1=1.,L=6.,t=.4),dict(x0=.5,x1=1.,y0=0.,y1=1.,L=8.,t=.6)]
        cfg=replace(cfg,zones=ZoneInputConfig(enabled=True,axis='grid',grid={'cells':cells}))
    elif design_mode in ('continuous','continuous_xyz'):
        xyz=design_mode=='continuous_xyz'
        coords=np.meshgrid(*([np.linspace(0.,1.,3)]*(3 if xyz else 2)),indexing='ij')
        field=sum((i+1)*v for i,v in enumerate(coords))
        values={'x_decision':np.r_[(6.+.2*field).ravel(),(.4+.02*field).ravel()].tolist(),
            'n_ctrl_x':3,'n_ctrl_y':3,'symmetric_y':False,'spline_order':2,'L_bounds':[4.,8.],'t_bounds':[.3,.6]}
        if xyz:values['n_ctrl_z']=3
        cfg=replace(cfg,zones=ZoneInputConfig(enabled=True,axis='continuous',config=values))
    else:
        cfg=replace(cfg,geometry=replace(cfg.geometry,delta_levelset=.05))
    prepared=prepare_case(cfg,case_id='native-'+design_mode)
    actual, raw = run_observed(prepared, native_path)
    check_portable(actual, raw, prepared)
    physical_gates(actual)
    if design_mode == 'asymmetric':
        assert actual.metadata['native']['algorithm'] == 'model_h_tface_sou_sou_strict_newton_gmres_ilut_v1'


@pytest.mark.parametrize('pair,offset', [('water-water', 0.), ('air-air', .05),
                                        ('water-air', .05), ('air-water', .05)])
def test_two_sided_integral_defaults_keep_physics_and_saved_evidence(native_path, tmp_path, pair, offset):
    from tm1.file_io.result_io import load_result, save_result
    cfg = _config(3, True)
    fluids = [replace(getattr(cfg, 'fluid_'+side), type=fluid,
                      u_mps=3. if fluid == 'air' else .2,
                      T_in_K=(350. if fluid == 'water' else 500.) if side == 'A' else 300.,
                      P_in_Pa=2e5 if fluid == 'air' else 2e6)
              for side, fluid in zip('AB', pair.split('-'))]
    cfg = replace(cfg, fluid_A=fluids[0], fluid_B=fluids[1],
                  geometry=replace(cfg.geometry, delta_levelset=offset))
    prepared = prepare_case(cfg, case_id='integral-'+pair)
    actual = cpp_run(prepared, control(native_path))
    physical_gates(actual)
    record = actual.metadata['execution_record']
    assert record['numerics']['thermal_mode'] == 'model_h'
    assert record['numerics']['algorithm'] == 'model_h_tface_sou_sou_strict_newton_gmres_ilut_v1'
    for side, fluid in zip('AB', pair.split('-')):
        selected = record['sides'][side]
        assert selected['fluid'] == fluid and selected['solved']
        assert selected['energy']['relation'] == 'integral_cp_T'
        assert selected['energy']['property_provider'] == 'model_resource'
    for call in record['numerics']['model_h_iterations']['records']:
        assert call['settings']['iteration_unit'] == 'coupled_field_step'
        assert 'acceleration' not in call['settings'] and 'chunk_iterations' not in call['settings']
    ledger = actual.boundary_fluxes['energy']
    assert ledger['physical_boundary_complete']
    assert all(np.isfinite(value).all() for value in ledger['residual'].values())
    save_result(actual, tmp_path/'result.h5')
    restored = load_result(tmp_path/'result.h5')
    for name in ('fields', 'field_metadata', 'boundary_fluxes', 'pressure_evidence', 'run_status', 'metadata'):
        _exact_resume_values(getattr(restored, name), getattr(actual, name), name)


@pytest.mark.parametrize('pair',['air-air','air-water','water-air','air-sco2','sco2-water'])
def test_runtime_range_evidence_preserves_original_sources_and_denominators(native_path, pair):
    from tm1.cpp_interface.solver_library import stage_capture
    from tm1.solvers.full_3d import run_case as adapter_run
    from tests.python.native.test_cpp_full_2d_capture import check_range_records
    records, captured = {}, []
    original = stage_capture.stage_closures
    def observed(*args):
        rows, warnings, last = original(*args)
        captured.append((rows, last))
        return rows, warnings, last
    with warning_scope(records), patch.object(stage_capture, 'stage_closures', observed):
        result = adapter_run(case(pair, 2), control(native_path))
    (rows, last), = captured
    check_range_records(records, rows)
    compare(result.metadata['_last_closure_ranges'], last)
    for row in last:
        assert row['size'] == int(np.prod(row['shape']))
        for kind in ('minimum', 'maximum'):
            if row[kind] is not None:
                assert len(row[kind][1]) == len(row['shape'])
                assert all(0 <= index < size for index,size in zip(row[kind][1],row['shape']))


@pytest.mark.parametrize('converged', [False, True])
def test_public_saved_case_cli_replay_and_postprocess_without_python_kernels(
        native_path, tmp_path, converged):
    from tm1.data_types.compute_config import ComputeConfig
    from tm1.file_io.case_io import save_case
    from tm1.file_io.result_io import load_result
    prepared = (prepare_case(ComputeConfig.from_json(str(ROOT/'examples/three_module/air_3d.json')),
                            case_id='full3d-cpp-replay') if converged else case('air-sco2', 2))
    case_path, result_path = tmp_path/'case.h5', tmp_path/'result.h5'
    save_case(prepared, case_path)
    code = '''
import sys
from tm1.file_io.result_io import load_result
from tm1.file_io.metrics_io import load_metrics
from tm1.postprocess.api import evaluate, evaluate_physical_balance
from tm1.applications.cli.stages import main
converged = sys.argv[5] == 'True'
status = main(['solve', sys.argv[1], sys.argv[2], '--backend', 'cpp',
    '--native-library', sys.argv[3], '--native-table-directory', sys.argv[4]])
assert status == (0 if converged else 2), status
result = load_result(sys.argv[2])
assert result.backend_id == 'cpp' and result.grid['dimension'] == 3
assert result.run_status['execution'] == 'completed'
assert result.run_status['converged'] == converged
assert evaluate(result).metrics['Q'].status == 'available'
assert main(['postprocess', sys.argv[2], sys.argv[2]+'.json']) == 0
assert load_metrics(sys.argv[2]+'.json').metrics == evaluate(result).metrics
assert sys.argv[3] not in str(result.metadata) and sys.argv[4] not in str(result.metadata)
forbidden = ('numba', 'tm1.solvers.ltne_', 'tm1.solvers.simple_',
    'tm1.solvers._kernels', 'tm1.solvers.backends.python.three_d.runtime')
assert not [name for name in sys.modules if name.startswith(forbidden)]
'''
    process = subprocess.run([sys.executable, '-c', code, str(case_path), str(result_path),
        str(native_path), str(tmp_path/'tables'), str(converged)], cwd=ROOT,
        capture_output=True, text=True, timeout=90)
    assert process.returncode == 0, process.stdout+process.stderr
    restored = load_result(result_path)
    assert restored.backend_id == 'cpp' and restored.run_status['converged'] == converged
    if not converged:
        assert restored.metadata['diagnostics']['true_h_balance']['post_after_last_thermal']
        assert np.max(np.abs(restored.fields['P_report_A']-restored.fields['P_thermal_A'])) > 1e-5


@pytest.mark.parametrize('relative', [False, True])
def test_public_full3d_missing_library_never_falls_back(tmp_path, relative):
    selected = control('missing.dll' if relative else tmp_path/'missing.dll')
    with pytest.raises(FileNotFoundError, match='missing'):
        cpp_run(case(), selected)


@pytest.mark.parametrize('pair,route,audit', [
    ('air-air', 'model_h', False), ('air-water', 'model_h', False),
    ('water-air', 'model_h', False), ('air-sco2', 'temperature_sou', False),
    ('sco2-water', 'temperature_sou', False), ('air-air', 'model_h', True),
    ('air-sco2', 'temperature_sou', True), ('sco2-water', 'temperature_sou', True),
    ('air-air', 'temperature_cc', False), ('air-air', 'temperature_staggered', False),
])
def test_application_capture_owns_shared_aliases_and_keeps_full_evidence(
        native_path, tmp_path, pair, route, audit):
    from tm1.file_io.result_io import load_result, save_result
    prepared = case(pair, 2)
    parameters = dict(prepared.parameters, max_iter_simple=1, _emit_audit=audit, ltne_enthalpy_outer=2,
                      ltne_enthalpy_nsweep=1, prepared=dict(prepared.parameters['prepared'], max_outer=1, ltne_max_iter=1))
    parameters['_environment'] = dict(parameters.get('_environment', {}), TPMSHX_P_IN_SHOOT='0', TPMSHX_VAR_RHOCP=None)
    if route in ('temperature_cc', 'temperature_staggered'):
        parameters.update(variable_rho_cp=False, conservative_ltne=False, force_cc_ltne=route.endswith('_cc'))
    elif route in ('temperature_sou'):
        parameters['enthalpy_algorithm'] = route
    prepared = replace(prepared, parameters=parameters)
    stage = run_stage(prepared, control(native_path))
    raw, result = stage.native, stage.result
    # The application capture detaches only the arrays that the result and its audit need.
    assert 'rho_cp' not in raw and 'conductivity' not in raw and 'inlet_capacity' not in raw
    for actual in raw['flow']:
        assert 'd_u' not in actual and 'face_velocity_real' not in actual and 'local_mass' not in actual
        assert ('u' in actual) is audit
    for name, value in zip(('Ta', 'Tb', 'Ts'), stage.arrays['temperature']):
        np.testing.assert_array_equal(result.fields[name], value)
    aliases = [(result.fields[key], result.fields[key + '_display']) for key in ('Ta', 'Tb', 'Ts')]
    aliases += [(result.fields['P_report_' + side], result.fields['P_f' + side + '_display']) for side in 'AB']
    true_h = result.boundary_fluxes['true_h']
    if true_h is not None:
        aliases += [pair for side in 'AB' for pair in zip(
            result.boundary_fluxes['mass_' + side], true_h['mass_flux_' + side])]
    for left, right in aliases:
        assert left is not right and np.shares_memory(left, right)
        assert not left.flags.writeable and not right.flags.writeable
        with pytest.raises(ValueError):
            left.setflags(write=True)
        shape, dtype = right.shape, right.dtype
        left.shape = (left.size,)
        left.dtype = np.uint8
        assert right.shape == shape and right.dtype == dtype
        left.dtype, left.shape = dtype, shape
    path = tmp_path / 'shared-result.h5'
    save_result(result, path)
    loaded = load_result(path)
    for key in ('fields', 'boundary_fluxes', 'run_status'):
        compare(getattr(loaded, key), getattr(result, key), key)


@pytest.mark.parametrize('failure', ['detach', 'query'])
def test_application_failure_releases_native_owner(native_path, monkeypatch, failure):
    from tm1.cpp_interface import full_3d_stage
    released = tracked_release(monkeypatch, native_path)

    def fail(*args, **kwargs):
        raise RuntimeError('capture failure')

    monkeypatch.setattr(full_3d_stage, 'copy_result' if failure == 'detach' else '_require_completed', fail)
    prepared = saved_case('air-air', counts=(4, 4, 4), max_iter_simple=1,
                          prepared_values=dict(max_outer=1, ltne_max_iter=1))
    with pytest.raises(RuntimeError, match='capture failure'):
        cpp_run(prepared, control(native_path))
    assert released == [None]


@pytest.mark.parametrize('dimension,real_co2', [(2, False), (3, False), (2, True), (3, True)])
def test_public_applicability_keeps_original_inlet_and_last_local_sources(native_path, tmp_path, dimension, real_co2):
    from tm1.data_types.portable_data import mutable_data
    from tm1.file_io.result_io import save_result, load_result
    from tm1.postprocess.api import evaluate_applicability
    from tm1.solvers.api import run_case
    from tests.python.native.test_full_2d import configuration
    from tests.python.native.test_cpp_full_2d_capture import check_model_range_bounds
    prepared = (prepare_case(configuration(outer=2), case_id='ranges-2d')
                if dimension == 2 else case('air-air', 2))
    if real_co2:
        from tests.python.preprocess.test_co2_model import co2_config
        config = co2_config(1 if dimension == 2 else 3)
        prepared = prepare_case(replace(config, solver=replace(config.solver, max_outer_ltne=2)), case_id='co2-ranges')
    summaries = []
    for backend in ('cpp',):
        result = run_case(prepared, control(native_path))
        summary = evaluate_applicability(result)
        assert summary['missing'] == []
        assert summary['status'] in ('within_limits', 'outside_limits')
        assert '_last_closure_ranges' not in result.metadata
        for group in ('inlet', 'final'):
            for row in result.metadata['applicability_evidence'][group]:
                check_model_range_bounds(row['source'], row['bounds'])
        for side in 'AB':
            assert any(row['side'] == side and row['source'][0] == 'nu_raw'
                       and row['captured'] for row in summary['checks']['final'])
        if real_co2:
            assert any(row['source'] == ('nu_pr', 'co2', 'Gyroid')
                       for row in summary['checks']['final'])
        path = save_result(result, tmp_path / (backend + '.h5'))
        assert mutable_data(evaluate_applicability(load_result(path))) == mutable_data(summary)
        summaries.append(summary)
    assert {row['source'][1] for row in summaries[0]['checks']['inlet']
            if row['source'][0] == 'geometry'} == {'L_field_m', 't_field_m'}


@pytest.mark.parametrize('seeded', [False, True])
def test_first_thermal_sampling_distinguishes_inlet_and_seed(native_path, seeded):
    prepared = case('sco2-water', 2)
    prepared = replace(prepared, parameters=dict(prepared.parameters, T_s_init=350. if seeded else None,
                       prepared=dict(prepared.parameters['prepared'], max_outer=1)))
    native = native_run(prepared, control(native_path))
    rows = native['property_sampling']
    sample = next(row for row in rows if row['side'] == 'A' and row['stage'] == 'thermal_hv'
                  and row['quantity'] == 'conductivity')
    assert sample['outer_index'] == 0
    assert sample['temperature'] == ('previous_thermal_or_seed' if seeded else 'inlet')
    assert sample['operation'] == ('local_evaluation' if seeded else 'scalar_evaluation')
    assert any(row['stage'] == 'thermal_prepare' for row in rows)
    assert not any(row['stage'] == 'thermal_warmup' for row in rows)
    post = [row for row in rows if row['stage'] == 'flow_post']
    assert post and all(row['temperature'] == 'current_thermal_return' for row in post)


@pytest.mark.parametrize('directions', [(4, 1), (5, 0)])
@pytest.mark.parametrize('local_pressure', [False, True])
def test_outer_transport_keeps_changed_temperature_and_pressure(native_path, directions, local_pressure):
    from tm1.physical_models.fluid_props import get
    stages = []
    for outer in (1, 2):
        prepared = saved_case('sco2-water', directions=directions, counts=(3, 4, 5), _emit_audit=True,
                              prepared_values=dict(max_outer=outer),
                              environment=dict(TPMSHX_SCO2_COMPRESSIBLE='1' if local_pressure else '0'))
        stages.append(run_stage(prepared, control(native_path, cpu_threads=1)))
    previous, current = stages
    cfg = prepared.parameters
    assert len(current.native['outer']) == 2 and current.native['post_after_last_thermal']
    for side, label in enumerate('AB'):
        temperature = current.arrays['temperature'][side]
        assert np.max(np.abs(temperature - previous.arrays['temperature'][side])) > 1e-5
        model = get(cfg['fluid_type_' + label])
        pressure = cfg['P_in' + label]
        old = previous.arrays['flow'][side]
        sampled_pressure = old['pressure_real'] if side == 0 and local_pressure else pressure
        density = .6 * model.rho(temperature, sampled_pressure) + .4 * old['density_real']
        np.testing.assert_allclose(current.arrays['flow'][side]['density_real'], density, rtol=2e-12, atol=1e-10)
        conductivity = np.asarray(prepared.design_fields['eps_' + label]) * model.k(temperature, pressure)
        np.testing.assert_allclose(current.native['final_conductivity'][side], conductivity, rtol=2e-12, atol=1e-12)
        capacity = (density if side == 0 else model.rho(temperature, pressure)) * model.cp(temperature, pressure)
        np.testing.assert_allclose(current.native['final_rho_cp'][side], capacity, rtol=2e-12, atol=1e-8)


@pytest.mark.parametrize('pair', ['air-air', 'water-air'])
def test_inactive_native_side_has_no_flow_or_exchange_sampling(native_path, pair):
    prepared = saved_case(pair, fluid_B_cfg=None, prepared_values=dict(max_outer=1))
    stage = run_stage(prepared, control(native_path))
    result = stage.native
    assert result['flow'][1] is None
    np.testing.assert_array_equal(stage.arrays['temperature'][1], prepared.parameters['T_inB'])
    energy = next(row for row in result['property_sampling'] if row['quantity'] == 'energy_relation')
    assert energy['temperature'] == 'inlet' and energy['operation'] == 'frozen_capacity_temperature'
    assert not [row for row in result['property_sampling']
                if row['side'] == 'B' and row['stage'] in ('thermal_hv', 'flow', 'flow_post')]


@pytest.mark.parametrize('nz,conservative,force_cc', [
    (1, False, True), (2, False, True), (2, False, False), (2, True, False)])
def test_retired_single_sco2_rejected_before_numerical_work(native_path, nz, conservative, force_cc):
    prepared = saved_case('sco2-water', counts=(3, 4, nz), directions=(0, 3),
                          conservative_ltne=conservative, force_cc_ltne=force_cc, fluid_B_cfg=None)
    entered = []
    with pytest.raises(ValueError, match='single-A sCO2 execution is retired'):
        cpp_run(prepared, control(native_path, outer_iteration=lambda *args: entered.append(args)))
    assert not entered


@pytest.mark.parametrize('pair', ['air-air', 'water-air'])
def test_public_model_h_controls_retain_native_calls_and_startup_budget(native_path, tmp_path, pair):
    from tm1.file_io.case_io import load_case, save_case
    from tm1.file_io.result_io import load_result, save_result
    prepared = case(pair, 2)
    prepared = replace(prepared, parameters={**prepared.parameters,
        'model_h_max_iterations': 1, 'model_h_temperature_tol_K': 1e-5, 'model_h_q_relative_tol': 1e-8})
    save_case(prepared, tmp_path/'case.h5')
    result = cpp_run(load_case(tmp_path/'case.h5'), control(native_path))
    records = result.metadata['model_h_iterations']['records']
    assert records and all(row['stage'] == 'outer_thermal' for row in records)
    assert all(row['settings']['iteration_unit'] == 'coupled_field_step'
               and row['settings']['max_iterations'] == 1
               and 'chunk_iterations' not in row['settings']
               and 'acceleration' not in row['settings'] for row in records)
    assert all(row['settings']['temperature_update_tolerance_K'] == 1e-5
               and row['settings']['q_relative_tolerance'] == 1e-8 for row in records)
    assert result.metadata['execution_record']['numerics']['effective_settings'] == records[-1]['settings']
    assert not result.run_status['converged']
    for row in result.metadata['diagnostics']['_ltne_info']:
        if 'coupling_startup' in row:
            assert row['coupling_startup']['iteration_budget'] == 1
            assert row['coupling_startup']['total_iterations'] <= 1
    save_result(result, tmp_path/'result.h5')
    assert load_result(tmp_path/'result.h5').metadata['model_h_iterations'] == result.metadata['model_h_iterations']


def test_eos_route_rejects_model_h_override_before_native_work(native_path):
    prepared = case('air-sco2', 2)
    prepared = replace(prepared, parameters={**prepared.parameters, 'model_h_temperature_tol_K': 1e-5})
    callbacks = []
    with pytest.raises(ValueError, match=r'model-h iteration controls require an integral h\(T\) route'):
        cpp_run(prepared, control(native_path, progress=lambda *args: callbacks.append(args)))
    assert not callbacks


@pytest.mark.parametrize('nz', [1, 4])
def test_integral_temperature_delegate_receives_model_h_controls(native_path, nz):
    prepared = saved_case('air-air', directions=(0, 3), counts=(4, 4, nz),
                          conservative_ltne=False, force_cc_ltne=True, model_h_max_iterations=17,
                          model_h_temperature_tol_K=1e-5, model_h_q_relative_tol=1e-8,
                          prepared_values=dict(max_outer=2))
    stage = run_stage(prepared, control(native_path))
    calls = stage.native['model_h_iterations']['records']
    assert len(calls) == 2
    for row in calls:
        assert row['settings']['iteration_unit'] == 'coupled_field_step'
        assert row['settings']['max_iterations'] == 17
        assert row['settings']['temperature_update_tolerance_K'] == 1e-5
        assert row['settings']['q_relative_tolerance'] == 1e-8
        assert 'chunk_iterations' not in row['settings']
        assert 'acceleration' not in row['settings']
        assert row['linear_steps'] and row['factorizations'] >= 1
    main = dict(stage.result.metadata['effective_settings']['thermal']['main'])
    assert 'relaxation' not in main
    assert {key: main[key] for key in calls[-1]['settings']} == calls[-1]['settings']
    assert main['total_krylov_steps'] == calls[-1]['total_krylov_steps']
    assert main['factorizations'] == calls[-1]['factorizations']
    assert [dict(x) for x in main['linear_steps']] == calls[-1]['linear_steps']


def test_nz1_delegate_physical_thickness_scaling_and_coupled_telemetry(native_path):
    """Verify Nz=1 coupled 2D delegate divides mass by Lz and scales returned powers and ledger by Lz."""
    c_thin = saved_case('air-air', directions=(0, 3), counts=(4, 4, 1),
                        lz_m=0.04, full_z=True, prepared_values=dict(max_outer=2))
    c_thick = saved_case('air-air', directions=(0, 3), counts=(4, 4, 1),
                         lz_m=0.08, full_z=True, prepared_values=dict(max_outer=2))
    s_thin = run_stage(c_thin, control(native_path))
    s_thick = run_stage(c_thick, control(native_path))
    for stage in (s_thin, s_thick):
        assert stage.native['native_metadata']['algorithm'] == 'model_h_tface_sou_fou_strict_newton_gmres_ilut_v1'
        calls = stage.native['model_h_iterations']['records']
        assert calls and all(row['settings']['iteration_unit'] == 'coupled_field_step' for row in calls)
        assert all(row['settings']['total_iteration_budget'] == 100 for row in calls)
        assert all('chunk_iterations' not in row['settings'] for row in calls)
        main = stage.result.metadata['effective_settings']['thermal']['main']
        assert main['total_krylov_steps'] == calls[-1]['total_krylov_steps']
        assert main['factorizations'] == calls[-1]['factorizations']
        for side in (0, 1):
            # Active z-boundary mass faces must stay zero on Nz=1.
            assert np.all(stage.native['mass'][side][2] == 0.)
    # Identical 2D planar problem with 2x physical thickness must yield matching temperatures and 2x duties/ledger
    # within 3D SIMPLE flow stopping tolerance.
    np.testing.assert_allclose(s_thick.result.fields['Ta'], s_thin.result.fields['Ta'], rtol=1e-6, atol=5e-4)
    np.testing.assert_allclose(s_thick.result.fields['Tb'], s_thin.result.fields['Tb'], rtol=1e-6, atol=5e-4)
    np.testing.assert_allclose(s_thick.result.fields['Ts'], s_thin.result.fields['Ts'], rtol=1e-6, atol=5e-4)
    m_thin, m_thick = evaluate(s_thin.result).metrics, evaluate(s_thick.result).metrics
    np.testing.assert_allclose(m_thick['Q_A'].value, 2. * m_thin['Q_A'].value, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(m_thick['Q_B'].value, 2. * m_thin['Q_B'].value, rtol=1e-5, atol=1e-6)
    e_thin = evaluate_physical_balance(s_thin.result)['energy']
    e_thick = evaluate_physical_balance(s_thick.result)['energy']
    for energy in (e_thin, e_thick):
        assert energy['status'] == 'available' and energy['physical_boundary_complete']
        assert energy['relative_external_imbalance'] < 1e-12
        for phase in ('A', 'B', 'solid'):
            assert energy['phases'][phase]['advective_out']['z-'] == 0.
            assert energy['phases'][phase]['advective_out']['z+'] == 0.
            assert energy['phases'][phase]['diffusive_out']['z-'] == 0.
            assert energy['phases'][phase]['diffusive_out']['z+'] == 0.
    for phase in ('A', 'B'):
        np.testing.assert_allclose(
            e_thick['phases'][phase]['advective_out_sum'],
            2. * e_thin['phases'][phase]['advective_out_sum'], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(
            e_thick['phases'][phase]['diffusive_out_sum'],
            2. * e_thin['phases'][phase]['diffusive_out_sum'], rtol=1e-5, atol=1e-6)


class _PauseCheckpoint(Exception):
    pass


def _exact_resume_values(actual, expected, path=''):
    if isinstance(expected, Mapping):
        assert actual.keys() == expected.keys(), path
        for key, value in expected.items():
            if key not in ('build_seconds', 'solve_seconds'):
                _exact_resume_values(actual[key], value, path+'/'+str(key))
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected), path
        for index, value in enumerate(expected):
            _exact_resume_values(actual[index], value, path+'/'+str(index))
    elif isinstance(expected, (np.ndarray, float, np.floating)):
        np.testing.assert_array_equal(actual, expected, err_msg=path)
    else:
        assert actual == expected, path


@pytest.mark.parametrize('phase,raises', [(7, False), (9, False), (10, True)])
def test_concurrent_checkpoint_matches_public_step(native_path, phase, raises):
    from contextlib import closing

    from tests.python.native_stage_support import volume_arguments, volume_state_equal

    prepared = case('water-air', cap=2)
    calls = []

    def cancelled():
        calls.append('cancel')
        return False

    module, args = volume_arguments(prepared, control(native_path, cpu_threads=2, cancel_check=cancelled))
    with closing(module.Run3D(*args)) as serial, closing(module.Run3D(*args)) as paired:
        calls.clear()
        probes = 0
        while serial.advance() not in (3, 4, 5):
            probes += 1
            if serial.phase == phase:
                expected = serial.snapshot()
                if expected['state.flow_iteration.value.iterations'][0] == 3:
                    break
        else:
            pytest.fail(f'No third fine step in phase {phase}')
        expected_polls = len(calls)
        calls.clear()
        observed = 0

        def due():
            nonlocal observed
            observed += 1
            if raises and observed == probes:
                raise _PauseCheckpoint('B predicate failed')
            return observed == probes

        if raises:
            with pytest.raises(_PauseCheckpoint, match='B predicate failed'):
                paired.drive(due)
        else:
            assert paired.drive(due) == -1
        assert observed == probes and len(calls) == expected_polls
        assert paired.phase == phase
        volume_state_equal(paired.snapshot(), expected)
        assert paired.advance() == serial.advance()
        volume_state_equal(paired.snapshot(), serial.snapshot())
        if phase == 9:
            while serial.phase == 9:
                assert paired.advance() == serial.advance()
            volume_state_equal(paired.snapshot(), serial.snapshot())
        assert paired.drive((lambda: False) if phase == 9 else None) == 0
        assert serial.drive(None) == 0
        _exact_resume_values(paired.take_result(True), serial.take_result(True))


def _post_a_state(module, args):
    from contextlib import closing

    with closing(module.Run3D(*args)) as original:
        while original.phase != 9:
            assert original.advance() not in (3, 4, 5)
        return original.snapshot()


@pytest.mark.parametrize("action", ["save", "cancel", "finish"])
def test_post_flow_property_error_follows_a_boundary(native_path, action):
    from contextlib import closing
    from tests.python.native_stage_support import volume_arguments, volume_state_equal

    prepared = saved_case("air-sco2", counts=(6, 5, 4), max_iter_simple=12,
                          prepared_values={"max_outer": 2, "ltne_max_iter": 5})
    module, args = volume_arguments(prepared, control(native_path, cpu_threads=2))
    state = _post_a_state(module, args)

    # A's active flow is valid. B's next thermal property request is below the EOS range.
    state["state.temperature.1"][0] = 1.
    observations = []
    for paired in (False, True):
        polls = 0
        probes = 0

        def cancelled():
            nonlocal polls
            polls += 1
            return action == "cancel" and polls == 3

        def due():
            nonlocal probes
            probes += 1
            return action == "save" and probes == 2

        module, args = volume_arguments(prepared, control(native_path, cpu_threads=2, cancel_check=cancelled))
        args[-1] = state
        with closing(module.Run3D(*args)) as run:
            if action == "save":
                if paired:
                    assert run.drive(due) == -1
                else:
                    assert run.advance() == 9
                    assert run.advance() == 9
                assert run.phase == 9
                frozen = run.snapshot()
                if observations:
                    volume_state_equal(frozen, observations[0][0])
                assert run.advance() == 9
            else:
                frozen = None

            if action == "cancel":
                if paired:
                    assert run.drive(due) == -2
                else:
                    while run.advance() != 4:
                        assert run.phase == 9
                outcome = run.take_result(True)
            else:
                with pytest.raises(module.VolumeError) as failure:
                    if paired:
                        run.drive(lambda: False)
                    else:
                        while run.advance() == 9:
                            pass
                outcome = failure.value.args
                assert run.phase == 5
            observations.append((frozen, polls, outcome))
    assert observations[1][1] == observations[0][1]
    _exact_resume_values(observations[1][2], observations[0][2])


def test_zero_step_b_preserves_the_serial_boundary(native_path):
    from contextlib import closing
    from tests.python.native_stage_support import volume_arguments

    prepared = saved_case("water-air", counts=(6, 5, 4), max_iter_simple=12,
                          prepared_values={"max_outer": 2, "ltne_max_iter": 5})
    module, args = volume_arguments(prepared, control(native_path, cpu_threads=2))
    state = _post_a_state(module, args)
    # Both pressure inputs are finite. Their sum overflows the next ideal-gas density.
    largest = np.finfo(np.float64).max
    state["state.result.flow.1.pressure"][0] = largest
    state["state.result.flow.1.pressure_reference"][0] = largest
    args[-1] = state
    with closing(module.Run3D(*args)) as serial, closing(module.Run3D(*args)) as paired:
        count = 0
        while serial.phase == 9:
            serial.advance()
            count += 1
        assert serial.phase == 10 and count > 1
        probes = iter(range(1, count + 1))
        assert paired.drive(lambda: next(probes) == count) == -1
        assert paired.phase == 10
        for run in (serial, paired):
            with pytest.raises(module.VolumeError, match="SIMPLE has no active save boundary"):
                run.snapshot()
        assert paired.advance() == serial.advance()


# Each pair and each cut occurs once. The pairs do not change the cut logic.
@pytest.mark.parametrize('pair, cut', [('air-air', 0), ('water-air', 1), ('sco2-water', 3)])
def test_native_checkpoint_hdf5_round_trip(native_path, tmp_path, pair, cut):
    from tm1.data_types.solver_checkpoint import SolverCheckpoint
    from tm1.file_io.case_io import save_case
    from tm1.file_io.solver_checkpoint_io import (
        save_solver_checkpoint, load_solver_checkpoint, load_checkpoint_case)
    from tm1.solvers.full_3d import run_case
    prepared_case = case(pair, cap=3)
    case_path = save_case(prepared_case, tmp_path/'case.h5')
    saved_path = tmp_path/'checkpoint.h5'
    expected = run_case(prepared_case, control(native_path))
    def save_at_boundary(state):
        if int(state['state.phase'][0]) in (1, 2) and int(state['state.result.outer.size'][0]) == cut:
            saved = SolverCheckpoint(str(case_path), prepared_case.case_id, prepared_case.model_refs, state)
            save_solver_checkpoint(saved, saved_path)
            state['state.temperature.0'][0] = -1.
            assert saved.native_state['state.temperature.0'][0] > 0.
            raise _PauseCheckpoint
    with pytest.raises(_PauseCheckpoint):
        run_case(prepared_case, control(native_path), checkpoint=save_at_boundary)
    saved = load_solver_checkpoint(saved_path)
    assert saved.native_state['control.simple.gas_constant'][0] == R_AIR_DEFAULT
    actual = run_case(load_checkpoint_case(saved), control(native_path), resume_state=saved.native_state)
    for key in ('grid', 'fields', 'boundary_fluxes', 'pressure_evidence', 'run_status', 'field_metadata'):
        _exact_resume_values(getattr(actual, key), getattr(expected, key), key)
    assert actual.metadata['continuation']['completed_outer_steps'] == cut
    _exact_resume_values({k: v for k, v in actual.metadata.items() if k != 'continuation'}, expected.metadata)


@pytest.mark.parametrize('damage', ['build', 'format', 'input', 'control', 'type', 'size', 'unknown', 'missing',
                                     'thermal', 'geometry', 'phase', 'nonfinite',
                                     'premature_finish', 'different_exit', 'thermal_mode'])
def test_native_checkpoint_rejects_damaged_fields(native_path, damage):
    from tm1.solvers.full_3d import run_case
    prepared = case(cap=3)
    saved = {}
    def pause(state):
        if int(state['state.phase'][0]) in (1, 2) and int(state['state.result.outer.size'][0]) == (0 if damage == 'premature_finish' else 1):
            saved.update(state)
            raise _PauseCheckpoint
    with pytest.raises(_PauseCheckpoint):
        run_case(prepared, control(native_path), checkpoint=pause)
    if damage == 'build':
        saved['build'] = 'another-build'
    elif damage == 'format':
        saved['format'][0] += 1
    elif damage == 'input':
        saved['input.a.inlet_velocity'][0] *= 1.01
    elif damage == 'control':
        saved['control.max_outer'][0] += 1
    elif damage == 'type':
        saved['state.temperature.0'] = saved['state.temperature.0'].astype(np.float32)
    elif damage == 'size':
        saved['state.temperature.0'] = saved['state.temperature.0'][:-1].copy()
    elif damage == 'unknown':
        saved['unknown'] = np.zeros(1)
    elif damage == 'thermal':
        saved['state.result.thermal.temperature.0'] = np.empty(0)
    elif damage == 'geometry':
        saved['state.result.flow.0.epsilon'][0] *= .99
    elif damage == 'phase':
        saved['state.phase'][0] = 0
    elif damage == 'premature_finish':
        saved['state.phase'][0] = 2
        saved['state.result.outer_ok'][0] = 1
    elif damage == 'different_exit':
        saved['state.result.stop'][0] = 2
    elif damage == 'thermal_mode':
        saved['state.result.thermal.mode'][0] = 2
    elif damage == 'nonfinite':
        saved['state.temperature.0'][0] = np.nan
    else:
        del saved['state.temperature.0']
    with pytest.raises((ValueError, TypeError), match='state|continuation'):
        run_case(prepared, control(native_path), resume_state=saved)


_CHECKPOINT_CHILD = r'''
import os
from pathlib import Path
import sys
from tm1.run_control.module_ports import RunControl
from tm1.data_types.solver_checkpoint import SolverCheckpoint
from tm1.file_io.case_io import load_case
from tm1.file_io.result_io import save_result
from tm1.file_io.solver_checkpoint_io import (
    load_solver_checkpoint, save_solver_checkpoint, load_checkpoint_case)
from tm1.solvers.full_3d import run_case
mode, case_path, saved_path, result_path, library, tables = sys.argv[1:]
control = RunControl(backend='cpp', native_library=library, native_table_directory=tables)
if mode == 'interrupt':
    case = load_case(case_path)
    def stop(state):
        if int(state['state.phase'][0]) in (1, 2) and int(state['state.result.outer.size'][0]) == 1:
            save_solver_checkpoint(SolverCheckpoint(case_path, case.case_id, case.model_refs, state), saved_path)
            os._exit(23)
    run_case(case, control, checkpoint=stop)
    raise RuntimeError('checkpoint boundary was not reached')
saved = load_solver_checkpoint(saved_path)
result = run_case(load_checkpoint_case(saved), control, resume_state=saved.native_state)
save_result(result, result_path)
'''


@pytest.mark.parametrize('pair,overrides', [('air-air', {}), ('sco2-water', {}),
    ('water-air', dict(model_h_max_iterations=17, model_h_temperature_tol_K=1e-5, model_h_q_relative_tol=1e-8))])
def test_native_checkpoint_continues_after_process_exit(native_path, tmp_path, pair, overrides):
    from tm1.file_io.case_io import save_case
    from tm1.file_io.result_io import load_result
    from tm1.file_io.solver_checkpoint_io import load_solver_checkpoint
    from tm1.solvers.full_3d import run_case
    prepared_case = case(pair, cap=3)
    prepared_case = replace(prepared_case, parameters={**prepared_case.parameters, **overrides})
    case_path = save_case(prepared_case, tmp_path/'case.h5')
    saved_path, result_path = tmp_path/'checkpoint.h5', tmp_path/'result.h5'
    arguments = [str(case_path), str(saved_path), str(result_path), str(native_path),
                 control(native_path).native_table_directory]
    stopped = subprocess.run([sys.executable, '-c', _CHECKPOINT_CHILD, 'interrupt', *arguments],
                             cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert stopped.returncode == 23, stopped.stderr
    assert not result_path.exists()
    saved = load_solver_checkpoint(saved_path)
    assert saved.native_state['state.result.outer.size'][0] == 1
    finished = subprocess.run([sys.executable, '-c', _CHECKPOINT_CHILD, 'resume', *arguments],
                              cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert finished.returncode == 0, finished.stderr
    actual = load_result(result_path)
    expected = run_case(prepared_case, control(native_path))
    for key in ('grid', 'fields', 'boundary_fluxes', 'pressure_evidence', 'run_status', 'field_metadata'):
        _exact_resume_values(getattr(actual, key), getattr(expected, key), key)
    _exact_resume_values({k: v for k, v in actual.metadata.items() if k != 'continuation'}, expected.metadata)
    actual_metrics, expected_metrics = evaluate(actual), evaluate(expected)
    for key, metric in expected_metrics.metrics.items():
        assert actual_metrics.metrics[key].status == metric.status
        _exact_resume_values(actual_metrics.metrics[key].value, metric.value, key)


def test_checkpoint_write_failure_keeps_previous_file(native_path, tmp_path, monkeypatch):
    from tm1.data_types.solver_checkpoint import SolverCheckpoint
    from tm1.file_io import hdf5_data
    from tm1.file_io.solver_checkpoint_io import save_solver_checkpoint, load_solver_checkpoint
    from tm1.solvers.full_3d import run_case
    prepared_case = case(cap=3)
    saved_path = tmp_path/'checkpoint.h5'
    states = []
    def pause(state):
        states.append(SolverCheckpoint(str(tmp_path/'case.h5'), prepared_case.case_id, prepared_case.model_refs, state))
        raise _PauseCheckpoint
    with pytest.raises(_PauseCheckpoint):
        run_case(prepared_case, control(native_path), checkpoint=pause)
    original = states[0]
    save_solver_checkpoint(original, saved_path)
    def failed_replace(*_):
        raise OSError('injected checkpoint publication failure')
    monkeypatch.setattr(hdf5_data.os, 'replace', failed_replace)
    with pytest.raises(OSError, match='publication failure'):
        save_solver_checkpoint(original, saved_path)
    restored = load_solver_checkpoint(saved_path)
    _exact_resume_values(restored.native_state, original.native_state)
    assert list(tmp_path.glob('*.tmp')) == []


def test_checkpoint_process_kill_before_publish_keeps_previous_file(native_path, tmp_path):
    import time
    from tm1.file_io.case_io import save_case
    from tm1.file_io.solver_checkpoint_io import load_solver_checkpoint
    prepared_case = case(cap=3)
    case_path = save_case(prepared_case, tmp_path/'case.h5')
    saved_path = tmp_path/'checkpoint.h5'
    arguments = [str(case_path), str(saved_path), str(tmp_path/'result.h5'), str(native_path),
                 control(native_path).native_table_directory]
    stopped = subprocess.run([sys.executable, '-c', _CHECKPOINT_CHILD, 'interrupt', *arguments],
                             cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert stopped.returncode == 23, stopped.stderr
    previous = load_solver_checkpoint(saved_path)
    ready = tmp_path/'before-publish'
    child = r'''
from pathlib import Path
import sys
import time
from tm1.file_io import hdf5_data
from tm1.file_io.solver_checkpoint_io import load_solver_checkpoint, save_solver_checkpoint
path, ready = map(Path, sys.argv[1:])
previous = load_solver_checkpoint(path)
def before_publish(*_):
    ready.write_text('temporary HDF5 file is closed')
    time.sleep(30)
    raise RuntimeError('parent did not interrupt publication')
hdf5_data.os.replace = before_publish
save_solver_checkpoint(previous, path)
'''
    process = subprocess.Popen([sys.executable, '-c', child, str(saved_path), str(ready)],
                               cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 15
        while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(.02)
        assert ready.exists(), 'child did not reach the checkpoint publication boundary'
        process.kill()
        process.communicate(timeout=10)
        assert process.returncode != 0
        _exact_resume_values(load_solver_checkpoint(saved_path).native_state, previous.native_state)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=10)


# Each energy route and each cut occurs once.
@pytest.mark.parametrize('route, cut', [
    ('temperature_sou', 1), ('single_cc', 0), ('single_staggered', 'final'),
    ('conservative_staggered', 1), ('nz1_cc', 'final')])
def test_checkpoint_covers_energy_routes(native_path, route, cut):
    pair = 'sco2-water' if route.startswith('temperature') else 'air-air'
    options = {}
    if route.startswith('single'):
        options = dict(fluid_B_cfg=None, conservative_ltne=False, force_cc_ltne=route.endswith('_cc'))
    elif route in ('conservative_staggered', 'nz1_cc'):
        options = dict(variable_rho_cp=False, conservative_ltne=route == 'conservative_staggered',
                       force_cc_ltne=route == 'nz1_cc')
    else:
        options['enthalpy_algorithm'] = route
    prepared = saved_case(pair, counts=(4, 4, 1) if route == 'nz1_cc' else None,
                          directions=(0, 3) if route == 'nz1_cc' else None,
                          prepared_values=dict(max_outer=3), **options)
    expected = native_run(prepared, control(native_path))
    if cut == 'final':
        cut = len(expected['outer'])
    saved = {}
    def pause(state):
        if int(state['state.phase'][0]) in (1, 2) and int(state['state.result.outer.size'][0]) == cut:
            saved.update(state)
            raise _PauseCheckpoint
    with pytest.raises(_PauseCheckpoint):
        native_run(prepared, control(native_path), checkpoint=pause)
    actual = native_run(prepared, control(native_path), resume_state=saved)
    assert actual.pop('continuation')['completed_outer_steps'] == cut
    _exact_resume_values(actual, expected)


def test_checkpoint_cancel_keeps_last_complete_boundary(native_path):
    from tm1.solvers.full_3d import run_case
    prepared_case = case(cap=3)
    saved = []
    cancel = False
    def checkpoint(state):
        nonlocal cancel
        if int(state['state.phase'][0]) not in (1, 2):
            return
        saved.append(state)
        cancel = int(state['state.result.outer.size'][0]) == 1
    with pytest.raises(CancelledError):
        run_case(prepared_case, control(native_path, cancel_check=lambda: cancel), checkpoint=checkpoint)
    assert [int(s['state.result.outer.size'][0]) for s in saved] == [0, 1]
    actual = run_case(prepared_case, control(native_path), resume_state=saved[-1])
    expected = run_case(prepared_case, control(native_path))
    _exact_resume_values(actual.fields, expected.fields)
    _exact_resume_values(actual.run_status, expected.run_status)


def test_checkpoint_callback_error_keeps_original_exception(native_path):
    from tm1.solvers.full_3d import run_case
    original = OSError('checkpoint storage is unavailable')
    def failed_write(_):
        raise original
    with pytest.raises(OSError) as caught:
        run_case(case(cap=3), control(native_path), checkpoint=failed_write)
    assert caught.value is original


@pytest.mark.parametrize('counts', [(10, 8, 6), (14, 14, 14)])
def test_full_checkpoint_keeps_active_pressure_hierarchies(native_path, counts):
    prepared = saved_case('air-air', counts=counts, max_iter_simple=3,
                          prepared_values=dict(max_outer=2, ltne_max_iter=10))
    expected = native_run(prepared, control(native_path))
    saved = {}
    def pause(state):
        if int(state['state.phase'][0]) in (1, 2) and int(state['state.result.outer.size'][0]) == 1:
            saved.update(state)
            raise _PauseCheckpoint
    with pytest.raises(_PauseCheckpoint):
        native_run(prepared, control(native_path), checkpoint=pause)
    for side in (0, 1):
        assert saved[f'state.simple.{side}.value.pressure.construction.present'][0] == 1
    actual = native_run(prepared, control(native_path), resume_state=saved)
    actual.pop('continuation')
    _exact_resume_values(actual, expected)


@pytest.mark.parametrize('name,value', [('model_h_max_iterations', 18),
    ('model_h_temperature_tol_K', 1e-4), ('model_h_q_relative_tol', 1e-7)])
def test_checkpoint_rejects_changed_model_h_controls_before_flow(native_path, name, value):
    from tm1.solvers.full_3d import run_case
    controls = dict(model_h_max_iterations=17, model_h_temperature_tol_K=1e-5, model_h_q_relative_tol=1e-8)
    prepared = case('water-air', cap=3)
    prepared = replace(prepared, parameters=dict(prepared.parameters, **controls))
    saved = {}
    def pause(state):
        if int(state['state.phase'][0]) in (1, 2) and int(state['state.result.outer.size'][0]) == 1:
            saved.update(state)
            raise _PauseCheckpoint
    with pytest.raises(_PauseCheckpoint):
        run_case(prepared, control(native_path), checkpoint=pause)
    assert saved['control.model_h_iterations.max_iterations'][0] == 17
    assert saved['state.result.outer.0.model_h_iterations.0.total_iteration_budget'][0] == 17
    changed = replace(prepared, parameters=dict(prepared.parameters, **{name: value}))
    progress = []
    with pytest.raises(ValueError, match='model_h_iterations|thermal_iterations'):
        run_case(changed, control(native_path, residual=lambda *args: progress.append(args)), resume_state=saved)
    assert not progress


@pytest.mark.parametrize('relaxation', [None, .35])
def test_prepared_velocity_relaxation_is_executed_and_saved(native_path, tmp_path, relaxation):
    from tm1.data_types.portable_data import mutable_data
    from tm1.file_io.result_io import load_result, save_result
    prepared = case(cap=2)
    parameters = mutable_data(prepared.parameters)
    parameters['simple_velocity_relaxation'] = relaxation
    snapshot = mutable_data(prepared.config_snapshot)
    snapshot['solver']['simple_velocity_relaxation'] = .9
    prepared = replace(prepared, parameters=parameters, config_snapshot=snapshot)
    actual = cpp_run(prepared, control(native_path))
    expected = .5 if relaxation is None else relaxation
    assert actual.metadata['simple_velocity_relaxation'] == expected
    assert actual.metadata['execution_record']['numerics']['simple_velocity_relaxation'] == expected
    path = tmp_path / 'result.h5'
    save_result(actual, path)
    assert load_result(path).metadata['execution_record'] == actual.metadata['execution_record']


def test_checkpoint_rejects_changed_velocity_relaxation(native_path):
    from tm1.solvers.full_3d import run_case
    prepared = case(cap=3)
    prepared = replace(prepared, parameters=dict(prepared.parameters, simple_velocity_relaxation=.35))
    saved = {}
    def pause(state):
        if int(state['state.phase'][0]) in (1, 2) and int(state['state.result.outer.size'][0]) == 1:
            saved.update(state)
            raise _PauseCheckpoint
    with pytest.raises(_PauseCheckpoint):
        run_case(prepared, control(native_path), checkpoint=pause)
    changed = replace(prepared, parameters=dict(prepared.parameters, simple_velocity_relaxation=.4))
    entered = []
    with pytest.raises(ValueError, match='state|continuation'):
        run_case(changed, control(native_path, outer_iteration=lambda *args: entered.append(args)),
                 resume_state=saved)
    assert not entered


def _inner_prepared(route):
    """Return the saved case of one inner-checkpoint thermal route."""
    eos = route in ('true_h', 'true_h_cc', 'temperature_sou')
    pair = 'sco2-water' if eos else 'water-water' if route == 'strict_water' else 'air-air'
    options = dict(max_iter_simple=40)
    counts = (3, 4, 1) if route == 'nz1_cc' else (3, 4, 2)
    if route in ('model_h_accelerated', 'strict_water'):
        options['port_wall_refine'] = True
    elif route in ('temperature_cc', 'nz1_cc'):
        options.update(variable_rho_cp=False, conservative_ltne=False, force_cc_ltne=True)
    elif route in ('staggered', 'staggered_conservative', 'staggered_rb'):
        options.update(variable_rho_cp=False, conservative_ltne=route != 'staggered', force_cc_ltne=False)
        if route == 'staggered_rb':
            # The native stage selects red-black energy above 30000 cells.
            counts = (32, 32, 30)
    elif route.startswith('single'):
        options.update(fluid_B_cfg=None, conservative_ltne=False, force_cc_ltne=True)
    if eos:
        options.update(ltne_enthalpy_outer=12, ltne_enthalpy_nsweep=3)
    if route.startswith('temperature_') and eos:
        options['enthalpy_algorithm'] = route
    if route == 'true_h_cc':
        options['conservative_ltne'] = False
    return saved_case(pair, counts=counts, directions=(0, 3) if route == 'nz1_cc' else None,
                      prepared_values=dict(max_outer=2, ltne_max_iter=800), **options)


def _inner_position(state):
    prefix = 'state.thermal.value.'
    for owner in ('model_h_2d', 'model_h_3d', 'staggered', 'enthalpy'):
        if state[prefix+owner+'.present'][0]:
            path = prefix+owner+'.value.'
            result = path+('iteration.' if owner == 'staggered' else '')+'result.'
            position = int(state[result+'iterations'][0])
            return owner, position
    raise AssertionError('active thermal state has no owner')


# Each route occurs once. The model-h, staggered and enthalpy owners each pause before and after an update.
@pytest.mark.parametrize('route, after_update', [
    ('model_h', False), ('model_h_accelerated', True), ('strict_water', True),
    ('temperature_cc', False), ('nz1_cc', True), ('single_cc', False),
    ('staggered', False), ('staggered_conservative', True), ('staggered_rb', False),
    ('true_h', False), ('true_h_cc', True), ('temperature_sou', False)])
def test_inner_thermal_checkpoint_keeps_complete_result(native_path, route, after_update):
    prepared = _inner_prepared(route)
    expected = native_run(prepared, control(native_path))
    saved = {}
    def pause(state):
        if state['state.phase'][0] != 8:
            return
        owner, position = _inner_position(state)
        if route in ('true_h', 'true_h_cc', 'temperature_sou') and owner != 'enthalpy':
            return
        if bool(position) != after_update:
            return
        saved.update(state)
        raise _PauseCheckpoint
    with pytest.raises(_PauseCheckpoint):
        native_run(prepared, control(native_path), checkpoint=pause)
    assert saved['format'][0] == 2
    owner, position = _inner_position(saved)
    assert bool(position) == after_update
    actual = native_run(prepared, control(native_path), resume_state=saved)
    actual.pop('continuation')
    _exact_resume_values(actual, expected)


# The native stage never selects red-black energy for true h; test_full_3d checks that kernel option.
@pytest.mark.parametrize('nz,conservative', [(1, False), (2, False), (2, True)])
@pytest.mark.parametrize('cut_outer', [0, 1])
def test_true_h_preparation_hands_unchanged_fields_to_eos_checkpoint(native_path, nz, conservative, cut_outer):
    prepared = saved_case('sco2-water', counts=(3, 4, nz), directions=(0, 3),
                          max_iter_simple=40, conservative_ltne=conservative, force_cc_ltne=True,
                          ltne_enthalpy_outer=12, ltne_enthalpy_nsweep=3,
                          prepared_values=dict(max_outer=2, ltne_max_iter=800))
    expected = native_run(prepared, control(native_path))
    saved = {}
    def pause(state):
        if state['state.phase'][0] != 8:
            return
        assert _inner_position(state)[0] == 'enthalpy'
        if (state['state.thermal.value.record.outer_index'][0] == cut_outer
                and _inner_position(state)[1] == 0):
            saved.update(state)
            raise _PauseCheckpoint
    with pytest.raises(_PauseCheckpoint):
        native_run(prepared, control(native_path), checkpoint=pause)
    assert saved['state.thermal.value.budget'][0] == 0
    for field in range(3):
        np.testing.assert_array_equal(saved[f'state.temperature.{field}'],
                                      saved[f'state.thermal.value.initial.{field}'])
    evidence = 'state.thermal.value.evidence.'
    assert bool(saved[evidence+'staggered.present'][0]) == (nz > 1 and conservative)
    if nz > 1 and conservative:
        assert saved[evidence+'staggered.value.iteration.iterations'][0] == 0
    for side in range(2):
        for axis in range(3):
            mass = saved[evidence+f'mass.{side}.{axis}']
            assert mass.size and np.isfinite(mass).all()
    actual = native_run(prepared, control(native_path), resume_state=saved)
    actual.pop('continuation')
    _exact_resume_values(actual, expected)
    saved['state.thermal.value.budget'][0] = 2
    with pytest.raises(ValueError, match='continuation thermal budget'):
        native_run(prepared, control(native_path), resume_state=saved)


# Each flow phase and each iteration occurs once.
@pytest.mark.parametrize('phase, iteration', [(6, 0), (7, 1), (9, 7), (10, 1)])
def test_inner_flow_checkpoint_keeps_complete_result(native_path, phase, iteration):
    prepared = _inner_prepared('model_h_accelerated')
    expected = native_run(prepared, control(native_path))
    saved = {}
    def pause(state):
        if state['state.phase'][0] == phase and state['state.flow_iteration.value.iterations'][0] == iteration:
            saved.update(state)
            raise _PauseCheckpoint
    with pytest.raises(_PauseCheckpoint):
        native_run(prepared, control(native_path), checkpoint=pause)
    actual = native_run(prepared, control(native_path), resume_state=saved)
    actual.pop('continuation')
    _exact_resume_values(actual, expected)


@pytest.mark.parametrize('damage', ['flow_budget', 'flow_monitor', 'flow_previous', 'flow_field',
                                    'thermal_budget', 'remaining_budget', 'owner', 'initial',
                                    'shared_field', 'iteration', 'thermal_input', 'record_budget', 'initial_value',
                                    'total_budget', 'ilut_state', 'ilut_anchor_empty', 'linear_telemetry',
                                    'startup_attempt', 'startup_alpha'])
def test_inner_checkpoint_rejects_damaged_iteration(native_path, damage):
    prepared = _inner_prepared('model_h_accelerated')
    saved = {}
    def pause(state):
        if damage.startswith('flow'):
            selected = state['state.phase'][0] == 6 and state['state.flow_iteration.value.iterations'][0] == 2
        else:
            selected = state['state.phase'][0] == 8 and _inner_position(state)[1] > 0
        if selected:
            saved.update(state)
            raise _PauseCheckpoint
    with pytest.raises(_PauseCheckpoint):
        native_run(prepared, control(native_path), checkpoint=pause)
    if damage == 'flow_budget':
        saved['state.flow_iteration.value.iterations'][0] = 40
    elif damage == 'flow_monitor':
        saved['state.flow_convergence.value.streak'][0] = 100
    elif damage == 'flow_previous':
        saved['state.flow_convergence.value.previous.0'] = np.empty(0)
    elif damage == 'flow_field':
        saved['state.result.flow.0.density'][0] = np.nan
    elif damage == 'thermal_budget':
        saved['state.thermal.value.budget'][0] += 1
    elif damage == 'remaining_budget':
        saved['state.thermal.value.remaining'][0] -= 1
    elif damage == 'owner':
        saved['state.thermal.value.model_h_3d.present'][0] = 0
    elif damage == 'initial':
        saved['state.thermal.value.initial.0'][0] = np.nan
    elif damage == 'initial_value':
        saved['state.thermal.value.initial.0'][0] += 1.
    elif damage == 'record_budget':
        saved['state.thermal.value.record.model_h_iterations.0.max_iterations'][0] += 1
    elif damage == 'total_budget':
        saved['state.thermal.value.record.model_h_iterations.0.total_iteration_budget'][0] += 1
    elif damage == 'ilut_state':
        saved['state.thermal.value.model_h_3d.value.iteration.ilut_state'][0] = 99
    elif damage == 'ilut_anchor_empty':
        saved['state.thermal.value.model_h_3d.value.iteration.ilut_state'][0] = 1
        saved['state.thermal.value.model_h_3d.value.iteration.ilut_anchor_temperature.0'] = np.empty(0)
    elif damage == 'linear_telemetry':
        saved['state.thermal.value.model_h_3d.value.iteration.total_krylov_steps'][0] += 7
    elif damage == 'startup_attempt':
        saved['state.thermal.value.startup_attempt'][0] = 2
    elif damage == 'startup_alpha':
        saved['state.thermal.value.startup_alpha_max'][0] = 0.5
    elif damage == 'shared_field':
        saved['state.thermal.value.model_h_3d.value.iteration.temperature.0'] = saved['state.temperature.0'].copy()
    elif damage == 'iteration':
        saved['state.thermal.value.model_h_3d.value.result.iterations'][0] = 99999
    else:
        saved['state.thermal.value.evidence.hv.0'][0] += 1.
    with pytest.raises(ValueError, match='state|continuation|SIMPLE|model-h|chunk|monitor|ILUT|startup'):
        native_run(prepared, control(native_path), resume_state=saved)


@pytest.mark.parametrize('phase', [6, 8, 9])
def test_inner_cancel_retains_previous_boundary(native_path, phase):
    prepared = _inner_prepared('model_h')
    saved = []
    cancel = False
    def checkpoint(state):
        nonlocal cancel
        saved.append(state)
        cancel = state['state.phase'][0] == phase and (
            _inner_position(state)[1] > 0 if phase == 8 else state['state.flow_iteration.value.iterations'][0] >= 2)
    with pytest.raises(CancelledError):
        native_run(prepared, control(native_path, cancel_check=lambda: cancel), checkpoint=checkpoint)
    assert saved[-1]['state.phase'][0] == phase
    actual = native_run(prepared, control(native_path), resume_state=saved[-1])
    actual.pop('continuation')
    _exact_resume_values(actual, native_run(prepared, control(native_path)))


_INNER_CHECKPOINT_CHILD = r'''
import os
from pathlib import Path
import sys
from tm1.run_control.module_ports import RunControl
from tm1.data_types.solver_checkpoint import SolverCheckpoint
from tm1.file_io.case_io import load_case
from tm1.file_io.result_io import save_result
from tm1.file_io.solver_checkpoint_io import load_solver_checkpoint, save_solver_checkpoint, load_checkpoint_case
from tm1.solvers.full_3d import run_case
from tests.python.native.test_cpp_full_3d import _inner_position
mode, case_path, saved_path, result_path, library, tables, target = sys.argv[1:]
control = RunControl(backend='cpp', native_library=library, native_table_directory=tables)
if mode == 'interrupt':
    case = load_case(case_path)
    def stop(state):
        phase = int(state['state.phase'][0])
        selected = (target.isdigit() and phase == int(target)
                    and state['state.flow_iteration.value.iterations'][0] == 3)
        if phase == 8 and target in ('model_h_3d', 'enthalpy'):
            owner, position = _inner_position(state)
            selected = owner == target and position > 0
        if selected:
            save_solver_checkpoint(SolverCheckpoint(case_path, case.case_id, case.model_refs, state), saved_path)
            os._exit(23)
    run_case(case, control, checkpoint=stop)
    raise RuntimeError('inner checkpoint was not reached')
saved = load_solver_checkpoint(saved_path)
result = run_case(load_checkpoint_case(saved), control, resume_state=saved.native_state)
save_result(result, result_path)
'''


@pytest.mark.parametrize('target,algorithm', [('6', 'temperature_sou'), ('7', 'temperature_sou'),
    ('9', 'temperature_sou'), ('10', 'temperature_sou'), ('model_h_3d', 'temperature_sou'),
    ('strict_water', 'temperature_sou'),
    ('enthalpy', 'temperature_sou')])
def test_inner_checkpoint_continues_after_process_exit(native_path, tmp_path, target, algorithm):
    from tm1.file_io.case_io import save_case
    from tm1.file_io.result_io import load_result
    from tm1.file_io.solver_checkpoint_io import load_solver_checkpoint
    from tm1.solvers.full_3d import run_case
    pair = 'sco2-water' if target == 'enthalpy' else 'water-water' if target == 'strict_water' else 'air-air'
    prepared_case = case(pair, cap=2)
    parameters = dict(prepared_case.parameters, max_iter_simple=40, ltne_max_iter=800,
                      ltne_enthalpy_outer=12, ltne_enthalpy_nsweep=3, enthalpy_algorithm=algorithm)
    if target == 'strict_water':
        parameters['port_wall_refine'] = True
        target = 'model_h_3d'
    prepared_case = replace(prepared_case, parameters=parameters)
    case_path = save_case(prepared_case, tmp_path/'case.h5')
    saved_path, result_path = tmp_path/'inner.h5', tmp_path/'result.h5'
    args = [str(case_path), str(saved_path), str(result_path), str(native_path),
            control(native_path).native_table_directory, target]
    stopped = subprocess.run([sys.executable, '-c', _INNER_CHECKPOINT_CHILD, 'interrupt', *args],
                             cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert stopped.returncode == 23, stopped.stderr
    assert not result_path.exists()
    saved = load_solver_checkpoint(saved_path)
    assert saved.native_state['state.phase'][0] in (6, 7, 8, 9, 10)
    finished = subprocess.run([sys.executable, '-c', _INNER_CHECKPOINT_CHILD, 'resume', *args],
                              cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert finished.returncode == 0, finished.stderr
    actual, expected = load_result(result_path), run_case(prepared_case, control(native_path))
    for key in ('grid', 'fields', 'boundary_fluxes', 'pressure_evidence', 'run_status', 'field_metadata'):
        _exact_resume_values(getattr(actual, key), getattr(expected, key), key)
    _exact_resume_values({k: v for k, v in actual.metadata.items() if k != 'continuation'}, expected.metadata)
    actual_metrics, expected_metrics = evaluate(actual), evaluate(expected)
    for key, metric in expected_metrics.metrics.items():
        assert actual_metrics.metrics[key].status == metric.status
        _exact_resume_values(actual_metrics.metrics[key].value, metric.value, key)


def test_inner_checkpoint_retains_water_startup_damped_handoff_and_limits(native_path):
    from tm1.run_control.diagnostics import WaterStateError
    # A physical source forces outer-0 water startup to reject the full Newton solve and
    # hand off via single-step damped retry (step_limit halved down to 2^-12).
    prepared = saved_case('water-air', counts=(3, 4, 2), max_iter_simple=40,
                          mms_S_A_field=np.full((3, 4, 2), 1e9),
                          model_h_max_iterations=50, prepared_values=dict(max_outer=1))
    expected = native_run(prepared, control(native_path))
    startup = expected['outer'][0]['coupling_startup']
    rejected_iters = [row['iterations'] for row in startup['rejected_attempts']]
    assert len(rejected_iters) >= 1
    assert all(count == 1 for count in rejected_iters[1:])
    assert startup['total_iterations'] == sum(rejected_iters) + 1
    assert not expected['outer'][0]['converged']

    # Pause right at retry boundary and verify exact continuation.
    saved = {}
    def pause(state):
        if state['state.phase'][0] == 8 and len(state['state.thermal.value.record.rejected_startup_iterations']) == 1:
            saved.update(state)
            raise _PauseCheckpoint
    with pytest.raises(_PauseCheckpoint):
        native_run(prepared, control(native_path), checkpoint=pause)
    charged = int(sum(saved['state.thermal.value.record.rejected_startup_iterations']))
    assert saved['state.thermal.value.remaining'][0] == 50 - charged
    assert saved['state.thermal.value.budget'][0] == 1
    assert saved['state.thermal.value.startup_attempt'][0] == 1
    assert saved['state.thermal.value.startup_alpha_max'][0] == pytest.approx(0.5)
    assert _inner_position(saved)[1] == 0
    actual = native_run(prepared, control(native_path), resume_state=saved)
    actual.pop('continuation')
    _exact_resume_values(actual, expected)

    # Budget = 1 exhausts total budget on attempt 0 rejection -> fluid.water_state.
    budget_one = saved_case('water-air', counts=(3, 4, 2), max_iter_simple=40,
                            mms_S_A_field=np.full((3, 4, 2), 1e9),
                            model_h_max_iterations=1, prepared_values=dict(max_outer=1))
    with pytest.raises(WaterStateError) as caught:
        native_run(budget_one, control(native_path))
    assert caught.value.diagnostic['code'] == 'fluid.water_state'

    # Extreme source unrecoverable even at alpha_min = 2^-12 -> fluid.water_state.
    extreme = saved_case('water-air', counts=(3, 4, 2), max_iter_simple=40,
                         mms_S_A_field=np.full((3, 4, 2), 1e14),
                         model_h_max_iterations=50, prepared_values=dict(max_outer=1))
    with pytest.raises(WaterStateError) as caught:
        native_run(extreme, control(native_path))
    assert caught.value.diagnostic['code'] == 'fluid.water_state'

    # Outer >= 1 disables water startup retry: attempt fails directly without damped handoff.
    two_outer = saved_case('water-air', counts=(3, 4, 2), max_iter_simple=40,
                           mms_S_A_field=np.full((3, 4, 2), 1e9),
                           model_h_max_iterations=50, prepared_values=dict(max_outer=2))
    with pytest.raises(WaterStateError) as caught:
        native_run(two_outer, control(native_path))
    assert caught.value.diagnostic['code'] == 'fluid.water_state'


def test_public_3d_fault_classification_and_checkpoint_preservation(native_path, tmp_path):
    from tm1.data_types.solver_checkpoint import SolverCheckpoint
    from tm1.file_io.case_io import save_case
    from tm1.file_io.solver_checkpoint_io import load_solver_checkpoint, save_solver_checkpoint

    # Invalid public input keeps stage.invalid_input (ValueError).
    bad_input = saved_case('air-air', counts=(3, 4, 2),
                           mms_S_A_field=np.full((3, 4, 2), np.nan),
                           prepared_values=dict(max_outer=1))
    with pytest.raises(ValueError) as caught_input:
        cpp_run(bad_input, control(native_path))
    assert caught_input.value.diagnostic['code'] == 'stage.invalid_input'

    # On ONE single run, capture a real checkpoint before the thermal fault (initial flow boundary),
    # then let the same run enter thermal and fail with numeric.floating_point. Verify no terminal
    # result is published, the prior checkpoint on disk stays intact, and a healthy outer-0 checkpoint
    # resumes bit-identically.
    overflow = saved_case('air-air', counts=(3, 4, 2), max_iter_simple=40,
                          mms_S_A_field=np.full((3, 4, 2), 1e300),
                          prepared_values=dict(max_outer=1))
    ov_case_path = save_case(overflow, tmp_path / 'overflow.case.h5')
    ov_ckpt_path = tmp_path / 'overflow.ckpt.h5'
    captured_phases = []
    def record_before_fault(state):
        phase = int(state['state.phase'][0])
        captured_phases.append(phase)
        if phase == 1 and not ov_ckpt_path.exists():
            save_solver_checkpoint(
                SolverCheckpoint(str(ov_case_path), overflow.case_id, overflow.model_refs, state), ov_ckpt_path)
    with pytest.raises(FloatingPointError) as caught_num:
        cpp_run(overflow, control(native_path), checkpoint=record_before_fault)
    assert caught_num.value.diagnostic['code'] == 'numeric.floating_point'
    assert 1 in captured_phases and ov_ckpt_path.exists()
    ov_loaded = load_solver_checkpoint(ov_ckpt_path)
    assert int(ov_loaded.native_state['state.phase'][0]) == 1
    with pytest.raises(FloatingPointError) as caught_resumed:
        cpp_run(overflow, control(native_path), resume_state=ov_loaded.native_state)
    assert caught_resumed.value.diagnostic['code'] == 'numeric.floating_point'

    base = saved_case('air-air', counts=(3, 4, 2), max_iter_simple=40, prepared_values=dict(max_outer=2))
    case_path = save_case(base, tmp_path / 'healthy.case.h5')
    ckpt_path = tmp_path / 'healthy.ckpt.h5'
    def pause(state):
        if int(state['state.phase'][0]) in (1, 2) and int(state['state.result.outer.size'][0]) == 1:
            save_solver_checkpoint(SolverCheckpoint(str(case_path), base.case_id, base.model_refs, state), ckpt_path)
            raise _PauseCheckpoint
    with pytest.raises(_PauseCheckpoint):
        native_run(base, control(native_path), checkpoint=pause)
    loaded_ckpt = load_solver_checkpoint(ckpt_path)
    resumed = native_run(base, control(native_path), resume_state=loaded_ckpt.native_state)
    resumed.pop('continuation')
    _exact_resume_values(resumed, native_run(base, control(native_path)))


def test_corrupted_model_h_3d_snapshots_rejected_by_public_entry(native_path):
    prepared = _inner_prepared('model_h_accelerated')
    saved = {}
    def pause(state):
        if state['state.phase'][0] != 8:
            return
        owner, pos = _inner_position(state)
        if owner == 'model_h_3d' and pos == 2:
            saved.update({k: v.copy() if isinstance(v, np.ndarray) else v for k, v in state.items()})
            raise _PauseCheckpoint
    with pytest.raises(_PauseCheckpoint):
        native_run(prepared, control(native_path, cpu_threads=1), checkpoint=pause)

    prefix = 'state.thermal.value.model_h_3d.value.'
    def _forge_needs_rebuild(s):
        s[prefix + 'iteration.ilut_state'][0] = 2
        for idx in range(3):
            s[prefix + f'iteration.ilut_anchor_temperature.{idx}'] = np.empty(0, dtype=np.float64)

    def _forge_krylov_501(s):
        old_k0 = int(s[prefix + 'result.linear_steps.0.krylov_steps'][0])
        delta = 501 - old_k0
        s[prefix + 'result.linear_steps.0.krylov_steps'][0] = 501
        for base in ('iteration.', 'result.'):
            s[prefix + base + 'total_krylov_steps'][0] = int(s[prefix + base + 'total_krylov_steps'][0]) + delta
            s[prefix + base + 'max_step_krylov_steps'][0] = 501

    def _forge_true_res_one(s):
        s[prefix + 'result.linear_steps.0.true_residual'][0] = 1.0
        s[prefix + 'iteration.max_step_true_residual'][0] = 1.0
        s[prefix + 'result.max_step_true_residual'][0] = 1.0

    def _forge_reused_none_161(s):
        # Keep step 0 (7/initial), forge step 1 (11/none -> 161/none) with consistent totals & needs_rebuild.
        old_k1 = int(s[prefix + 'result.linear_steps.1.krylov_steps'][0])
        delta = 161 - old_k1
        s[prefix + 'result.linear_steps.1.krylov_steps'][0] = 161
        for base in ('iteration.', 'result.'):
            s[prefix + base + 'total_krylov_steps'][0] = int(s[prefix + base + 'total_krylov_steps'][0]) + delta
            s[prefix + base + 'max_step_krylov_steps'][0] = 161
        s[prefix + 'iteration.ilut_state'][0] = 2
        for idx in range(3):
            s[prefix + f'iteration.ilut_anchor_temperature.{idx}'] = np.empty(0, dtype=np.float64)

    corruptions = (
        ('previous_q', lambda s: s[prefix + 'iteration.previous_q'].__setitem__(0, 1e20)),
        ('step_alpha_nan', lambda s: s[prefix + 'result.linear_steps.0.alpha'].__setitem__(0, np.nan)),
        ('step_alpha_zero', lambda s: s[prefix + 'result.linear_steps.0.alpha'].__setitem__(0, 0.0)),
        ('step_alpha_tiny_illegal', lambda s: s[prefix + 'result.linear_steps.0.alpha'].__setitem__(0, 1e-20)),
        ('forged_needs_rebuild', _forge_needs_rebuild),
        ('reused_none_over_120', _forge_reused_none_161),
        ('krylov_over_500', _forge_krylov_501),
        ('true_residual_one', _forge_true_res_one),
        ('zero_factor_nnz', lambda s: s[prefix + 'result.linear_steps.0.factor_nnz'].__setitem__(0, 0)),
        ('missing_step_row', lambda s: (
            s[prefix + 'result.linear_steps.size'].__setitem__(0, 1),
            [s.pop(k) for k in list(s) if k.startswith(prefix + 'result.linear_steps.1.')],
        )),
        ('mismatch_krylov_sum', lambda s: s[prefix + 'result.linear_steps.0.krylov_steps'].__setitem__(
            0, int(s[prefix + 'result.linear_steps.0.krylov_steps'][0]) + 1)),
    )
    for label, mutate in corruptions:
        damaged = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in saved.items()}
        mutate(damaged)
        with pytest.raises(ValueError, match='state|continuation|model-h|linear|previous_q|ILUT') as caught:
            cpp_run(prepared, control(native_path), resume_state=damaged)
        assert caught.value.diagnostic['code'] == 'stage.invalid_input', label

    # Corrupted saved factor_nnz (+1) on step-1 valid anchor must fail at anchor rebuild before any new
    # step or snapshot; clean step-1 -> resume -> step-2 -> resume keeps logical factorizations == 1.
    step1_saved = {}
    def pause_step1(state):
        if state['state.phase'][0] == 8 and _inner_position(state) == ('model_h_3d', 1):
            step1_saved.update({k: v.copy() if isinstance(v, np.ndarray) else v for k, v in state.items()})
            raise _PauseCheckpoint
    with pytest.raises(_PauseCheckpoint):
        native_run(prepared, control(native_path, cpu_threads=1), checkpoint=pause_step1)
    assert step1_saved
    bad_nnz = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in step1_saved.items()}
    bad_nnz[prefix + 'result.linear_steps.0.factor_nnz'][0] = int(bad_nnz[prefix + 'result.linear_steps.0.factor_nnz'][0]) + 1
    emitted_after_bad = []
    with pytest.raises(ValueError, match='factor nnz|ILUT|model-h') as caught_nnz:
        cpp_run(prepared, control(native_path, cpu_threads=1), resume_state=bad_nnz,
                checkpoint=lambda st: emitted_after_bad.append(st))
    assert caught_nnz.value.diagnostic['code'] == 'stage.invalid_input'
    assert not emitted_after_bad, 'corrupted factor_nnz snapshot emitted a new checkpoint before failing'

    # Also test immediate Run3D.snapshot() after restore through the real binding (R3-3):
    # corrupted factor_nnz must reject on immediate snapshot(); clean chain shares the factor
    # across immediate snapshot() and subsequent drive() with factorizations == 1 and zero error callbacks.
    from contextlib import closing
    import json
    from tm1.cpp_interface.solver_library import stage_capture
    from tests.python import native_stage_support
    ctrl_1t = control(native_path, cpu_threads=1)
    mod, base_args = native_stage_support.volume_arguments(prepared, ctrl_1t)
    bad_args = [*base_args[:-1], stage_capture.state_dict(bad_nnz)]
    with closing(mod.Run3D(*bad_args)) as bad_run:
        with pytest.raises(mod.VolumeError) as snap_err:
            bad_run.snapshot()
        assert snap_err.value.args[0] == 1  # stage.invalid_input
        assert 'factor nnz' in str(snap_err.value)
    restored_outer = int(step1_saved['state.thermal.value.record.outer_index'][0])
    restored_attempt = int(step1_saved['state.thermal.value.startup_attempt'][0])
    good_args = [*base_args[:-1], stage_capture.state_dict(step1_saved)]
    with closing(mod.Run3D(*good_args)) as good_run:
        imm_snap = good_run.snapshot()
        imm_nnz = int(imm_snap[prefix + 'result.linear_steps.0.factor_nnz'][0])
        assert imm_nnz == int(step1_saved[prefix + 'result.linear_steps.0.factor_nnz'][0]) > 0
        assert int(imm_snap[prefix + 'result.factorizations'][0]) == 1
        status = good_run.drive(None)
        assert status == 0
        cap = good_run.take_result(False)
        mh_recs = json.loads(cap['report'])['model_h_iterations']['records']
        restored_matches = [
            rec for rec in mh_recs
            if rec['outer_index'] == restored_outer and rec['attempt'] == restored_attempt
        ]
        assert len(restored_matches) == 1
        restored_rec = restored_matches[0]
        assert restored_rec['factorizations'] == 1
        assert len(restored_rec['linear_steps']) >= 2
        assert all(st['factor_nnz'] == imm_nnz for st in restored_rec['linear_steps'])

    step2_chain = {}
    def pause_step2_chain(state):
        if state['state.phase'][0] == 8 and _inner_position(state) == ('model_h_3d', 2):
            step2_chain.update({k: v.copy() if isinstance(v, np.ndarray) else v for k, v in state.items()})
            raise _PauseCheckpoint
    with pytest.raises(_PauseCheckpoint):
        native_run(prepared, control(native_path, cpu_threads=1), resume_state=step1_saved, checkpoint=pause_step2_chain)
    assert step2_chain
    res_chain = cpp_run(prepared, control(native_path, cpu_threads=1), resume_state=step2_chain)
    chain_matches = [
        rec for rec in res_chain.metadata['model_h_iterations']['records']
        if rec['outer_index'] == restored_outer and rec['attempt'] == restored_attempt
    ]
    assert len(chain_matches) == 1
    chain_rec = chain_matches[0]
    assert chain_rec['factorizations'] == 1
    assert len(chain_rec['linear_steps']) >= 2
    assert all(st['factor_nnz'] == imm_nnz for st in chain_rec['linear_steps'])

    # Completed outer history call corruption (alpha = -7, or wiping a converged outer's step history to 0 or 1)
    # must be rejected through the public entry.
    outer_case = saved_case('air-air', counts=(3, 4, 2), max_iter_simple=40, prepared_values=dict(max_outer=2))
    outer_saved = {}
    def pause_outer(state):
        if int(state['state.phase'][0]) == 1 and int(state['state.result.outer.size'][0]) == 1:
            outer_saved.update({k: v.copy() if isinstance(v, np.ndarray) else v for k, v in state.items()})
            raise _PauseCheckpoint
    with pytest.raises(_PauseCheckpoint):
        native_run(outer_case, control(native_path, cpu_threads=1), checkpoint=pause_outer)
    assert outer_saved, 'outer_boundary checkpoint was not captured'

    def _wipe_outer0_history(s, fake_iters):
        s['state.result.outer.0.thermal_iterations'][0] = fake_iters
        s['state.result.outer.0.model_h_coupled_calls.0.total_krylov_steps'][0] = 0
        s['state.result.outer.0.model_h_coupled_calls.0.max_step_krylov_steps'][0] = 0
        s['state.result.outer.0.model_h_coupled_calls.0.factorizations'][0] = 0
        s['state.result.outer.0.model_h_coupled_calls.0.max_step_true_residual'][0] = 0.0
        s['state.result.outer.0.model_h_coupled_calls.0.linear_steps.size'][0] = 0
        for k in [k for k in s if k.startswith('state.result.outer.0.model_h_coupled_calls.0.linear_steps.')
                  and k != 'state.result.outer.0.model_h_coupled_calls.0.linear_steps.size']:
            s.pop(k)

    outer_corruptions = (
        ('outer_alpha_neg7', lambda s: s['state.result.outer.0.model_h_coupled_calls.0.linear_steps.0.alpha'].__setitem__(0, -7.0)),
        ('converged_outer_empty_0', lambda s: _wipe_outer0_history(s, 0)),
        ('converged_outer_empty_1', lambda s: _wipe_outer0_history(s, 1)),
    )
    for label, mutate in outer_corruptions:
        damaged_outer = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in outer_saved.items()}
        mutate(damaged_outer)
        with pytest.raises(ValueError, match='state|continuation|model-h|linear|empty|zero') as caught_outer:
            cpp_run(outer_case, control(native_path), resume_state=damaged_outer)
        assert caught_outer.value.diagnostic['code'] == 'stage.invalid_input', label

    # Water startup total budget corruption (startup_total_iterations = 501 vs budget 50) must be rejected.
    water_startup = saved_case('water-air', counts=(3, 4, 2), max_iter_simple=40,
                               mms_S_A_field=np.full((3, 4, 2), 1e9),
                               model_h_max_iterations=50, prepared_values=dict(max_outer=2))
    water_outer = {}
    def pause_water_outer(state):
        if int(state['state.phase'][0]) == 1 and int(state['state.result.outer.size'][0]) == 1:
            water_outer.update({k: v.copy() if isinstance(v, np.ndarray) else v for k, v in state.items()})
            raise _PauseCheckpoint
    with pytest.raises(_PauseCheckpoint):
        native_run(water_startup, control(native_path, cpu_threads=1), checkpoint=pause_water_outer)
    assert water_outer and int(water_outer['state.result.outer.0.startup_total_iterations'][0]) <= 50
    bad_water_total = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in water_outer.items()}
    bad_water_total['state.result.outer.0.startup_total_iterations'][0] = 501
    with pytest.raises(ValueError, match='startup total|continuation') as caught_water:
        cpp_run(water_startup, control(native_path), resume_state=bad_water_total)
    assert caught_water.value.diagnostic['code'] == 'stage.invalid_input'

    # Real solver-generated incomplete-boundary hand-back: inject 1e-7 kg/s inward mass on a non-inlet
    # exterior z- face of A before step 1, let native ModelHRun3D perform the real hand-back, capture
    # its outer-0 checkpoint, and verify public run_case restores and completes it cleanly.
    pre_step = {}
    def pause_pre_step(state):
        if int(state['state.phase'][0]) == 8 and _inner_position(state) == ('model_h_3d', 0):
            pre_step.update({k: v.copy() if isinstance(v, np.ndarray) else v for k, v in state.items()})
            raise _PauseCheckpoint
    with pytest.raises(_PauseCheckpoint):
        native_run(outer_case, control(native_path, cpu_threads=1), checkpoint=pause_pre_step)
    assert pre_step
    inward_state = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in pre_step.items()}
    inward_state['state.thermal.value.evidence.mass.0.2'][0] = 1e-7  # inward on z- non-inlet wall
    real_incomp = {}
    def pause_real_incomp(state):
        if int(state['state.phase'][0]) == 1 and int(state['state.result.outer.size'][0]) == 1:
            real_incomp.update({k: v.copy() if isinstance(v, np.ndarray) else v for k, v in state.items()})
            raise _PauseCheckpoint
    with pytest.raises(_PauseCheckpoint):
        native_run(outer_case, control(native_path, cpu_threads=1), resume_state=inward_state, checkpoint=pause_real_incomp)
    assert real_incomp
    assert int(real_incomp['state.result.outer.0.thermal_iterations'][0]) == 1
    assert not bool(real_incomp['state.result.outer.0.thermal_converged'][0])
    assert float(real_incomp['state.result.outer.0.thermal_residual'][0]) == 0.0
    assert int(real_incomp['state.result.outer.0.model_h_coupled_calls.0.linear_steps.size'][0]) == 0
    assert not bool(real_incomp['state.result.outer.0.model_h.value.audit.boundary_complete'][0])
    # Single-field stop corruption (budget_exhausted 1 -> cancelled 2) on thermal.model_h must be rejected (R3-2).
    bad_stop = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in real_incomp.items()}
    bad_stop['state.result.thermal.model_h.value.stop'][0] = 2
    with pytest.raises(ValueError, match='mismatch|continuation|model_h|history') as caught_stop:
        cpp_run(outer_case, control(native_path), resume_state=bad_stop)
    assert caught_stop.value.diagnostic['code'] == 'stage.invalid_input'

    resumed_incomp = cpp_run(outer_case, control(native_path), resume_state=real_incomp)
    assert resumed_incomp.metadata['model_h_iterations']['records'][0]['linear_steps'] == ()

    # Strict cell-centered route (no per-outer rec.model_h): forging an empty hand-back on an earlier
    # outer whose temperatures actually changed (> 0 K), or dropping physical_audit on the latest outer,
    # must both be rejected (R3-2).
    strict_cc_case = saved_case('air-air', counts=(3, 4, 2), max_iter_simple=40,
                                conservative_ltne=False, force_cc_ltne=True,
                                outer_tol_K=1e-12, prepared_values=dict(max_outer=3))
    strict_cc_snap = {}
    def pause_strict_cc(state):
        if int(state['state.phase'][0]) == 2 and int(state['state.result.outer.size'][0]) == 3:
            strict_cc_snap.update({k: v.copy() if isinstance(v, np.ndarray) else v for k, v in state.items()})
            raise _PauseCheckpoint
    with pytest.raises(_PauseCheckpoint):
        native_run(strict_cc_case, control(native_path, cpu_threads=1), checkpoint=pause_strict_cc)
    assert strict_cc_snap and int(strict_cc_snap['state.result.outer.size'][0]) == 3
    # Negative (a): wipe earlier outer 1 (which has real non-zero temperature_change) to an empty hand-back.
    bad_strict_early = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in strict_cc_snap.items()}
    p1 = 'state.result.outer.1.'
    assert any(float(x) > 0.0 for x in bad_strict_early[p1 + 'temperature_change'])
    bad_strict_early[p1 + 'thermal_iterations'][0] = 1
    bad_strict_early[p1 + 'thermal_converged'][0] = False
    bad_strict_early[p1 + 'thermal_residual'][0] = 0.0
    bad_strict_early[p1 + 'model_h_coupled_calls.0.total_krylov_steps'][0] = 0
    bad_strict_early[p1 + 'model_h_coupled_calls.0.max_step_krylov_steps'][0] = 0
    bad_strict_early[p1 + 'model_h_coupled_calls.0.factorizations'][0] = 0
    bad_strict_early[p1 + 'model_h_coupled_calls.0.max_step_true_residual'][0] = 0.0
    bad_strict_early[p1 + 'model_h_coupled_calls.0.boundary_complete'][0] = False
    bad_strict_early[p1 + 'model_h_coupled_calls.0.linear_steps.size'][0] = 0
    for k in [k for k in bad_strict_early if k.startswith(p1 + 'model_h_coupled_calls.0.linear_steps.')
              and k != p1 + 'model_h_coupled_calls.0.linear_steps.size']:
        bad_strict_early.pop(k)
    with pytest.raises(ValueError, match='empty|boundary|continuation|history') as caught_sc_early:
        cpp_run(strict_cc_case, control(native_path), resume_state=bad_strict_early)
    assert caught_sc_early.value.diagnostic['code'] == 'stage.invalid_input'
    # Negative (b): drop optional physical_audit on the latest completed strict CC outer.
    bad_strict_no_audit = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in strict_cc_snap.items()}
    bad_strict_no_audit['state.result.thermal.physical_audit.present'][0] = False
    for k in [k for k in bad_strict_no_audit if k.startswith('state.result.thermal.physical_audit.value.')]:
        bad_strict_no_audit.pop(k)
    with pytest.raises(ValueError, match='physical ledger|boundary|continuation') as caught_sc_audit:
        cpp_run(strict_cc_case, control(native_path), resume_state=bad_strict_no_audit)
    assert caught_sc_audit.value.diagnostic['code'] == 'stage.invalid_input'


def test_public_result_carries_step_records_for_all_outers_water_rejections_and_strict_cc(native_path):
    step_keys = {'newton_step', 'krylov_steps', 'rebuilt', 'rebuild_reason',
                 'row_scale_min', 'row_scale_max', 'true_residual', 'alpha', 'factor_nnz'}

    # 1. Normal 2-outer 3D Model-H: earlier outer and final outer both carry per-step records.
    normal = saved_case('air-air', counts=(3, 4, 2), max_iter_simple=40, prepared_values=dict(max_outer=2))
    res_norm = cpp_run(normal, control(native_path))
    recs_norm = res_norm.metadata['model_h_iterations']['records']
    assert len(recs_norm) >= 2
    for row in recs_norm:
        assert row['linear_steps'], row
        assert sum(st['krylov_steps'] for st in row['linear_steps']) == row['total_krylov_steps']
        for idx, st in enumerate(row['linear_steps'], start=1):
            assert set(st) == step_keys and st['newton_step'] == idx
    ltne_norm = res_norm.metadata['diagnostics']['_ltne_info']
    assert len(ltne_norm) == len(recs_norm)
    assert all(row.get('linear_steps') for row in ltne_norm)
    assert res_norm.metadata['effective_settings']['thermal']['main']['linear_steps'] == recs_norm[-1]['linear_steps']

    # 2. Rejected water startup attempts AND accepted attempt in outer 0 all carry step records.
    water = saved_case('water-air', counts=(3, 4, 2), max_iter_simple=40,
                       mms_S_A_field=np.full((3, 4, 2), 1e9),
                       model_h_max_iterations=50, prepared_values=dict(max_outer=1))
    res_water = cpp_run(water, control(native_path))
    recs_water = res_water.metadata['model_h_iterations']['records']
    assert len(recs_water) >= 2
    for attempt_idx, row in enumerate(recs_water):
        assert row['outer_index'] == 0 and row['attempt'] == attempt_idx
        assert row['linear_steps'], row
        for st in row['linear_steps']:
            assert set(st) == step_keys
    startup = res_water.metadata['diagnostics']['_ltne_info'][0]['coupling_startup']
    assert startup['rejected_attempts']
    for idx, rej in enumerate(startup['rejected_attempts']):
        assert rej['linear_steps'] == recs_water[idx]['linear_steps']
    assert res_water.metadata['diagnostics']['_ltne_info'][0]['linear_steps'] == recs_water[-1]['linear_steps']

    # 3. Strict CC route carries step records in every outer AND effective_settings.thermal.main.
    strict_cc = saved_case('air-air', counts=(3, 4, 2), max_iter_simple=40,
                           conservative_ltne=False, force_cc_ltne=True,
                           prepared_values=dict(max_outer=2))
    res_cc = cpp_run(strict_cc, control(native_path))
    recs_cc = res_cc.metadata['model_h_iterations']['records']
    assert len(recs_cc) >= 2
    for row in recs_cc:
        assert row['linear_steps'], row
        for idx, st in enumerate(row['linear_steps'], start=1):
            assert set(st) == step_keys and st['newton_step'] == idx
    assert all(row.get('linear_steps') for row in res_cc.metadata['diagnostics']['_ltne_info'])
    main_cc = res_cc.metadata['effective_settings']['thermal']['main']
    assert main_cc['linear_steps'] == recs_cc[-1]['linear_steps']
    assert main_cc['total_krylov_steps'] == recs_cc[-1]['total_krylov_steps']


def test_natural_slow_step_needs_rebuild_hdf5_relocated_cross_thread_resume(native_path, tmp_path):
    from tm1.data_types.compute_config import ComputeConfig
    from tm1.file_io.case_io import save_case
    from tm1.file_io.result_io import load_result
    from tm1.file_io.solver_checkpoint_io import load_solver_checkpoint

    # Stretched port-wall-refined 30x30x30 high-k_s air-air grid that naturally exceeds 160 Krylov steps -> needs_rebuild (2).
    base_cfg = ComputeConfig.from_json(ROOT / 'examples/three_module/air_3d.json')
    cfg = replace(
        base_cfg,
        geometry=replace(base_cfg.geometry, k_s_W_mK=400.0),
        fluid_A=replace(base_cfg.fluid_A, u_mps=1.5),
        fluid_B=replace(base_cfg.fluid_B, u_mps=1.5),
        solver=replace(base_cfg.solver, Nx=30, Ny=30, Nz=20, max_outer_ltne=2, max_iter_simple=25, model_h_max_iterations=10),
        flags=replace(base_cfg.flags, port_wall_refine=True),
    )
    prepared = prepare_case(cfg, case_id='natural-needs-rebuild-e2e')
    params = dict(prepared.parameters)
    params['prepared'] = dict(params['prepared'], max_outer=1)
    prepared = replace(prepared, parameters=params)
    expected = cpp_run(prepared, control(native_path, cpu_threads=1))
    assert any(st['krylov_steps'] > 160 for row in expected.metadata['model_h_iterations']['records']
               for st in row['linear_steps']), expected.metadata['model_h_iterations']['records']

    orig_dir = tmp_path / 'orig'
    reloc_dir = tmp_path / 'relocated'
    orig_dir.mkdir(); reloc_dir.mkdir()
    case_path = save_case(prepared, orig_dir / 'case.h5')
    ckpt_path = orig_dir / 'ckpt.h5'

    interrupt_script = r'''
import os, sys
from tm1.run_control.module_ports import RunControl
from tm1.data_types.solver_checkpoint import SolverCheckpoint
from tm1.file_io.case_io import load_case
from tm1.file_io.solver_checkpoint_io import save_solver_checkpoint
from tm1.solvers.full_3d import run_case
case_path, ckpt_path, library, tables = sys.argv[1:]
case = load_case(case_path)
ctrl = RunControl(backend='cpp', native_library=library, native_table_directory=tables, cpu_threads=1)
def stop(state):
    if int(state['state.phase'][0]) == 8 and state['state.thermal.value.model_h_3d.present'][0]:
        if int(state['state.thermal.value.model_h_3d.value.iteration.ilut_state'][0]) == 2:
            save_solver_checkpoint(SolverCheckpoint(case_path, case.case_id, case.model_refs, state), ckpt_path)
            os._exit(23)
run_case(case, ctrl, checkpoint=stop)
raise RuntimeError('natural needs_rebuild boundary was not reached')
'''
    stopped = subprocess.run(
        [sys.executable, '-c', interrupt_script, str(case_path), str(ckpt_path),
         str(native_path), control(native_path).native_table_directory],
        cwd=ROOT, capture_output=True, text=True, timeout=180,
    )
    assert stopped.returncode == 23, stopped.stderr
    saved = load_solver_checkpoint(ckpt_path)
    assert int(saved.native_state['state.thermal.value.model_h_3d.value.iteration.ilut_state'][0]) == 2
    assert saved.native_state['state.thermal.value.model_h_3d.value.iteration.ilut_anchor_temperature.0'].size == 0

    # Relocate both case.h5 and ckpt.h5 into a brand-new directory and remove orig_dir.
    moved_case = reloc_dir / 'case.h5'
    moved_ckpt = reloc_dir / 'ckpt.h5'
    moved_result = reloc_dir / 'result.h5'
    moved_case.write_bytes(case_path.read_bytes())
    moved_ckpt.write_bytes(ckpt_path.read_bytes())
    case_path.unlink(); ckpt_path.unlink(); orig_dir.rmdir()

    resume_script = r'''
import sys
from tm1.run_control.module_ports import RunControl
from tm1.file_io.case_io import load_case
from tm1.file_io.result_io import save_result
from tm1.file_io.solver_checkpoint_io import load_solver_checkpoint
from tm1.solvers.full_3d import run_case
case_path, ckpt_path, result_path, library, tables = sys.argv[1:]
ctrl = RunControl(backend='cpp', native_library=library, native_table_directory=tables, cpu_threads=4)
saved = load_solver_checkpoint(ckpt_path)
result = run_case(load_case(case_path), ctrl, resume_state=saved.native_state)
save_result(result, result_path)
'''
    finished = subprocess.run(
        [sys.executable, '-c', resume_script, str(moved_case), str(moved_ckpt), str(moved_result),
         str(native_path), control(native_path).native_table_directory],
        cwd=ROOT, capture_output=True, text=True, timeout=180,
    )
    assert finished.returncode == 0, finished.stderr
    actual = load_result(moved_result)
    assert actual.fields.keys() == expected.fields.keys()
    for name in sorted(expected.fields):
        a_arr, e_arr = actual.fields[name], expected.fields[name]
        assert a_arr.dtype == e_arr.dtype and a_arr.shape == e_arr.shape, name
        assert a_arr.tobytes() == e_arr.tobytes(), f'field {name} bytes differed after natural needs_rebuild resume'
    # Compare boundary mass/heat fluxes, pressure evidence, and deterministic per-step diagnostics bit for bit.
    import struct
    def _assert_bit_exact(a_val, e_val, path):
        if isinstance(e_val, np.ndarray):
            assert isinstance(a_val, np.ndarray), path
            assert a_val.dtype == e_val.dtype and a_val.shape == e_val.shape, path
            assert a_val.tobytes() == e_val.tobytes(), f'{path} array bytes differed'
        elif isinstance(e_val, (dict, type(expected.boundary_fluxes))):
            assert set(a_val.keys()) == set(e_val.keys()), path
            for k in sorted(e_val.keys(), key=str):
                _assert_bit_exact(a_val[k], e_val[k], f'{path}.{k}')
        elif isinstance(e_val, (list, tuple)):
            assert len(a_val) == len(e_val), path
            for idx, (av, ev) in enumerate(zip(a_val, e_val)):
                _assert_bit_exact(av, ev, f'{path}[{idx}]')
        elif isinstance(e_val, (float, np.floating)):
            assert struct.pack('!d', float(a_val)) == struct.pack('!d', float(e_val)), f'{path}: {a_val!r} != {e_val!r}'
        else:
            assert a_val == e_val, f'{path}: {a_val!r} != {e_val!r}'
    _assert_bit_exact(actual.boundary_fluxes, expected.boundary_fluxes, 'boundary_fluxes')
    _assert_bit_exact(actual.pressure_evidence, expected.pressure_evidence, 'pressure_evidence')
    _assert_bit_exact(actual.metadata['model_h_iterations']['records'],
                      expected.metadata['model_h_iterations']['records'], 'model_h_iterations.records')
    _assert_bit_exact(actual.metadata['effective_settings']['thermal']['main'],
                      expected.metadata['effective_settings']['thermal']['main'], 'effective_settings.thermal.main')
    assert all(st['factor_nnz'] > 0 for row in actual.metadata['model_h_iterations']['records']
               for st in row['linear_steps'] if st['krylov_steps'] > 0)


@pytest.mark.parametrize('target_step,threads', [(0, 3), (1, 3), (2, 8)])
def test_inner_ilut_anchor_states_and_cross_thread_resume(native_path, target_step, threads):
    prepared = _inner_prepared('model_h_accelerated')
    expected = native_run(prepared, control(native_path, cpu_threads=1))
    saved = {}
    def pause(state):
        if state['state.phase'][0] != 8:
            return
        owner, pos = _inner_position(state)
        if owner == 'model_h_3d' and pos == target_step:
            saved.update(state)
            raise _PauseCheckpoint
    with pytest.raises(_PauseCheckpoint):
        native_run(prepared, control(native_path, cpu_threads=1), checkpoint=pause)
    ilut_state = int(saved['state.thermal.value.model_h_3d.value.iteration.ilut_state'][0])
    if target_step == 0:
        assert ilut_state == 0  # unfactorized
        assert saved['state.thermal.value.model_h_3d.value.iteration.ilut_anchor_temperature.0'].size == 0
    else:
        assert ilut_state in (1, 2)  # valid (with anchor) or needs_rebuild
        if ilut_state == 1:
            assert saved['state.thermal.value.model_h_3d.value.iteration.ilut_anchor_temperature.0'].size > 0
    actual = native_run(prepared, control(native_path, cpu_threads=threads), resume_state=saved)
    actual.pop('continuation')
    actual.pop('runtime_resources', None)
    expected.pop('runtime_resources', None)
    _exact_resume_values(actual, expected)




@pytest.mark.parametrize('dimension', [2, 3])
@pytest.mark.parametrize('side', ['A', 'B'])
def test_co2_pt_state_continues_after_process_exit(native_path, tmp_path, dimension, side):
    from tm1.file_io.case_io import save_case
    from tm1.file_io.result_io import load_result
    from tm1.file_io.solver_checkpoint_io import load_solver_checkpoint
    from tm1.solvers import full_2d, full_3d
    from tests.python.native import test_cpp_full_2d_run as planar
    from tests.python.preprocess.test_co2_model import co2_config

    config = co2_config(1 if dimension == 2 else 2, side=side)
    config = replace(config, solver=replace(config.solver, Nx=4, Ny=3,
        max_outer_ltne=2, max_iter_simple=40, ltne_enthalpy_outer=12,
        ltne_enthalpy_nsweep=3))
    prepared = prepare_case(config, case_id='co2-pt-resume')
    case_path = save_case(prepared, tmp_path / 'case.h5')
    saved_path, result_path = tmp_path / 'state.h5', tmp_path / 'result.h5'
    arguments = [str(case_path), str(saved_path), str(result_path), str(native_path),
                 control(native_path).native_table_directory]
    if dimension == 2:
        script, arguments = planar.INNER_CHILD, ['7', *arguments]
        run = full_2d.run_case
    else:
        script, arguments = _INNER_CHECKPOINT_CHILD, [*arguments, 'enthalpy']
        run = full_3d.run_case
    stopped = subprocess.run([sys.executable, '-c', script, 'interrupt', *arguments],
                             cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert stopped.returncode == 23, stopped.stderr
    saved = load_solver_checkpoint(saved_path)
    used = saved.native_state['state.thermal.value.enthalpy.value.result.used_bicubic']
    assert not used.any()
    assert saved.native_state['state.thermal.value.enthalpy.value.result.algorithm'][0] == 2
    finished = subprocess.run([sys.executable, '-c', script, 'resume', *arguments],
                              cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert finished.returncode == 0, finished.stderr
    actual, expected = load_result(result_path), run(prepared, control(native_path))
    planar.compare_result(actual, expected)
    assert 'enthalpy_eos' not in actual.metadata['model_metadata']
    assert actual.metadata['thermal_mode'] == 'conservative_energy'
    actual_metrics, expected_metrics = evaluate(actual), evaluate(expected)
    for name, metric in expected_metrics.metrics.items():
        assert actual_metrics.metrics[name].status == metric.status
        _exact_resume_values(actual_metrics.metrics[name].value, metric.value, name)
