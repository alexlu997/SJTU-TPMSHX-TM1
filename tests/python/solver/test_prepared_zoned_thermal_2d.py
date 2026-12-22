from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest

from tm1.data_types.compute_config import (
    ComputeConfig, ExtrapPolicy, FluidConfig, GeometryConfig, PartialBCConfig, SolverConfig, ZoneInputConfig,
)
from tm1.data_types.portable_data import mutable_data
from tm1.file_io.case_io import load_case, save_case
from tm1.physical_models import fluid_props, sigmoid_field, tpms_props
from tm1.physical_models.zone_config import Zone, ZoneConfig
from tm1.preprocess.api import prepare_case
from tm1.run_control.module_ports import RunControl
from tm1.solvers.api import run_case
from tests.python.support import sigmoid_reference
from tests.python.native.shared_library import library_path
from tests.python.native.stage_interception import saved_2d_inputs

def _config(mode='y'):
    cells = [dict(x0=0., x1=1., y0=0., y1=.41, L=7., t=.4), dict(x0=0., x1=1., y0=.41, y1=1., L=6., t=.5)]
    zones = ZoneInputConfig(
        enabled=True, axis=mode,
        config=ZoneConfig([Zone('first', 0., .41, 7., .4), Zone('second', .41, 1., 6., .5)], 'Gyroid', 16.),
        grid=dict(cells=cells, tpms_type='Gyroid', k_s=16.),
    )
    return ComputeConfig(
        fluid_A=FluidConfig(type='air', u_mps=8., T_in_K=450., P_in_Pa=2e5),
        fluid_B=FluidConfig(type='air', u_mps=6., T_in_K=300., P_in_Pa=1.2e5),
        geometry=GeometryConfig(tpms='Gyroid', L_cell_mm=7., t_wall_mm=.4, k_s_W_mK=16., L_dom_m=.06, H_dom_m=.03),
        solver=SolverConfig(Nx=8, Ny=6, Nz=1, max_outer_ltne=2, max_iter_simple=10),
        bc_A=PartialBCConfig(dir=0, in_ctr=.015, in_w=.022, out_ctr=.015, out_w=.022, uniform_inlet_2d=True),
        bc_B=PartialBCConfig(dir=3, in_ctr=.03, in_w=.041, out_ctr=.03, out_w=.041, uniform_inlet_2d=True),
        zones=zones, extrap=ExtrapPolicy(allow=True),
    )

@pytest.mark.parametrize('mode', ['x', 'y', 'grid'])
def test_new_zoned_preparation_uses_current_chi_s(monkeypatch, mode):
    from tm1.physical_models.tpms_calc import compute
    compute.cache_clear()
    try:
        monkeypatch.setenv('TPMSHX_CHI_S', '.5')
        first = prepare_case(_config(mode), case_id='chi-half')
        monkeypatch.setenv('TPMSHX_CHI_S', '1.0')
        second = prepare_case(_config(mode), case_id='chi-one')
        np.testing.assert_allclose(second.design_fields['K_ss_arr'], 2. * first.design_fields['K_ss_arr'], rtol=1e-14)
        monkeypatch.setenv('TPMSHX_CHI_S', '.25')
        for case in (first, second):
            np.testing.assert_array_equal(saved_2d_inputs(case)[0]['za']['K_ss_arr'], case.design_fields['K_ss_arr'])
    finally:
        compute.cache_clear()

@pytest.mark.parametrize('mode', ['x', 'y', 'grid'])
def test_discrete_geometry_uses_final_physical_cell_centres(mode):
    case = prepare_case(_config(mode), case_id='zoned-' + mode)
    axis = 'x' if mode == 'x' else 'y'
    widths = case.grid['d' + axis]
    first = (np.cumsum(widths) - widths / 2.) / widths.sum() < .41
    expected_L = np.broadcast_to(np.where(first, 7., 6.)[:, None] if axis == 'x' else np.where(first, 7., 6.)[None, :],
                                 (len(case.grid['dx']), len(case.grid['dy'])))
    expected_t = np.where(expected_L == 7., .4, .5)
    np.testing.assert_allclose(case.design_fields['L_field_m'], expected_L * 1e-3)
    np.testing.assert_allclose(case.design_fields['t_field_m'], expected_t * 1e-3)
    assert not np.allclose(widths, widths.mean())
    if axis == 'y':
        assert np.any(first != ((np.arange(len(widths)) + .5) / len(widths) < .41))
    for pair in ((7., .4), (6., .5)):
        expected, mask = tpms_props.geometry('Gyroid', *pair, 16.), (expected_L == pair[0])
        assert np.any(mask)
        for key in ('A_0', 'D_h', 'epsilon'):
            np.testing.assert_array_equal(case.parameters['thermal_geometry']['fields'][key][mask], np.full(mask.sum(), expected[key]))

@pytest.mark.parametrize('directions', [(0, 3), (1, 2), (2, 1), (3, 0)])
def test_continuous_geometry_is_resampled_on_nonuniform_cells(monkeypatch, tmp_path, directions):
    from tm1.physical_models.df_surrogate.predict import predict_K_cF_vec
    from tests.python.support.native_preparation_abi import supply_sigmoid_table
    supply_sigmoid_table(monkeypatch, sigmoid_field.GeometryLUT('Gyroid', n_L=2, n_t=2, N=16, cache_dir=tmp_path))
    decision = np.column_stack((np.linspace(5., 8., 18), np.linspace(.3, .6, 18))).ravel()
    config = _config('grid')
    config = replace(
        config,
        bc_A=replace(config.bc_A, dir=directions[0], in_ctr=.015, in_w=.012, out_ctr=.015, out_w=.012),
        bc_B=replace(config.bc_B, dir=directions[1], in_ctr=.015, in_w=.012, out_ctr=.015, out_w=.012),
        zones=replace(config.zones, pareto_x_decision=decision),
    )
    case = prepare_case(config, case_id='continuous-physical-grid')
    xf, yf = (np.cumsum(case.grid['dx']) - case.grid['dx'] / 2.) / .06, (np.cumsum(case.grid['dy']) - case.grid['dy'] / 2.) / .03
    XF, YF = np.meshgrid(xf, yf, indexing='ij')
    ctrl, t_ctrl = decision[::2].reshape(2, 3, 3), decision[1::2].reshape(2, 3, 3)
    expected = sigmoid_reference.sigmoid_field_2d(XF, YF, ctrl[0], ctrl[1], 7., .2, .2, .05, .02)
    expected_t = sigmoid_reference.sigmoid_field_2d(XF, YF, t_ctrl[0], t_ctrl[1], .4, .2, .2, .05, .02)
    np.testing.assert_allclose(case.design_fields['L_field_m'], expected * 1e-3)
    np.testing.assert_allclose(case.design_fields['t_field_m'], expected_t * 1e-3)
    U, V = np.meshgrid((np.arange(len(xf)) + .5) / len(xf), (np.arange(len(yf)) + .5) / len(yf), indexing='ij')
    assert np.max(np.abs(expected - sigmoid_reference.sigmoid_field_2d(U, V, ctrl[0], ctrl[1], 7., .2, .2, .05, .02))) > .01
    assert case.parameters['thermal_geometry']['fields'] is not None
    for side, direction in zip(('A', 'B'), directions):
        axis = 1 if direction in (0, 1) else 0
        widths = case.grid['dy' if axis == 1 else 'dx']
        row_L, row_t = (np.average(f, axis=axis, weights=widths) for f in (expected, expected_t))
        if direction in (1, 3):
            row_L, row_t = row_L[::-1], row_t[::-1]
        row_eps_f = np.array([tpms_props.geometry('Gyroid', c, w, 16.)['epsilon'] / 2. for c, w in zip(row_L, row_t)])
        expected_K, expected_cF = predict_K_cF_vec('Gyroid', row_L, row_t, row_eps_f)
        flow = case.parameters['flow_inputs'][side]
        np.testing.assert_allclose(flow['K_m2'], expected_K, rtol=1e-12, atol=0.)
        np.testing.assert_allclose(flow['cF_per_m'], expected_cF, rtol=1e-12, atol=0.)

def test_zoned_si_handoff_feeds_local_thermal_kernel(monkeypatch, tmp_path):
    from tm1.physical_models.nu_correlations import NU_LAM_FLOOR
    from tests.python.native.prepared_snapshot import native_prepared_state
    case = prepare_case(_config(), case_id='zoned-handoff')
    save_case(case, tmp_path / 'case.yaml')
    loaded = replace(load_case(tmp_path / 'case.yaml'), config_snapshot={})
    cfg, _, _ = saved_2d_inputs(loaded)
    np.testing.assert_array_equal(cfg['za']['L_field_m'], case.design_fields['L_field_m'])
    monkeypatch.setattr(tpms_props, 'geometry', lambda *a, **kw: pytest.fail('execution recomputed fixed geometry'))
    state = native_prepared_state(loaded)
    shape, model, geom = case.design_fields['eps_arr'].shape, fluid_props.get('air'), case.parameters['thermal_geometry']['fields']
    for index, (temp, pressure) in enumerate(((450., 2e5), (300., 1.2e5))):
        speed = np.hypot(*(state[f'state.result.flow.{index}.{ax}'].reshape(shape) for ax in ('uc', 'vc')))
        Re = float(model.rho(temp, pressure)) * (speed + 1e-12) * geom['D_h'] / float(model.mu(temp, pressure))
        Nu = np.maximum(model.nu('Gyroid', np.maximum(Re, 1.), geom['epsilon'] / 2.,
                                 cfg['za']['L_field_m'] * 1e3, geom['D_h'] * 1e3, None), NU_LAM_FLOOR)
        expected = geom['A_0'] * Nu * float(model.k(temp, pressure)) / geom['D_h']
        np.testing.assert_allclose(state[f'state.result.thermal.hv.{index}'].reshape(shape), expected, rtol=1e-12)

@pytest.mark.parametrize('missing', ['L_field_m', 't_field_m', 'thermal_geometry'])
def test_incomplete_prepared_zones_require_repreparation(missing):
    from tests.python.native.stage_interception import stage_control
    case = prepare_case(_config(), case_id='missing-zoned-geometry')
    if missing == 'thermal_geometry':
        case = replace(case, parameters={**case.parameters, 'thermal_geometry': {**case.parameters['thermal_geometry'], 'fields': None}})
    else:
        case = replace(case, design_fields={k: v for k, v in case.design_fields.items() if k != missing})
    progress = []
    with pytest.raises(ValueError, match='prepare the original configuration again'):
        run_case(case, stage_control(progress=progress.append))
    assert not progress

@pytest.mark.parametrize('mode', ['x', 'y', 'grid'])
def test_discrete_zone_capture_uses_only_the_solver(monkeypatch, tmp_path, mode):
    from tm1.solvers.full_2d import zone_result
    case = prepare_case(_config(mode), case_id='solver-zone-capture')
    with monkeypatch.context() as isolated:
        isolated.setenv('TPMSHX_RESULT_EXTENSION', str(tmp_path / 'missing-result-library'))
        result = run_case(case, RunControl(native_library=str(library_path()), cpu_threads=1))
    assert result.run_status['execution'] == 'completed'
    cfg, prepared, _ = saved_2d_inputs(case)
    expected = zone_result(cfg, prepared, [result.fields[k] for k in ('Ta', 'Tb', 'Ts')])
    assert len(expected['stats']) == 2 and mutable_data(result.metadata['application']['zones']) == expected

def test_sigmoid_saved_execution_keeps_row_drag(monkeypatch, tmp_path):
    from tm1.applications.result_adapter import to_compute_result
    from tm1.cpp_interface import preparation_host
    from tm1.file_io.metrics_io import save_metrics
    from tm1.file_io.result_io import load_result, save_result
    from tm1.postprocess.api import evaluate
    from tm1.preprocess import api as preparation_api
    from tests.python.support.native_preparation_abi import supply_sigmoid_table
    supply_sigmoid_table(monkeypatch, sigmoid_field.GeometryLUT('Gyroid', n_L=2, n_t=2, N=16, cache_dir=tmp_path / 'lut'))
    config = _config('grid')
    config.zones.pareto_x_decision = np.column_stack((np.linspace(5., 8., 18), np.linspace(.3, .6, 18))).ravel().tolist()
    config.to_json(tmp_path / 'input.json')
    case = replace(prepare_case(config, case_id='sigmoid-saved-execution'), config_snapshot={})
    save_case(case, tmp_path / 'case.yaml')
    loaded = load_case(tmp_path / 'case.yaml')
    for mod, attr in ((preparation_api, 'prepare_case'), (preparation_host, 'operation'),
                      (tpms_props, 'geometry'), (sigmoid_field, 'get_geometry_lut')):
        monkeypatch.setattr(mod, attr, lambda *a, **kw: pytest.fail('saved execution must not prepare geometry again'))
    library, results, reports = str(library_path()), [], []
    for prepared in (case, loaded):
        assert not prepared.config_snapshot and prepared.metadata['design_mode'] == 'continuous'
        assert prepared.parameters['z_axis'] == 'grid' and prepared.parameters['continuous_field'] is None
        cfg, _, settings = saved_2d_inputs(prepared)
        assert not settings['zones'].enabled and cfg['z_axis'] == 'grid'
        for side in 'AB':
            flow = cfg['flow_inputs'][side]
            assert 'K_field_m2' not in flow and 'cF_field_per_m' not in flow
            for k in ('K_m2', 'cF_per_m'):
                np.testing.assert_array_equal(flow[k], case.parameters['flow_inputs'][side][k])
        for k, vals in case.parameters['thermal_geometry']['fields'].items():
            np.testing.assert_array_equal(cfg['thermal_geometry']['fields'][k], vals)
        with monkeypatch.context() as isolated:
            isolated.setenv('TPMSHX_RESULT_EXTENSION', str(tmp_path / 'missing-result-library'))
            result = run_case(prepared, RunControl(native_library=library, cpu_threads=1))
        assert result.run_status['execution'] == 'completed' and result.metadata['design_mode'] == 'continuous'
        assert result.metadata['parameters']['z_axis'] == 'grid'
        assert mutable_data(result.metadata['application']['zones']) == dict(axis_dir='grid', boundaries=[], boundaries_x=[], boundaries_y=[], stats=[])
        for k, vals in case.design_fields.items():
            np.testing.assert_array_equal(result.metadata['design_fields'][k], vals)
        performance = evaluate(result)
        np.testing.assert_array_equal(to_compute_result(result, performance).fields['za']['L_field'], case.design_fields['L_field_m'] * 1e3)
        assert performance.metrics['Q_B'].spec.unit == 'W/m'
        results.append(result)
        reports.append(performance)
    assert results[0].run_status == results[1].run_status and results[0].fields.keys() == results[1].fields.keys()
    for k in results[0].fields:
        np.testing.assert_array_equal(results[0].fields[k], results[1].fields[k])
    assert reports[0].metrics == reports[1].metrics
    original, restored = (mutable_data(r.qualification) for r in reports)
    original.pop('source_result_id')
    restored.pop('source_result_id')
    assert original == restored and results[0].metadata['diagnostics']['warnings_list'] == results[1].metadata['diagnostics']['warnings_list']
    for tag, res, rep in (('original', results[0], reports[0]), ('loaded', results[1], reports[1])):
        save_metrics(rep, tmp_path / f'{tag}-metrics.json')
        save_result(res, tmp_path / f'{tag}-result.h5')
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[3] / 'main.py'), 'solve',
         str(tmp_path / 'case.yaml'), str(tmp_path / 'cli-result.h5'), '--native-library', library, '--cpu-threads', '1'],
        capture_output=True, encoding='utf-8', check=False,
    )
    (tmp_path / 'cli.log').write_text(completed.stdout + completed.stderr, encoding='utf-8')
    assert completed.returncode == (0 if results[1].run_status['converged'] else 2), completed.stderr
    cli = load_result(tmp_path / 'cli-result.h5')
    assert cli.run_status == results[1].run_status
    for k in cli.fields:
        np.testing.assert_array_equal(cli.fields[k], results[1].fields[k])
    (tmp_path / 'verdict.json').write_text(json.dumps(dict(
        execution='completed', original_loaded_cli_fields_exact=True, config_snapshot_empty=True,
        preparation_forbidden=True, lut_accuracy_qualified=False,
        run_status=mutable_data(results[1].run_status), qualification=mutable_data(reports[1].qualification)), indent=2) + '\n')
