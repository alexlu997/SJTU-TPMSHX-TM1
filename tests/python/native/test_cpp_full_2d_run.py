"""Complete 2D results retain their state across native and process boundaries."""
from collections.abc import Mapping
from dataclasses import replace
import subprocess
import sys
import threading

import numpy as np
import pytest

from tm1.run_control.cancellation import CancelledError
from tm1.data_types.solver_checkpoint import SolverCheckpoint
from tm1.file_io.case_io import load_case, save_case
from tm1.file_io.result_io import load_result
from tm1.file_io.solver_checkpoint_io import (
    save_solver_checkpoint, load_solver_checkpoint, load_checkpoint_case)
from tm1.postprocess.api import evaluate
from tm1.physical_models.envelope import R_AIR_DEFAULT
from tm1.preprocess.api import prepare_case
from tm1.solvers.full_2d import run_case
from tm1.solvers.api import run_case as run_public_case
from tests.python.native import test_cpp_full_2d as public
from tests.python.native import test_cpp_full_3d as spatial
from tests.python.native.test_cpp_full_3d import _exact_resume_values
from tests.python.native.test_full_2d import configuration
from tests.python.native.shared_library import library_path
from tests.python.native.stage_interception import TABLES, run_stage, stage_control

native_path = spatial.native_path
ROOT = public.ROOT
COUNT = 'state.result.outer_history.size'
FORMAT = 'full_2d_continuation_v1'


class PauseCheckpoint(Exception):
    pass


def case(route):
    mode = 'true_h' if route.startswith('temperature_') else route
    config = configuration(mode=mode, outer=3, partial=not route.startswith('temperature_'))
    if route.startswith('temperature_'):
        config = replace(config, solver=replace(config.solver, enthalpy_algorithm=route))
    return prepare_case(config, case_id='full2d-checkpoint-'+route)


def raw(saved_case, control=None, **options):
    """Return the raw native capture of one saved-stage run."""
    return run_stage(saved_case, control, **options).native


def compare_result(actual, expected):
    for key in ('grid', 'fields', 'boundary_fluxes', 'pressure_evidence', 'run_status', 'field_metadata'):
        _exact_resume_values(getattr(actual, key), getattr(expected, key), key)
    _exact_resume_values({k: v for k, v in actual.metadata.items() if k != 'continuation'}, expected.metadata)


@pytest.mark.parametrize('route', ['temperature', 'model_h', 'true_h', 'temperature_sou'])
def test_full_2d_checkpoint_hdf5_round_trip(tmp_path, route):
    prepared = case(route)
    case_path = save_case(prepared, tmp_path/'case.h5')
    paths = {cut: tmp_path/f'checkpoint-{cut}.h5' for cut in (0, 1, 'final')}
    captured = set()

    def save_at_boundary(state):
        cut = 'final' if int(state['state.phase'][0]) == 2 else int(state[COUNT][0])
        if cut not in paths or cut in captured:
            return
        saved = SolverCheckpoint(str(case_path), prepared.case_id, prepared.model_refs, state, FORMAT)
        save_solver_checkpoint(saved, paths[cut])
        state['state.result.thermal.temperature.0'][0] = -1.
        assert saved.native_state['state.result.thermal.temperature.0'][0] > 0.
        captured.add(cut)

    expected = run_case(prepared, stage_control(), checkpoint=save_at_boundary)
    assert captured == paths.keys()
    for path in paths.values():
        saved = load_solver_checkpoint(path)
        assert saved.native_state['control.flow.gas_constant'][0] == R_AIR_DEFAULT
        actual = run_case(load_checkpoint_case(saved), stage_control(), resume_state=saved.native_state)
        compare_result(actual, expected)
        assert actual.metadata['continuation']['completed_outer_steps'] == saved.native_state[COUNT][0]
        assert actual.metadata['continuation']['format'] == FORMAT


@pytest.mark.parametrize('damage', ['build', 'input', 'control', 'type', 'size', 'unknown', 'missing',
                                    'thermal', 'geometry', 'phase', 'nonfinite', 'premature_finish',
                                    'different_exit', 'thermal_mode', 'previous'])
def test_full_2d_checkpoint_rejects_damaged_fields(damage):
    prepared = case('model_h')
    saved = {}
    def pause(state):
        if int(state[COUNT][0]) == (0 if damage == 'premature_finish' else 1):
            saved.update(state)
            raise PauseCheckpoint
    with pytest.raises(PauseCheckpoint):
        raw(prepared, checkpoint=pause)
    if damage == 'build':
        saved['build'] = 'another-build'
    elif damage == 'input':
        saved['input.sides.0.inlet_velocity'][0] *= 1.01
    elif damage == 'control':
        saved['control.outer_iterations'][0] += 1
    elif damage == 'type':
        saved['state.previous.0'] = saved['state.previous.0'].astype(np.float32)
    elif damage == 'size':
        saved['state.previous.0'] = saved['state.previous.0'][:-1].copy()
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
        saved['state.result.outer_converged'][0] = 1
    elif damage == 'different_exit':
        saved['state.result.cancelled'][0] = 1
    elif damage == 'thermal_mode':
        saved['state.result.thermal.result.index'][0] = 2
    elif damage == 'nonfinite':
        saved['state.previous.0'][0] = np.nan
    elif damage == 'previous':
        saved['state.previous.0'][0] += .1
    else:
        del saved['state.previous.0']
    with pytest.raises((ValueError, TypeError), match='state|continuation'):
        raw(prepared, resume_state=saved)


CHILD = r"""
import os
import sys
from tm1.run_control.module_ports import RunControl
from tm1.data_types.solver_checkpoint import SolverCheckpoint
from tm1.file_io.case_io import load_case
from tm1.file_io.result_io import save_result
from tm1.file_io.solver_checkpoint_io import (
    load_solver_checkpoint, save_solver_checkpoint, load_checkpoint_case)
from tm1.solvers.api import run_case
mode, case_path, saved_path, result_path, library, tables = sys.argv[1:]
control = RunControl(backend='cpp', native_library=library, native_table_directory=tables)
if mode == 'interrupt':
    case = load_case(case_path)
    def stop(state):
        if int(state['state.result.outer_history.size'][0]) == 1:
            saved = SolverCheckpoint(case_path, case.case_id, case.model_refs, state, 'full_2d_continuation_v1')
            save_solver_checkpoint(saved, saved_path)
            os._exit(23)
    run_case(case, control, checkpoint=stop)
    raise RuntimeError('checkpoint boundary was not reached')
saved = load_solver_checkpoint(saved_path)
result = run_case(load_checkpoint_case(saved), control, resume_state=saved.native_state)
assert not any(name.startswith('tm1.cpp_interface.solver_library.full_2d') for name in sys.modules)
save_result(result, result_path)
"""


@pytest.mark.parametrize('route', ['temperature', 'model_h', 'true_h', 'temperature_sou'])
def test_full_2d_checkpoint_continues_after_process_exit(native_path, tmp_path, route):
    if route == 'model_h':
        config = configuration(mode='model_h', outer=3)
        config = replace(config, solver=replace(config.solver, model_h_max_iterations=17,
            model_h_temperature_tol_K=1e-5, model_h_q_relative_tol=1e-8, simple_velocity_relaxation=.35))
        prepared = prepare_case(config, case_id='full2d-checkpoint-model_h-controls')
    else:
        prepared = case(route)
    case_path = save_case(prepared, tmp_path/'case.h5')
    saved_path, result_path = tmp_path/'checkpoint.h5', tmp_path/'result.h5'
    runtime = spatial.control(native_path)
    arguments = [str(case_path), str(saved_path), str(result_path), str(native_path), runtime.native_table_directory]
    stopped = subprocess.run([sys.executable, '-c', CHILD, 'interrupt', *arguments],
                             cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert stopped.returncode == 23, stopped.stderr
    assert not result_path.exists()
    saved = load_solver_checkpoint(saved_path)
    assert saved.native_state[COUNT][0] == 1
    if route == 'model_h':
        assert saved.native_state['control.model_h_iterations.max_iterations'][0] == 17
        assert saved.native_state['control.flow.alpha_velocity'][0] == .35
    finished = subprocess.run([sys.executable, '-c', CHILD, 'resume', *arguments],
                              cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert finished.returncode == 0, finished.stderr
    actual, expected = load_result(result_path), run_public_case(prepared, runtime)
    compare_result(actual, expected)
    if route == 'model_h':
        assert actual.metadata['simple_velocity_relaxation'] == .35
        assert all(row['settings']['max_iterations'] == 17 for row in actual.metadata['model_h_iterations']['records'])
    actual_metrics, expected_metrics = evaluate(actual), evaluate(expected)
    for key, metric in expected_metrics.metrics.items():
        assert actual_metrics.metrics[key].status == metric.status
        _exact_resume_values(actual_metrics.metrics[key].value, metric.value, key)


def test_checkpoint_rejects_other_dimension_in_the_same_library(native_path):
    from tm1.solvers.full_3d import run_case as run_spatial
    prepared = case('model_h')
    planar_state, spatial_state = {}, {}
    def pause_planar(state):
        planar_state.update(state)
        raise PauseCheckpoint
    def pause_spatial(state):
        spatial_state.update(state)
        raise PauseCheckpoint
    spatial_case = spatial.case(cap=3)
    with pytest.raises(PauseCheckpoint):
        run_case(prepared, spatial.control(native_path), checkpoint=pause_planar)
    with pytest.raises(PauseCheckpoint):
        run_spatial(spatial_case, spatial.control(native_path), checkpoint=pause_spatial)
    assert planar_state['build'] == spatial_state['build']
    with pytest.raises(ValueError, match='state|continuation'):
        run_case(prepared, spatial.control(native_path), resume_state=spatial_state)
    with pytest.raises(ValueError, match='state|continuation'):
        run_spatial(spatial_case, spatial.control(native_path), resume_state=planar_state)


def inner_case(route, *, simple=40):
    eos = route in ('true_h', 'temperature_sou')
    cfg = configuration(mode='true_h' if eos else route, outer=2, simple_max=simple, partial=not eos)
    settings = (dict(ltne_enthalpy_outer=12, ltne_enthalpy_nsweep=3,
                     enthalpy_algorithm=route if route.startswith('temperature_') else 'temperature_sou')
                if eos else dict(model_h_max_iterations=8, model_h_temperature_tol_K=1e-12,
                                 model_h_q_relative_tol=1e-12))
    cfg = replace(cfg, solver=replace(cfg.solver, Nx=4, Ny=3 if eos else 6, **settings))
    return prepare_case(cfg, case_id='full2d-inner-'+route)


def inner_position(state):
    prefix = 'state.thermal.value.'
    owner = 'model_h' if state[prefix+'model_h.present'][0] else 'enthalpy'
    prefix += owner+'.value.'
    return int(state[prefix+'result.iterations'][0])


def compare_native(actual, expected):
    actual.pop('continuation')
    _exact_resume_values(actual, expected)


@pytest.mark.parametrize('route', ['temperature', 'model_h', 'true_h', 'temperature_sou'])
@pytest.mark.parametrize('after_update', [False, True])
def test_inner_thermal_checkpoint_keeps_complete_result(route, after_update):
    prepared = inner_case(route)
    expected = raw(prepared)
    saved = {}
    def pause(state):
        if state['state.phase'][0] == 7 and bool(inner_position(state)) == after_update:
            saved.update(state)
            raise PauseCheckpoint
    with pytest.raises(PauseCheckpoint):
        raw(prepared, checkpoint=pause)
    assert saved['format'][0] == 2
    compare_native(raw(prepared, resume_state=saved), expected)


@pytest.mark.parametrize('route', ['temperature', 'model_h'])
@pytest.mark.parametrize('position', [0, 1, 2])
def test_inner_refinement_checkpoint_keeps_complete_result(route, position):
    prepared = inner_case(route)
    expected = raw(prepared)
    saved = {}
    def pause(state):
        if state['state.phase'][0] == 8 and inner_position(state) >= position:
            saved.update(state)
            raise PauseCheckpoint
    with pytest.raises(PauseCheckpoint):
        raw(prepared, checkpoint=pause)
    fine = 'state.result.refined.value.'
    assert saved[fine+'thermal.mass_x.0'].size > saved['state.result.thermal.mass_x.0'].size
    assert saved[fine+'thermal.temperature.0'].size == 4*saved['state.result.thermal.temperature.0'].size
    compare_native(raw(prepared, resume_state=saved), expected)
    # Step-1 checkpoint + double restore at refinement_boundary must advance exactly one step from cutpoint and finish bit-exact.
    resumed_snap = {}
    def snap_next_step(state):
        resumed_snap.update(state)
        raise PauseCheckpoint
    with pytest.raises(PauseCheckpoint):
        raw(prepared, resume_state=saved, checkpoint=snap_next_step)
    assert resumed_snap['state.phase'][0] == saved['state.phase'][0] == 8
    assert inner_position(resumed_snap) == inner_position(saved) + 1
    compare_native(raw(prepared, resume_state=resumed_snap), expected)


def test_refinement_checkpoint_rejects_impossible_completed_outer_history():
    """Flipping thermal_converged or violating thermal_residual < tol on completed outer_history must be rejected."""
    cfg = configuration(mode='model_h', outer=10)
    cfg = replace(cfg, solver=replace(cfg.solver, Nx=4, Ny=6, model_h_max_iterations=100))
    prepared = prepare_case(cfg, case_id='full2d-impossible-history')
    saved = {}
    def pause(state):
        if state['state.phase'][0] == 8 and inner_position(state) >= 1:
            saved.update(state)
            raise PauseCheckpoint
    with pytest.raises(PauseCheckpoint):
        raw(prepared, checkpoint=pause)
    assert int(saved['state.result.outer_history.0.thermal_converged'][0]) == 1
    assert int(saved['state.result.outer_history.0.thermal_iterations'][0]) < 100
    tol = float(saved['state.result.outer_history.0.model_h_iterations.value.temperature_tolerance'][0])
    assert float(saved['state.result.outer_history.0.thermal_residual'][0]) < tol

    bad_flag = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in saved.items()}
    bad_flag['state.result.outer_history.0.thermal_converged'][0] = 0
    with pytest.raises(ValueError, match='continuation|unconverged|history'):
        raw(prepared, resume_state=bad_flag)

    # Residual equal to tolerance (== tol) and above tolerance (5.0 K) must both be rejected on a converged entry.
    for bad_res in (tol, 5.0):
        bad = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in saved.items()}
        bad['state.result.outer_history.0.thermal_residual'][0] = bad_res
        with pytest.raises(ValueError, match='continuation|converged|history'):
            raw(prepared, resume_state=bad)


def _assert_exact_bytes(actual, expected, path=''):
    if isinstance(expected, Mapping):
        assert isinstance(actual, Mapping) and actual.keys() == expected.keys(), path
        for key in expected:
            _assert_exact_bytes(actual[key], expected[key], f'{path}/{key}')
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected) and len(actual) == len(expected), path
        for i, (a, b) in enumerate(zip(actual, expected)):
            _assert_exact_bytes(a, b, f'{path}[{i}]')
    elif isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray), path
        assert actual.dtype == expected.dtype and actual.shape == expected.shape, path
        assert actual.tobytes() == expected.tobytes(), path
    else:
        assert type(actual) is type(expected), f'{path}: type {type(actual)} != {type(expected)}'
        if isinstance(expected, float):
            assert np.float64(actual).tobytes() == np.float64(expected).tobytes(), path
        else:
            assert actual == expected, path


def _synthetic_high_pe_2d_water_air_config(water_u_mps: float):
    from tm1.data_types.compute_config import ComputeConfig
    cfg = ComputeConfig.from_json(ROOT / 'examples/three_module/air_2d.json')
    return replace(
        cfg,
        geometry=replace(cfg.geometry, k_s_W_mK=2.5, L_dom_m=0.18, H_dom_m=0.04),
        fluid_A=replace(cfg.fluid_A, u_mps=24.0, T_in_K=380.0, P_in_Pa=3.0e5),
        fluid_B=replace(cfg.fluid_B, type='water', u_mps=water_u_mps, T_in_K=310.0, P_in_Pa=1.2e5),
        bc_B=replace(cfg.bc_B, in_ctr=0.15, in_w=0.04, out_ctr=0.03, out_w=0.04, uniform_inlet_2d=True),
        solver=replace(cfg.solver, Nx=80, Ny=24),
        flags=replace(cfg.flags, port_wall_refine=True),
    )


def test_synthetic_2d_high_pe_water_air_exceeds_legacy_400_cap():
    """Synthetic public 2D side-port water-air case (0.24 m/s, fails legacy 400 cap with FloatingPointError) converges cleanly."""
    prepared = prepare_case(_synthetic_high_pe_2d_water_air_config(0.24), case_id='full2d-high-pe-past-400')
    res = run_case(prepared, stage_control(cpu_threads=2))
    assert res.run_status['converged'] is True
    fine_recs = [r for r in res.metadata['model_h_iterations']['records'] if r['stage'] == 'refined_thermal']
    assert len(fine_recs) == 1
    fine_rec = fine_recs[0]
    assert int(fine_rec['max_step_krylov_steps']) > 400, (
        f"expected synthetic 0.24 m/s 2D regression to exceed legacy 400-step cap: {fine_rec['linear_steps']}"
    )
    assert any(st['rebuild_reason'] == 'slow_prev' for st in fine_rec['linear_steps'])


def test_natural_2d_water_fine_slow_step_hdf5_relocated_cross_thread_resume(tmp_path):
    """Synthetic 2D side-port water-air fine solve (0.25 m/s, >360 Krylov -> slow_prev with post-rebuild step) survives relocated HDF5 cross-thread restore byte-for-byte."""
    prepared = prepare_case(_synthetic_high_pe_2d_water_air_config(0.25), case_id='full2d-natural-slow-step-water')
    expected = run_case(prepared, stage_control(cpu_threads=2))
    assert expected.run_status['converged'] is True
    fine_recs = [r for r in expected.metadata['model_h_iterations']['records'] if r['stage'] == 'refined_thermal']
    assert len(fine_recs) == 1
    fine_rec = fine_recs[0]
    expected_fine_outer = int(expected.run_status['outer_index'])
    assert (fine_rec['outer_index'], fine_rec['attempt'], fine_rec['stage']) == (expected_fine_outer, 0, 'refined_thermal')
    assert expected.boundary_fluxes['fine']['model_h_balance']['outer_index'] == expected_fine_outer
    slow_steps = [st for st in fine_rec['linear_steps'] if st['krylov_steps'] > 360]
    assert slow_steps, f"expected natural >360 Krylov step in synthetic 2D fine solve: {fine_rec['linear_steps']}"
    cut_step = int(slow_steps[0]['newton_step'])
    assert len(fine_rec['linear_steps']) > cut_step
    assert fine_rec['linear_steps'][cut_step]['rebuild_reason'] == 'slow_prev'

    saved = {}
    def pause_at_slow(state):
        if state['state.phase'][0] == 8 and inner_position(state) == cut_step:
            saved.update(state)
            raise PauseCheckpoint
    with pytest.raises(PauseCheckpoint):
        run_case(prepared, stage_control(cpu_threads=2), checkpoint=pause_at_slow)
    ilut_key = 'state.thermal.value.model_h.value.iteration.ilut_state'
    assert int(saved[ilut_key][0]) == 2  # needs_rebuild after natural >360 Krylov step

    orig_dir, reloc_dir = tmp_path / 'orig', tmp_path / 'relocated'
    orig_dir.mkdir(); reloc_dir.mkdir()
    case_path = save_case(prepared, orig_dir / 'case.h5')
    ckpt_path = orig_dir / 'checkpoint.h5'
    save_solver_checkpoint(SolverCheckpoint(str(case_path), prepared.case_id, prepared.model_refs, saved, FORMAT), ckpt_path)
    reloc_case = reloc_dir / 'case.h5'
    reloc_ckpt = reloc_dir / 'checkpoint.h5'
    reloc_case.write_bytes(case_path.read_bytes())
    reloc_ckpt.write_bytes(ckpt_path.read_bytes())
    case_path.unlink(); ckpt_path.unlink()

    loaded = load_solver_checkpoint(reloc_ckpt)
    reloc_prepared = load_case(reloc_case)
    assert int(loaded.native_state['state.phase'][0]) == 8
    assert inner_position(loaded.native_state) == cut_step
    assert int(loaded.native_state[ilut_key][0]) == 2
    # Advancing one step after relocated cross-thread restore must land on cut_step + 1 with slow_prev rebuild (ilut_state=1).
    next_snap = {}
    def snap_after_slow_rebuild(state):
        next_snap.update(state)
        raise PauseCheckpoint
    with pytest.raises(PauseCheckpoint):
        run_case(reloc_prepared, stage_control(cpu_threads=1), resume_state=loaded.native_state, checkpoint=snap_after_slow_rebuild)
    assert int(next_snap['state.phase'][0]) == 8 and inner_position(next_snap) == cut_step + 1 and int(next_snap[ilut_key][0]) == 1

    resumed = run_case(reloc_prepared, stage_control(cpu_threads=1), resume_state=next_snap)
    for key in ('Ta', 'Tb', 'Ts', 'P_report_A', 'P_report_B'):
        _assert_exact_bytes(resumed.fields[key], expected.fields[key], f'fields/{key}')
    for key in ('mass_A', 'mass_B'):
        _assert_exact_bytes(resumed.boundary_fluxes[key], expected.boundary_fluxes[key], f'bf/{key}')
    _assert_exact_bytes(resumed.pressure_evidence, expected.pressure_evidence, 'pressure_evidence')
    for key in ('Ta', 'Tb', 'Ts'):
        _assert_exact_bytes(np.asarray(resumed.boundary_fluxes['fine'][key]),
                            np.asarray(expected.boundary_fluxes['fine'][key]), f'fine/{key}')
    _assert_exact_bytes(resumed.boundary_fluxes['fine']['energy'], expected.boundary_fluxes['fine']['energy'], 'fine/energy')
    assert resumed.metadata['model_h_iterations'] == expected.metadata['model_h_iterations']


@pytest.mark.parametrize('outer', [0, 1])
@pytest.mark.parametrize('iteration', [0, 1, 7])
def test_inner_flow_checkpoint_keeps_complete_result(outer, iteration):
    prepared = inner_case('model_h')
    expected = raw(prepared)
    saved = {}
    def pause(state):
        if (state['state.phase'][0] == 6 and state[COUNT][0] == outer
                and state['state.flow.value.0.iteration.value.result.iterations'][0] == iteration):
            saved.update(state)
            raise PauseCheckpoint
    with pytest.raises(PauseCheckpoint):
        raw(prepared, checkpoint=pause)
    if outer:
        assert saved['state.flow.value.0.flow.pressure_iterations.size'][0] > 0
    compare_native(raw(prepared, resume_state=saved), expected)


def test_inner_flow_keeps_two_workers_and_original_callback_positions():
    prepared = inner_case('model_h')
    barrier = threading.Barrier(2, timeout=5)
    identifiers = {(outer, side): set() for outer in range(2) for side in 'AB'}
    positions = {key: [] for key in identifiers}
    outer = 0
    def outer_iteration(index, total):
        nonlocal outer
        outer = index
    def residual(side, iteration, value):
        identifiers[outer, side].add(threading.get_ident())
        positions[outer, side].append(iteration)
        if iteration == 1:
            barrier.wait()
    actual = raw(prepared, replace(stage_control(), residual=residual, outer_iteration=outer_iteration),
                                 checkpoint=lambda state: None)
    assert all(len(ids) == 1 for ids in identifiers.values())
    assert all(identifiers[i, 'A'].isdisjoint(identifiers[i, 'B']) for i in range(2))
    expected_positions = {key: [] for key in identifiers}
    def reference_residual(side, iteration, value):
        expected_positions[outer, side].append(iteration)
    expected = raw(prepared,
        replace(stage_control(), residual=reference_residual, outer_iteration=outer_iteration))
    assert positions == expected_positions
    assert all(value[0] == 1 for value in positions.values())
    _exact_resume_values(actual, expected)


@pytest.mark.parametrize('damage', ['flow_budget', 'flow_monitor', 'flow_previous', 'flow_field',
    'flow_shared_field', 'flow_geometry', 'flow_owner', 'flow_acceleration',
    'flow_acceleration_extent', 'flow_acceleration_budget', 'thermal_owner', 'thermal_field',
    'thermal_shared_field', 'thermal_budget', 'thermal_ilut_state', 'thermal_factor_nnz_zero',
    'thermal_mid_budget_301', 'thermal_over_1200', 'thermal_settings', 'thermal_input',
    'fine_grid', 'fine_port', 'fine_factor_nnz_zero', 'fine_factor_nnz_mismatch', 'fine_stop_reason'])
def test_inner_checkpoint_rejects_damaged_iteration(damage):
    prepared = inner_case('model_h')
    need_pos = 2 if damage == 'fine_factor_nnz_mismatch' else 1
    saved = {}
    def pause(state):
        phase = 6 if damage.startswith('flow') else 8 if damage.startswith('fine') else 7
        if state['state.phase'][0] != phase:
            return
        position = state['state.flow.value.0.iteration.value.result.iterations'][0] if phase == 6 else inner_position(state)
        if position >= need_pos:
            saved.update(state)
            raise PauseCheckpoint
    with pytest.raises(PauseCheckpoint):
        raw(prepared, checkpoint=pause)
    flow = 'state.flow.value.0.'
    thermal = 'state.thermal.value.model_h.value.'
    if damage == 'flow_acceleration':
        saved['state.flow.value.1.iteration.value.pressure_scale'][0] = 0.
    elif damage == 'flow_acceleration_extent':
        saved['state.flow.value.1.iteration.value.acceleration.x.0'] = np.empty(0)
    elif damage == 'flow_acceleration_budget':
        saved['state.flow.value.1.iteration.value.result.acceleration_attempts'][0] = 100
    elif damage == 'flow_budget':
        saved[flow+'iteration.value.result.iterations'][0] = 40
    elif damage == 'flow_monitor':
        saved[flow+'iteration.value.convergence.streak'][0] = 100
    elif damage == 'flow_previous':
        saved[flow+'iteration.value.convergence.previous.0'] = np.empty(0)
    elif damage == 'flow_field':
        saved[flow+'flow.density'][0] = np.nan
    elif damage == 'flow_shared_field':
        saved[flow+'iteration.value.fields.0'] = saved[flow+'flow.u'].copy()
    elif damage == 'flow_geometry':
        saved[flow+'flow.epsilon'][0] *= .9
    elif damage == 'flow_owner':
        saved[flow+'iteration.present'][0] = 0
    elif damage == 'thermal_owner':
        saved['state.thermal.value.model_h.present'][0] = 0
    elif damage == 'thermal_field':
        saved['state.result.thermal.temperature.0'][0] = np.nan
    elif damage == 'thermal_shared_field':
        saved[thermal+'iteration.temperature.0'] = saved['state.result.thermal.temperature.0'].copy()
    elif damage == 'thermal_budget':
        saved[thermal+'result.iterations'][0] = 99999
    elif damage == 'thermal_ilut_state':
        saved[thermal+'iteration.ilut_state'][0] = 9
    elif damage in ('thermal_factor_nnz_zero', 'fine_factor_nnz_zero'):
        saved[thermal+'result.linear_steps.0.factor_nnz'][0] = 0
    elif damage == 'fine_factor_nnz_mismatch':
        saved[thermal+'result.linear_steps.1.factor_nnz'][0] += 1
    elif damage == 'fine_stop_reason':
        saved[thermal+'result.stop'][0] = 0
    elif damage == 'thermal_mid_budget_301':
        saved[thermal+'result.linear_steps.0.krylov_steps'][0] = 301
        saved[thermal+'result.linear_steps.0.rebuilt'][0] = 0
        saved[thermal+'result.linear_steps.0.rebuild_reason'][0] = 0
        saved[thermal+'iteration.total_krylov_steps'][0] = 301
        saved[thermal+'iteration.max_step_krylov_steps'][0] = 301
        saved[thermal+'result.total_krylov_steps'][0] = 301
        saved[thermal+'result.max_step_krylov_steps'][0] = 301
    elif damage == 'thermal_over_1200':
        saved[thermal+'result.linear_steps.0.krylov_steps'][0] = 1201
        saved[thermal+'iteration.total_krylov_steps'][0] = 1201
        saved[thermal+'iteration.max_step_krylov_steps'][0] = 1201
        saved[thermal+'result.total_krylov_steps'][0] = 1201
        saved[thermal+'result.max_step_krylov_steps'][0] = 1201
    elif damage == 'thermal_settings':
        saved['state.result.thermal.model_h_iterations.value.max_iterations'][0] += 1
    elif damage == 'thermal_input':
        saved['state.result.thermal.pressure.0'][0] += 1.
    elif damage == 'fine_grid':
        saved['state.result.refined.value.dx'][0] *= .99
    else:
        saved['state.result.refined.value.inlet_profile.0'][0] += .1
    with pytest.raises(ValueError, match='state|continuation|SIMPLE|model-h|ILUT|monitor|range|iteration|linear'):
        raw(prepared, resume_state=saved)


@pytest.mark.parametrize('phase', [6, 7, 8])
def test_inner_cancel_keeps_last_complete_boundary(phase):
    prepared = inner_case('model_h')
    saved = {}
    cancel = False
    def checkpoint(state):
        nonlocal cancel
        assert not cancel
        saved.clear()
        saved.update(state)
        if state['state.phase'][0] == phase:
            position = state['state.flow.value.0.iteration.value.result.iterations'][0] if phase == 6 else inner_position(state)
            cancel = position > 0
    with pytest.raises(CancelledError):
        raw(prepared, replace(stage_control(), cancel_check=lambda: cancel), checkpoint=checkpoint)
    assert saved['state.phase'][0] == phase
    compare_native(raw(prepared, resume_state=saved), raw(prepared))


INNER_CHILD = r"""
import os
import sys
from tm1.run_control.module_ports import RunControl
from tm1.data_types.solver_checkpoint import SolverCheckpoint
from tm1.file_io.case_io import load_case
from tm1.file_io.result_io import save_result
from tm1.file_io.solver_checkpoint_io import load_solver_checkpoint, save_solver_checkpoint, load_checkpoint_case
from tm1.solvers.full_2d import run_case
from tests.python.native.test_cpp_full_2d_run import inner_position
mode, target, case_path, saved_path, result_path, library, tables = sys.argv[1:]
control = RunControl(backend='cpp', native_library=library, native_table_directory=tables)
if mode == 'interrupt':
    case = load_case(case_path)
    def stop(state):
        if state['state.phase'][0] != int(target):
            return
        position = state['state.flow.value.0.iteration.value.result.iterations'][0] if target == '6' else inner_position(state)
        if position >= (7 if target == '6' else 1):
            saved = SolverCheckpoint(case_path, case.case_id, case.model_refs, state, 'full_2d_continuation_v1')
            save_solver_checkpoint(saved, saved_path)
            os._exit(23)
    run_case(case, control, checkpoint=stop)
    raise RuntimeError('inner checkpoint boundary was not reached')
saved = load_solver_checkpoint(saved_path)
save_result(run_case(load_checkpoint_case(saved), control, resume_state=saved.native_state), result_path)
"""


@pytest.mark.parametrize('phase,route', [(6, 'model_h'), (6, 'true_h'), (7, 'temperature'), (7, 'model_h'),
    (7, 'true_h'), (7, 'temperature_sou'), (8, 'temperature'), (8, 'model_h')])
def test_inner_checkpoint_continues_after_process_exit(tmp_path, phase, route):
    prepared = inner_case(route)
    case_path = save_case(prepared, tmp_path/'case.h5')
    saved_path, result_path = tmp_path/'checkpoint.h5', tmp_path/'result.h5'
    arguments = [str(phase), str(case_path), str(saved_path), str(result_path), str(library_path()), str(TABLES)]
    stopped = subprocess.run([sys.executable, '-c', INNER_CHILD, 'interrupt', *arguments],
                             cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert stopped.returncode == 23, stopped.stderr
    assert not result_path.exists()
    saved = load_solver_checkpoint(saved_path)
    assert saved.native_state['state.phase'][0] == phase
    assert saved.native_state['format'][0] == 2
    if phase == 6:
        prefix = 'state.flow.value.1.iteration.value.'
        assert saved.native_state[prefix+'acceleration.x.size'][0] >= 2
        assert saved.native_state[prefix+'result.acceleration_attempts'][0] > 0
    finished = subprocess.run([sys.executable, '-c', INNER_CHILD, 'resume', *arguments],
                              cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert finished.returncode == 0, finished.stderr
    actual, expected = load_result(result_path), run_case(prepared, stage_control())
    compare_result(actual, expected)
    actual_metrics, expected_metrics = evaluate(actual), evaluate(expected)
    for name, metric in expected_metrics.metrics.items():
        value = actual_metrics.metrics[name]
        assert value.status == metric.status
        _exact_resume_values(value.value, metric.value, name)


@pytest.mark.parametrize('cut', ['completed_side', 'confirmation'])
def test_inner_flow_keeps_each_side_position(cut):
    prepared = inner_case('model_h', simple=400)
    expected = raw(prepared)
    saved = {}
    def pause(state):
        if state['state.phase'][0] != 6:
            return
        active = [bool(state[f'state.flow.value.{side}.iteration.present'][0]) for side in (0, 1)]
        selected = (active[0] != active[1] if cut == 'completed_side' else any(
            active[side] and state[f'state.flow.value.{side}.iteration.value.convergence.streak'][0] > 0
            for side in (0, 1)))
        if selected:
            saved.update(state)
            raise PauseCheckpoint
    with pytest.raises(PauseCheckpoint):
        raw(prepared, checkpoint=pause)
    compare_native(raw(prepared, resume_state=saved), expected)
