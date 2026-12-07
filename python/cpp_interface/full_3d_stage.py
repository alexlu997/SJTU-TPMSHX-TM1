"""Run a saved 3D volume in the selected solver extension and detach its results."""
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from tm1.data_types.solver_fields import FULL_SOLVER_FIELDS
from tm1.run_control.diagnostics import record_value
from . import extensions
from ._native_diagnostics import native_error
from .solver_library import saved_volume, stage_capture

__all__ = ['StageDriver', 'run_stage']

_FINISHING_NAMES = (
    *[f'{side} strict {metric} < 1 %' for side in ('A', 'B') for metric in ('global', 'cellmax')],
    'full-volume LTNE source balance < 1 %',
    'physical boundary data complete',
)
_FLOW_FACE_AXES = (('u', 0), ('v', 1), ('w', 2))


def _call(module, operation, fn, *args):
    try:
        return fn(*args)
    except module.VolumeError as error:
        problem = native_error('solver', operation, *error.args)
    raise problem


class StageDriver:
    def __init__(self, library, *, table_directory=None):
        path = Path(library)
        if not path.is_absolute():
            raise ValueError('native full 3D library must be an absolute path')
        if table_directory is not None and not Path(table_directory).is_absolute():
            raise ValueError('native full 3D table directory must be an absolute path')
        self.path = path.resolve(strict=True)
        self.module = extensions.load('solver', self.path).module
        try:
            self.run_type = self.module.Run3D
        except AttributeError as error:
            raise ValueError('native solver lacks Run3D; rebuild the solver extension') from error
        self.table_directory = None if table_directory is None else str(table_directory)

    def mesh_shape(self, case):
        return saved_volume.mesh_shape(case, self.module)


def _callbacks(control):
    def cancelled():
        return control.cancel_check is not None and bool(control.cancel_check())

    def progress(percent):
        control.report_progress(int(percent))

    def outer(done, total):
        if control.iteration is not None:
            control.iteration(f'outer {done}/{total}')
        if control.outer_iteration is not None:
            control.outer_iteration(done, total)

    return cancelled, progress, outer


def _copy(value, shape=None):
    if value is None:
        return None
    out = value.copy()
    return out if shape is None else out.reshape(shape)


def _finishing_checks(rows):
    return [dict(iterations=iterations, gates=[(name, bool(flag)) for name, flag in zip(_FINISHING_NAMES, gates)])
            for iterations, gates in rows]


def _require_completed(capture, operation):
    stop = capture['stop']
    if stop == 2:
        cancelled_error = native_error('solver', operation, 0, 'compute cancelled by user', stop=stop)
        cancelled_error.coarse_bootstrap_trace = capture['bootstrap']
        raise cancelled_error
    if stop not in (0, 1):
        raise RuntimeError('invalid native full 3D exit')


def copy_result(capture, case, shape, cpu_threads, *, emit_audit):
    """Build the portable 3D stage records from detached native buffers."""
    report = json.loads(capture['report'])
    report['effective_settings'] = record_value(report['effective_settings'])
    evidence = capture['evidence']
    fields = dict(evidence['fields'])
    if unknown := fields.keys() - FULL_SOLVER_FIELDS:
        raise ValueError(f'Unknown field names in the full 3D solver result: {sorted(unknown)}')
    fields['K_ss'] = np.asarray(case.design_fields['K_ss'])
    declarations = {
        name: dict(unit=meta[0], state=meta[1], axes=('x', 'y', 'z'), location='cell')
        for name, meta in evidence['field_metadata'].items()
    }
    raw_summary = capture['summary']
    audit_outlet = [
        None if value is None else _copy(value, (len(capture['flow'][i]['widths'][0]), len(capture['flow'][i]['widths'][2])))
        for i, value in enumerate(raw_summary['audit_outlet'])
    ]
    summary = dict(raw_summary, audit_outlet=audit_outlet)
    entry_version = 5
    detached = {
        key: capture[key]
        for key in (
            'stop', 'converged', 'simple_ok', 'thermal_ok', 'outer_ok', 'finite_fields', 'envelope_ok',
            'post_after_last_thermal', 'pressure_drop', 'outlet_temperature', 'inlet_mass', 'duty',
            'solid_exchange', 'interior_exchange', 'physical_mass_in', 'physical_mass_out', 'mass_imbalance',
            'inlet_cp', 'energy_imbalance', 'interior_duty', 'interior_imbalance', 'enthalpy_imbalance',
            'simple_failures', 'warnings', 'envelope_reasons',
        )
    }
    detached['mode'] = ('temperature', 'model_h', 'true_h')[capture['thermal_mode']]
    detached['outer_index'] = capture['thermal_outer_index']
    detached['stage_fields'] = (fields, declarations)
    detached['enthalpy'] = tuple([_copy(value, shape) for value in capture['enthalpy']])
    face_shapes = tuple([tuple([n + int(d == axis) for d, n in enumerate(shape)]) for axis in range(3)])
    for key in ('mass', 'face_velocity'):
        detached[key] = tuple([
            tuple([_copy(value, extent) for value, extent in zip(side, face_shapes)])
            for side in capture[key]
        ])
    detached['flow'] = []
    for raw_flow in capture['flow']:
        if raw_flow is None:
            detached['flow'].append(None)
            continue
        widths = tuple([_copy(width) for width in raw_flow['widths']])
        nx, ny, nz = fshape = tuple([len(width) for width in widths])
        flow = dict(
            widths=widths,
            pressure_reference=raw_flow['pressure_reference'],
            pressure=_copy(raw_flow['pressure'], fshape),
            inlet_opening=_copy(raw_flow['inlet_opening'], (nx, nz)),
            outlet_opening=_copy(raw_flow['outlet_opening'], (nx, nz)),
            legacy=_copy(raw_flow['legacy']),
            last=raw_flow['last'],
            pressure_iterations=raw_flow['pressure_iterations'],
            inlet_pressure=raw_flow['inlet_pressure'],
            bootstrap=raw_flow['bootstrap'],
        )
        if emit_audit:
            for name, axis in _FLOW_FACE_AXES:
                flow[name] = _copy(raw_flow[name], tuple([n + int(d == axis) for d, n in enumerate(fshape)]))
            flow['density'] = _copy(raw_flow['density'], fshape)
            flow['epsilon'] = _copy(raw_flow['epsilon'], fshape)
        detached['flow'].append(flow)
    if capture['has_model_h']:
        info = report['model_h'][0]
        faces = {'A': {}, 'B': {}}
        for label in 'AB':
            for index, name in enumerate(('x-', 'x+', 'y-', 'y+', 'z-', 'z+')):
                extent = shape[:index // 2] + shape[index // 2 + 1:]
                faces[label][name] = _copy(capture['model_h_faces'][label][name], extent)
        info['_native_model_h'] = faces
        info['energy_finishing_checks'] = _finishing_checks(capture['model_h_finishing'])
        detached['model_h'] = info
    else:
        detached['model_h'] = None
    last_settings = capture['last_settings']
    if capture['has_true_h']:
        true_h_raw = capture['true_h']
        info = stage_capture.full_enthalpy_info(true_h_raw, last_settings, entry_version)
        info['_native_state'] = dict(
            h_A=detached['enthalpy'][0],
            h_B=detached['enthalpy'][1],
            h_in_A=true_h_raw['inlet_enthalpy'][0],
            h_in_B=true_h_raw['inlet_enthalpy'][1],
            mass_flux_A=detached['mass'][0],
            mass_flux_B=detached['mass'][1],
        )
        used = [side for side, flag in zip('AB', true_h_raw['used_bicubic']) if flag]
        if used:
            info['_native_state']['enthalpy_eos'] = dict(
                algorithm='bicubic_iteration_heos_polish_v2',
                iteration_backend='BICUBIC&HEOS',
                final_backend='HEOS',
                transport_backend='HEOS',
                coolprop_version=true_h_raw['coolprop_version'],
                sides=used,
                heos_polish=bool(true_h_raw['heos_polish']),
            )
        detached['true_h'] = info
    else:
        detached['true_h'] = None
    detached['staggered'] = [
        None if item is None else dict(item, residual_cells=_copy(item['residual_cells'], shape))
        for item in capture['staggered']
    ]
    outer_settings = capture['outer_settings']
    if len(outer_settings) != len(capture['outer']):
        raise RuntimeError('native full 3D effective settings do not match the thermal history')
    detached['outer'] = []
    for index, item in enumerate(capture['outer']):
        row = {
            key: item[key]
            for key in ('outer', 'iters', 'residual', 'converged', 'coupling_converged',
                        'temperature_change', 'inlet_pressure', 'pressure_reference', 'pressure_range')
        }
        if 'coupling_startup' in item:
            row['coupling_startup'] = item['coupling_startup']
        if item['has_model_h']:
            info = report['model_h'][index + 1]
            row['energy_finishing_checks'] = _finishing_checks(item['model_h_finishing'])
            row['model_h_balance'] = dict(
                info['model_h_balance'],
                outer_index=item['outer'],
                converged=item['converged'],
                iterations=item['iters'],
            )
        if item['has_true_h']:
            row['true_h_info'] = stage_capture.full_enthalpy_info(item['true_h'], outer_settings[index], entry_version)
        detached['outer'].append(row)
    detached['nu_observations'] = {
        label: stage_capture.nu_observation(value, shape, summary['nu'][side])
        for side, (label, value) in enumerate(zip('AB', capture['nu_observations']))
    }
    detached['final_conductivity'] = tuple([_copy(value, shape) if emit_audit else None
                                            for value in capture['final_conductivity']])
    detached['final_rho_cp'] = tuple([_copy(value, shape) if emit_audit else None
                                      for value in capture['final_rho_cp']])
    if last_settings['available']:
        if detached['true_h'] is None or len(capture['energy_outer']) != len(detached['outer']):
            raise RuntimeError('native full 3D energy evidence does not match the thermal history')
        if capture['energy_available'] != 1:
            raise RuntimeError('native energy omitted final boundary evidence')
        true_h_ev = evidence['thermal']['true_h']
        version = true_h_ev['energy_algorithm_version']
        info = detached['true_h']
        stage_capture.energy_result_info(
            info, capture['energy_result'],
            temperature_tol=last_settings['temperature_update_tolerance'],
            abi=entry_version, version=version, state_update='per_side_energy_relation',
        )
        state = info['_native_state']
        for i, side in enumerate('AB'):
            state['actual_conductivity_' + side] = _copy(capture['actual_conductivity'][i], shape)
        state.update(
            energy_algorithm=info['energy_algorithm'],
            energy_algorithm_version=version,
            boundary_power={
                side: {face: arr.copy() for face, arr in s['boundary_power'].items()}
                for side, s in zip('AB', true_h_ev['sides'])
            },
            boundary_power_units='W',
            physical_boundary_complete=True,
        )
        for index, row in enumerate(detached['outer']):
            stage_capture.energy_result_info(
                row['true_h_info'], capture['energy_outer'][index],
                temperature_tol=outer_settings[index]['temperature_update_tolerance'],
                abi=entry_version, version=version, state_update='per_side_energy_relation',
            )
        detached['mode'] = 'conservative_energy'
    output = dict(
        detached=detached,
        report=report,
        resolved=capture['resolved'],
        entry_version=entry_version,
        cpu_threads=cpu_threads,
        summary=summary,
        bootstrap=capture['bootstrap'],
    )
    if detached['mode'] in ('model_h', 'temperature'):
        if 'temperature' in evidence['thermal']:
            output['temperature_evidence'] = stage_capture.stage_ledger(
                evidence['thermal'], capture['temperature_record'])
        output['native_metadata'] = dict(abi=2, algorithm=capture['algorithm'], red_black=capture['red_black'])
    _, closure_warnings, last_closure_ranges = stage_capture.stage_closures(
        (capture['observations'], capture['last_ranges']))
    output['closure_warnings'] = closure_warnings
    output['last_closure_ranges'] = last_closure_ranges
    output['raw_diagnostics'] = {**capture['diagnostics'], **report['cfd']}
    output['native_applicability'] = stage_capture.copy_applicability(
        evidence['applicability'], case.metadata.get('applicability_inputs', ()))
    if 'temperature_evidence' not in output:
        output['physical_ledger'] = stage_capture.stage_ledger(evidence['thermal'], None)
    output['sco2_notices'] = tuple(capture['sco2_notices'])
    return output


def run_stage(driver, case, shape, cell_mm, wall_mm, nu, control, *,
              resume_state=None, checkpoint=None, checkpoint_due=None):
    """Run the saved 3D stage and detach every native output before release."""
    control.check_cancelled()
    module = driver.module
    cfg = case.parameters
    options = saved_volume.admit_options(cfg)
    _call(module, 'tpmshx_stage_run_3d_admit_flow_v1', module.admit_volume_flow, options['use_anderson'])
    data = saved_volume.pack_input(case, shape, cell_mm, nu)
    saved_volume.run_controls(options, cfg)
    callbacks = _callbacks(control)
    cpu_threads = control.native_cpu_threads()
    saved = saved_volume.finish_saved_case(case, data, cell_mm, wall_mm, nu)
    ordinary = checkpoint is None and resume_state is None
    complete = 'tpmshx_run_saved_case_3d_v4'
    create = 'tpmshx_stage_run_3d_' + ('create' if resume_state is None else 'restore') + '_saved_v4'
    run = _call(module, complete if ordinary else create, driver.run_type, saved, options, case.case_id,
                driver.table_directory, cpu_threads, *callbacks, stage_capture.state_dict(resume_state))
    resume_state = None
    take = complete if ordinary else 'tpmshx_stage_run_3d_take_result_v1'
    with closing(run):
        predicate = None if checkpoint is None else lambda: checkpoint_due is None or bool(checkpoint_due())
        while (status := _call(module, complete if ordinary else 'tpmshx_stage_run_3d_drive_v1',
                               run.drive, predicate)) == -1:
            checkpoint(_call(module, 'tpmshx_stage_run_3d_snapshot_v1', run.snapshot))
        if status == -2:
            capture = _call(module, take, run.take_result, False)
            _require_completed(capture, take)
        emit_audit = bool(cfg.get('_emit_audit', False))
        capture = _call(module, take, run.take_result, emit_audit)
    _require_completed(capture, take)
    return copy_result(capture, case, shape, cpu_threads, emit_audit=emit_audit)
