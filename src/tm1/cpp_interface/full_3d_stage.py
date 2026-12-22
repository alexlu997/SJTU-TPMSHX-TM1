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
    'full-volume LTNE source balance < 1 %', 'physical boundary data complete',
)
_FLOW_FACE_AXES = (('u', 0), ('v', 1), ('w', 2))
_DETACHED_KEYS = (
    'stop', 'converged', 'simple_ok', 'thermal_ok', 'outer_ok', 'finite_fields', 'envelope_ok',
    'post_after_last_thermal', 'pressure_drop', 'outlet_temperature', 'inlet_mass', 'duty',
    'solid_exchange', 'interior_exchange', 'physical_mass_in', 'physical_mass_out', 'mass_imbalance',
    'inlet_cp', 'energy_imbalance', 'interior_duty', 'interior_imbalance', 'enthalpy_imbalance',
    'simple_failures', 'warnings', 'envelope_reasons',
)
_OUTER_KEYS = ('outer', 'iters', 'residual', 'converged', 'coupling_converged',
               'temperature_change', 'inlet_pressure', 'pressure_reference', 'pressure_range')
def _call(module, operation, fn, *args):
    try: return fn(*args)
    except module.VolumeError as error: problem = native_error('solver', operation, *error.args)
    raise problem

class StageDriver:
    def __init__(self, library, *, table_directory=None):
        path = Path(library)
        if not path.is_absolute(): raise ValueError('native full 3D library must be an absolute path')
        if table_directory is not None and not Path(table_directory).is_absolute():
            raise ValueError('native full 3D table directory must be an absolute path')
        self.path = path.resolve(strict=True)
        self.module = extensions.load('solver', self.path).module
        try: self.run_type = self.module.Run3D
        except AttributeError as error: raise ValueError('native solver lacks Run3D; rebuild the solver extension') from error
        self.table_directory = None if table_directory is None else str(table_directory)
    def mesh_shape(self, case): return saved_volume.mesh_shape(case, self.module)
def _callbacks(control):
    def outer(done, total):
        if control.iteration is not None: control.iteration(f'outer {done}/{total}')
        if control.outer_iteration is not None: control.outer_iteration(done, total)
    return (lambda: control.cancel_check is not None and bool(control.cancel_check()),
            lambda percent: control.report_progress(int(percent)), outer)
def _copy(value, shape=None):
    if value is None: return None
    out = value.copy()
    return out if shape is None else out.reshape(shape)
def _finishing_checks(rows):
    return [dict(iterations=it, gates=[(n, bool(f)) for n, f in zip(_FINISHING_NAMES, gates)]) for it, gates in rows]
def _require_completed(capture, operation):
    stop = capture['stop']
    if stop == 2:
        err = native_error('solver', operation, 0, 'compute cancelled by user', stop=stop)
        err.coarse_bootstrap_trace = capture['bootstrap']
        raise err
    if stop not in (0, 1): raise RuntimeError('invalid native full 3D exit')

def copy_result(capture, case, shape, cpu_threads, *, emit_audit):
    report = json.loads(capture['report'])
    report['effective_settings'] = record_value(report['effective_settings'])
    evidence = capture['evidence']
    fields = dict(evidence['fields'])
    if unknown := fields.keys() - FULL_SOLVER_FIELDS:
        raise ValueError(f'Unknown field names in the full 3D solver result: {sorted(unknown)}')
    fields['K_ss'] = np.asarray(case.design_fields['K_ss'])
    declarations = {n: dict(unit=m[0], state=m[1], axes=('x', 'y', 'z'), location='cell')
                    for n, m in evidence['field_metadata'].items()}
    raw_summary = capture['summary']
    audit_outlet = [None if v is None else _copy(v, (len(capture['flow'][i]['widths'][0]), len(capture['flow'][i]['widths'][2])))
                    for i, v in enumerate(raw_summary['audit_outlet'])]
    summary, entry_version = dict(raw_summary, audit_outlet=audit_outlet), 5
    face_shapes = tuple(tuple(n + int(d == ax) for d, n in enumerate(shape)) for ax in range(3))
    detached = {
        **{k: capture[k] for k in _DETACHED_KEYS},
        'mode': ('temperature', 'model_h', 'true_h')[capture['thermal_mode']],
        'outer_index': capture['thermal_outer_index'], 'stage_fields': (fields, declarations),
        'enthalpy': tuple(_copy(v, shape) for v in capture['enthalpy']),
        **{k: tuple(tuple(_copy(v, ext) for v, ext in zip(side, face_shapes)) for side in capture[k])
           for k in ('mass', 'face_velocity')},
        'flow': [], 'staggered': [None if it is None else dict(it, residual_cells=_copy(it['residual_cells'], shape))
                                  for it in capture['staggered']],
        'nu_observations': {lbl: stage_capture.nu_observation(val, shape, summary['nu'][side])
                            for side, (lbl, val) in enumerate(zip('AB', capture['nu_observations']))},
        'final_conductivity': tuple(_copy(v, shape) if emit_audit else None for v in capture['final_conductivity']),
        'final_rho_cp': tuple(_copy(v, shape) if emit_audit else None for v in capture['final_rho_cp']),
    }
    for rf in capture['flow']:
        if rf is None: detached['flow'].append(None); continue
        widths = tuple(_copy(w) for w in rf['widths'])
        nx, ny, nz = fshape = tuple(len(w) for w in widths)
        flow = dict(widths=widths, pressure_reference=rf['pressure_reference'], pressure=_copy(rf['pressure'], fshape),
                    inlet_opening=_copy(rf['inlet_opening'], (nx, nz)), outlet_opening=_copy(rf['outlet_opening'], (nx, nz)),
                    legacy=_copy(rf['legacy']), last=rf['last'], pressure_iterations=rf['pressure_iterations'],
                    inlet_pressure=rf['inlet_pressure'], bootstrap=rf['bootstrap'])
        if emit_audit:
            for name, ax in _FLOW_FACE_AXES:
                flow[name] = _copy(rf[name], tuple(n + int(d == ax) for d, n in enumerate(fshape)))
            flow.update(density=_copy(rf['density'], fshape), epsilon=_copy(rf['epsilon'], fshape))
        detached['flow'].append(flow)
    if capture['has_model_h']:
        info = report['model_h'][0]
        info['_native_model_h'] = {
            lbl: {name: _copy(capture['model_h_faces'][lbl][name], shape[:i // 2] + shape[i // 2 + 1:])
                  for i, name in enumerate(('x-', 'x+', 'y-', 'y+', 'z-', 'z+'))} for lbl in 'AB'}
        info['energy_finishing_checks'] = _finishing_checks(capture['model_h_finishing'])
        detached['model_h'] = info
    else: detached['model_h'] = None
    last_settings = capture['last_settings']
    if capture['has_true_h']:
        th = capture['true_h']
        info = stage_capture.full_enthalpy_info(th, last_settings, entry_version)
        info['_native_state'] = dict(h_A=detached['enthalpy'][0], h_B=detached['enthalpy'][1],
            h_in_A=th['inlet_enthalpy'][0], h_in_B=th['inlet_enthalpy'][1],
            mass_flux_A=detached['mass'][0], mass_flux_B=detached['mass'][1])
        if used := [s for s, flag in zip('AB', th['used_bicubic']) if flag]:
            info['_native_state']['enthalpy_eos'] = dict(
                algorithm='bicubic_iteration_heos_polish_v2', iteration_backend='BICUBIC&HEOS',
                final_backend='HEOS', transport_backend='HEOS', coolprop_version=th['coolprop_version'],
                sides=used, heos_polish=bool(th['heos_polish']))
        detached['true_h'] = info
    else: detached['true_h'] = None
    outer_settings = capture['outer_settings']
    if len(outer_settings) != len(capture['outer']):
        raise RuntimeError('native full 3D effective settings do not match the thermal history')
    detached['outer'] = []
    for idx, item in enumerate(capture['outer']):
        row = {k: item[k] for k in _OUTER_KEYS}
        if 'coupling_startup' in item: row['coupling_startup'] = item['coupling_startup']
        if item['has_model_h']:
            row['energy_finishing_checks'] = _finishing_checks(item['model_h_finishing'])
            row['model_h_balance'] = dict(report['model_h'][idx + 1]['model_h_balance'],
                                          outer_index=item['outer'], converged=item['converged'], iterations=item['iters'])
        if item['has_true_h']: row['true_h_info'] = stage_capture.full_enthalpy_info(item['true_h'], outer_settings[idx], entry_version)
        detached['outer'].append(row)
    if last_settings['available']:
        if detached['true_h'] is None or len(capture['energy_outer']) != len(detached['outer']):
            raise RuntimeError('native full 3D energy evidence does not match the thermal history')
        if capture['energy_available'] != 1: raise RuntimeError('native energy omitted final boundary evidence')
        true_h_ev = evidence['thermal']['true_h']
        version, info = true_h_ev['energy_algorithm_version'], detached['true_h']
        stage_capture.energy_result_info(info, capture['energy_result'],
            temperature_tol=last_settings['temperature_update_tolerance'],
            abi=entry_version, version=version, state_update='per_side_energy_relation')
        info['_native_state'].update(
            **{f'actual_conductivity_{s}': _copy(capture['actual_conductivity'][i], shape) for i, s in enumerate('AB')},
            energy_algorithm=info['energy_algorithm'], energy_algorithm_version=version,
            boundary_power={s: {f: a.copy() for f, a in row['boundary_power'].items()} for s, row in zip('AB', true_h_ev['sides'])},
            boundary_power_units='W', physical_boundary_complete=True)
        for idx, row in enumerate(detached['outer']):
            stage_capture.energy_result_info(row['true_h_info'], capture['energy_outer'][idx],
                temperature_tol=outer_settings[idx]['temperature_update_tolerance'],
                abi=entry_version, version=version, state_update='per_side_energy_relation')
        detached['mode'] = 'conservative_energy'
    _, closure_warnings, last_closure_ranges = stage_capture.stage_closures((capture['observations'], capture['last_ranges']))
    output = dict(
        detached=detached, report=report, resolved=capture['resolved'], entry_version=entry_version,
        cpu_threads=cpu_threads, summary=summary, bootstrap=capture['bootstrap'],
        closure_warnings=closure_warnings, last_closure_ranges=last_closure_ranges,
        raw_diagnostics={**capture['diagnostics'], **report['cfd']},
        native_applicability=stage_capture.copy_applicability(evidence['applicability'], case.metadata.get('applicability_inputs', ())),
        sco2_notices=tuple(capture['sco2_notices']))
    if detached['mode'] in ('model_h', 'temperature'):
        if 'temperature' in evidence['thermal']:
            output['temperature_evidence'] = stage_capture.stage_ledger(evidence['thermal'], capture['temperature_record'])
        output['native_metadata'] = dict(abi=2, algorithm=capture['algorithm'], red_black=capture['red_black'])
    if 'temperature_evidence' not in output:
        output['physical_ledger'] = stage_capture.stage_ledger(evidence['thermal'], None)
    return output

def run_stage(driver, case, shape, cell_mm, wall_mm, nu, control, *, resume_state=None, checkpoint=None, checkpoint_due=None):
    control.check_cancelled()
    module, cfg = driver.module, case.parameters
    options = saved_volume.admit_options(cfg)
    _call(module, 'tpmshx_stage_run_3d_admit_flow_v1', module.admit_volume_flow, options['use_anderson'])
    data = saved_volume.pack_input(case, shape, cell_mm, nu)
    saved_volume.run_controls(options, cfg)
    callbacks, cpu_threads = _callbacks(control), control.native_cpu_threads()
    saved = saved_volume.finish_saved_case(case, data, cell_mm, wall_mm, nu)
    ordinary, complete = checkpoint is None and resume_state is None, 'tpmshx_run_saved_case_3d_v4'
    create = f"tpmshx_stage_run_3d_{'create' if resume_state is None else 'restore'}_saved_v4"
    run = _call(module, complete if ordinary else create, driver.run_type, saved, options, case.case_id,
                driver.table_directory, cpu_threads, *callbacks, stage_capture.state_dict(resume_state))
    resume_state = None
    take = complete if ordinary else 'tpmshx_stage_run_3d_take_result_v1'
    with closing(run):
        pred = None if checkpoint is None else lambda: checkpoint_due is None or bool(checkpoint_due())
        while (status := _call(module, complete if ordinary else 'tpmshx_stage_run_3d_drive_v1', run.drive, pred)) == -1:
            checkpoint(_call(module, 'tpmshx_stage_run_3d_snapshot_v1', run.snapshot))
        if status == -2: _require_completed(_call(module, take, run.take_result, False), take)
        emit_audit = bool(cfg.get('_emit_audit', False))
        capture = _call(module, take, run.take_result, emit_audit)
    _require_completed(capture, take)
    return copy_result(capture, case, shape, cpu_threads, emit_audit=emit_audit)
