"""Run a saved plane in the selected solver extension and detach its results."""
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tm1.run_control.cancellation import CancelledError
from tm1.run_control.diagnostics import diagnostic_record, record_value
from tm1.run_control.module_ports import RunControl, resolve_control
from tm1.run_control.run_warnings import RangeRecord, range_observations
from . import _native_result as core, extensions
from ._native_diagnostics import native_error
from ._native_result_stage import _zone_temperatures
from ._native_values import bounded_index
from .solver_library import saved_plane
from .solver_library._stage_capture_abi import _energy_result_info, _executed_energy_settings, _full_enthalpy_info
from .solver_library.stage_capture import nu_observation


def _value(result, stacklevel):
    value, events, status, cause, number, _, message = result
    core.notify(events, stacklevel=stacklevel)
    core.check(status, cause, number, message)
    return value


def ports_complete(mass, direction, inlet, outlet, *, solver_library=None):
    """Check the signed face mass against the two openings in the selected solver."""
    if solver_library is None:
        solver_library = os.environ.get('TPMSHX_NATIVE_SOLVER_EXTENSION') or resolve_control(RunControl()).native_library
    if isinstance(solver_library, (str, os.PathLike)):
        solver_library = extensions.load('solver', Path(solver_library).expanduser().resolve()).module
    # An opening mask accepts Boolean values. Mass and direction are numeric inputs.
    faces = [core.array(v) for v in mass]
    masks = [core.array(np.asarray(v, dtype=np.float64)) for v in (inlet, outlet)]
    return _value(solver_library.ports_complete(faces,
        bounded_index(direction, 2**32-1, 'port direction is outside uint32'), masks), 4)


def zone_temperatures(widths, temperatures, zone_id, zones, lengths, fractions, *, solver_library=None):
    if solver_library is None:
        return _zone_temperatures(widths, temperatures, zone_id, zones, lengths, fractions, stacklevel=5)
    rows, x, y = _value(solver_library.plane_zones(
        [core.array(v) for v in widths], [core.array(v) for v in temperatures], core.labels(zone_id),
        len(zones), *(core.scalar(v) for v in lengths), *(core.array(v) for v in fractions)), 5)
    return core.zone_report(zones, rows, x, y)


def _call(module, operation, fn, *args):
    try:
        return fn(*args)
    except module.PlaneError as error:
        problem = _stage_error(operation, *error.args)
    raise problem


def _stage_error(operation, status, message, side=0, details=()):
    evidence = dict(side='AB'[side]) if status in (7, 8) else {}
    causes = [native_error('solver', operation, status, text, nested=True, kind=kind, **evidence)
              for kind, text in details]
    problem = native_error('solver', operation, status, message,
                           causes=[cause.diagnostic for cause in causes], **evidence)
    for outer, inner in zip([problem, *causes], causes):
        outer.__cause__ = inner
    return problem


class StageDriver:
    def __init__(self, library, *, table_directory=None):
        path = Path(library)
        if not path.is_absolute():
            raise ValueError('native full 2D library must be an absolute path')
        if table_directory is not None and not Path(table_directory).is_absolute():
            raise ValueError('native full 2D table directory must be an absolute path')
        self.path = path.resolve(strict=True)
        self.module = extensions.load('solver', self.path).module
        try:
            self.run_type = self.module.Run2D
        except AttributeError as error:
            raise ValueError('native solver lacks Run2D; rebuild the solver extension') from error
        self.table_directory = None if table_directory is None else str(table_directory)

    def mesh_shape(self, case):
        return saved_plane.mesh_shape(case, self.module)

    @contextmanager
    def packing(self, settings):
        try:
            yield
        except CancelledError:
            raise
        except Exception:
            if settings is not None:
                _call(self.module, 'tpmshx_stage_run_2d_admit_experiment_v1', self.module.admit_plane_experiment,
                      saved_plane.experiment(settings))
            raise


def _callbacks(control):
    def cancelled():
        return control.cancel_check is not None and bool(control.cancel_check())

    def progress(done, total):
        control.report_progress(10 + int(80 * done / total))
        if control.iteration is not None:
            control.iteration(f'iter {done + 1}/{total}')
        if control.outer_iteration is not None:
            control.outer_iteration(done, total)

    def residual(side, iteration, value):
        if control.residual is not None:
            control.residual('AB'[side], iteration, value)

    return cancelled, progress, residual


def _state(state):
    if state is None:
        return None
    result = {}
    for name, value in state.items():
        if not isinstance(name, str) or not name or '\0' in name:
            raise ValueError('native state field names must be nonempty strings without NUL')
        if not isinstance(value, str):
            if (not isinstance(value, np.ndarray) or value.ndim != 1 or value.dtype not in
                    (np.dtype('float64'), np.dtype('uint64'), np.dtype('int64'), np.dtype('uint8'))):
                raise ValueError('native state arrays must have one dimension and an exact supported dtype')
            value = np.require(value, requirements=['C', 'A'])
        result[name] = value
    return result


def run_stage(driver, case, cfg, prepared, control, experiment_spec, *, resume_state=None, checkpoint=None, checkpoint_due=None):
    control.check_cancelled()
    module = driver.module
    with driver.packing(experiment_spec):
        saved = saved_plane.saved_case(case, cfg, prepared, experiment_spec)
        options = saved_plane.request(cfg)
        cpu = control.native_cpu_threads()
        callbacks = _callbacks(control)
    ordinary = checkpoint is None and resume_state is None
    complete = 'tpmshx_run_saved_case_2d_v6'
    create = 'tpmshx_stage_run_2d_' + ('create' if resume_state is None else 'restore') + '_saved_v6'
    run = _call(module, complete if ordinary else create, driver.run_type, saved, options, case.case_id,
                driver.table_directory, cpu, *callbacks, _state(resume_state))
    with closing(run):
        predicate = None if checkpoint is None else lambda: checkpoint_due is None or bool(checkpoint_due())
        while _call(module, complete if ordinary else 'tpmshx_stage_run_2d_drive_v1', run.drive, predicate) == -1:
            checkpoint(_call(module, 'tpmshx_stage_run_2d_snapshot_v1', run.snapshot))
        capture = _call(module, complete if ordinary else 'tpmshx_stage_run_2d_take_result_v1', run.take_result)
    native, fields, report = copy_result(capture, control, cpu, resume_state)
    control.check_cancelled()
    native['_native_applicability'] = _applicability(capture['evidence']['applicability'],
                                                     case.metadata.get('applicability_inputs', ()))
    properties = cfg['static_properties']
    area, htc = [], []
    for side in 'AB':
        a, h = (saved_plane.number(properties[side][key]) for key in ('A_0', 'H_sf'))
        if a < 0 or h < 0:
            raise ValueError(f'A_0={a}, H_sf={h} must both be >= 0')
        area.append(a)
        htc.append(h)
    return native, fields, report, tuple(module.plane_application_hv(area, htc))


def _applicability(value, saved):
    if value['version'] != 'applicability_evidence_v1' or len(value['inlet']) < len(saved):
        raise RuntimeError('native result lacks supported applicability evidence')
    def row(raw):
        return {k: v for k, v in raw.items() if raw['captured'] or k not in ('low', 'high', 'size', 'nonfinite')}
    inlet = [dict(item, **({'constraint': raw['constraint']} if 'constraint' in raw else {}))
             for item, raw in zip(saved, value['inlet'])]
    inlet.extend(row(raw) for raw in value['inlet'][len(saved):])
    return dict(version=value['version'], inlet_recorded=value['inlet_recorded'], inlet=inlet,
        final=[row(raw) for raw in value['final']],
        required=[dict(group=g, side=s, source=src) for g, s, src in value['required']])


def _closures(records):
    rows, merged = [], {}
    for row, source_count, label, quantity, unit in records:
        rows.append(row)
        source = (row['view'], row['model'], row['topology'])[:source_count]
        key = (*source, row['shape'], (row['side'], row['stage'], row['layout']))
        record = RangeRecord(label, quantity, unit, *(row[k] for k in
            ('bounds', 'minimum', 'maximum', 'low', 'high', 'size', 'nonfinite')))
        previous = merged.get(key)
        merged[key] = record if previous is None else previous.merged(record)
    return rows, merged


def _ledger(thermal, temperature):
    value = thermal.get('temperature', thermal.get('energy'))
    if value is None:
        return None
    phases = value['phases']
    out = {k: value[k] for k in ('definition', 'power_units', 'physical_dimension')}
    out.update(physical_boundary_complete=bool(value['physical_boundary_complete']),
               prescribed_b_power=value['prescribed_b_power'].item(),
               solved={name: bool(phase['solved']) for name, phase in phases.items()})
    for k in ('residual', 'source_integral', 'advective_out', 'diffusive_out'):
        out[k] = {name: (phase[k].item() if k == 'source_integral' else phase[k]) if phase['solved'] else None
                  for name, phase in phases.items()}
    if temperature is not None:
        out.update(algorithm=temperature['algorithm'], cp_coefficients={
            side: None if cp is None else np.array(cp) for side, cp in zip('AB', temperature['cp'])})
    return out


def _copy(array, shape=None):
    if array is None:
        return None
    value = array.copy()
    return value if shape is None else value.reshape(shape)


def _thermal(value, evidence, temperature, balance, actual, fields):
    shape = value['shape']
    mode = ('temperature', 'model_h', 'true_h')[value['mode']]
    out = {key: value[key] for key in ('shape', 'stop', 'iterations', 'residual', 'q_b')}
    out.update(mode=mode, model_h=None, true_h=None, dx=_copy(value['dx']), dy=_copy(value['dy']),
               epsilon=_copy(value['epsilon'], shape),
               solid_conductivity=fields['K_ss'] if fields else _copy(value['solid_conductivity'], shape))
    selected = dict(temperature=('Ta', 'Tb', 'Ts'), hv=('h_vA', 'h_vB'), pressure=('P_thermal_A', 'P_thermal_B'))
    for name in ('temperature', 'hv', 'conductivity', 'pressure', 'rho_cp', 'enthalpy', 'uc', 'vc',
                 'mass_x', 'mass_y', 'inlet_capacity', 'inlet_profile', 'outlet_profile'):
        if fields and name in selected:
            out[name] = [fields[key] for key in selected[name]]
            continue
        extent = shape
        if name in ('mass_x', 'mass_y'):
            extent = tuple(n + int(axis == (name == 'mass_y')) for axis, n in enumerate(shape))
        elif name in ('inlet_capacity', 'inlet_profile', 'outlet_profile'):
            extent = None
        out[name] = [_copy(x, extent) for x in value[name]]
    masses = list(zip(out['mass_x'], out['mass_y']))
    if mode == 'model_h':
        balance.update(dx_m=out['dx'].tolist(), dy_m=out['dy'].tolist())
        for label, side, mass in zip('AB', value['model_faces'], masses):
            balance[label].update(boundary_mass_out_kg_s_per_m=[x.tolist() for x in side['boundary_mass']],
                boundary_h_out_W_per_m=[x.tolist() for x in side['boundary_h']], mass_faces_kg_s_per_m=[x.tolist() for x in mass],
                h_faces_W_per_m=[x.reshape(m.shape).tolist() for x, m in zip(side['h_faces'], mass)],
                inlet_conduction_faces_W_per_m=side['inlet_conduction'].tolist())
        out['model_h'] = balance
        balance['energy_finishing_checks'] = value['finishing']
    elif mode == 'true_h':
        data = value['enthalpy_info']
        h = SimpleNamespace(**{**data, 'audit': SimpleNamespace(**data['audit'])})
        out['true_h'] = info = _full_enthalpy_info(h, actual, 6)
        mass3 = [(*[face[..., None] for face in pair], np.zeros((*shape, 2))) for pair in masses]
        info['_native_state'] = state = dict(h_A=out['enthalpy'][0][..., None], h_B=out['enthalpy'][1][..., None],
            h_in_A=h.inlet_enthalpy[0], h_in_B=h.inlet_enthalpy[1], mass_flux_A=mass3[0], mass_flux_B=mass3[1])
        sides = [side for side, used in zip('AB', h.used_bicubic) if used]
        if sides:
            state['enthalpy_eos'] = dict(algorithm='bicubic_iteration_heos_polish_v2', iteration_backend='BICUBIC&HEOS',
                final_backend='HEOS', transport_backend='HEOS', coolprop_version=h.coolprop_version,
                sides=sides, heos_polish=bool(h.heos_polish))
    key = 'temperature_evidence' if 'temperature' in evidence else 'physical_ledger'
    out[key] = _ledger(evidence, temperature)
    return out


def copy_result(capture, control, cpu, resume_state):
    """Build the portable stage data from detached buffers."""
    report = json.loads(capture['report'])
    report['effective_settings'] = record_value(report['effective_settings'])
    evidence = capture['evidence']
    names = ('Ta', 'Tb', 'Ts', 'P_thermal_A', 'P_thermal_B', 'P_report_A', 'P_report_B',
             'h_vA', 'h_vB', 'K_ss', 'Ta_display', 'Tb_display', 'Ts_display', 'P_fA_display',
             'ucA', 'vcA', 'P_fB_display', 'ucB', 'vcB')
    fields = {k: evidence['fields'][k] for k in names}
    declarations = {k: dict(unit=v[0], state=v[1], axes=('x', 'y'), location='cell')
                    for k in names for v in (evidence['field_metadata'][k],)}
    out = {k: capture[k] for k in ('cancelled', 'converged', 'outer_converged', 'post_after_last_thermal',
        'simple_ok', 'thermal_ok', 'envelope_ok', 'pair_balance_ok', 'model_balance_ok', 'have_fine', 'fine_accepted',
        'fine_extrapolated', 'fine_warning', 'iterations', 'fine_duty', 'extrapolated_duty', 'pressure_drop',
        'outlet_temperature', 'inlet_mass', 'duty', 'q_total', 'q_solid', 'energy_imbalance', 'outer_history',
        'capture_scalars', 'simple_velocity_relaxation')}
    out['flow'] = []
    for f, label in zip(capture['flow'], 'AB'):
        flow = dict(f, pressure=_copy(f['pressure'], f['shape']), history={'legacy': _copy(f['history']['legacy'])},
                    absolute_pressure=fields['P_report_' + label], uc=fields['uc' + label], vc=fields['vc' + label])
        del flow['shape']
        out['flow'].append(flow)
    actual = SimpleNamespace(**capture['last_settings'])
    for i, key in enumerate(('main', 'fine')):
        out[key] = None
        if capture[key] is not None:
            thermal = evidence['thermal'] if i == 0 else evidence['fine']['thermal']
            out[key] = _thermal(capture[key], thermal, capture['temperature_records'][i], report['model_h'][i],
                                actual, fields if i == 0 else None)
    shape = out['main']['shape']
    out['solver_notices'] = tuple(diagnostic_record(**row) for row in report['solver_notices'])
    out['convergence_gates'] = {key: None if gate[0] < 0 else bool(gate[0]) for key, gate in evidence['gates'].items()}
    out.update({key: report[key] for key in ('effective_settings', 'property_sampling', 'model_h_iterations',
                                             'enthalpy_update_normalization')})
    out['range_observations'], out['range_warnings'] = _closures(capture['observations'])
    out['last_closure_ranges'] = range_observations(_closures(capture['last_ranges'])[1])
    out['sco2_nu_observations'] = {side: nu_observation(SimpleNamespace(**value), shape, scalar)
        for side, value, scalar in zip('AB', capture['nu_observations'], capture['capture_scalars']['nu'])}
    out['sco2_notices'] = tuple(capture['sco2_notices'])
    if resume_state is not None:
        out['continuation'] = dict(format='full_2d_continuation_v1', build=resume_state['build'],
            completed_outer_steps=int(resume_state['state.result.outer_history.size'][0]), saved_phase=int(resume_state['state.phase'][0]))
    out['simple_flow'] = dict(zip('AB', capture['simple_flow']))
    out['entry_version'] = 6
    out['runtime_resources'] = dict(cpu_thread_limit=cpu, requested_cpu_threads=control.cpu_threads, policy='native_cpu_limit_v1')
    if actual.available:
        true_h = evidence['thermal']['true_h']
        version = true_h['energy_algorithm_version']
        info = out['main']['true_h']
        _energy_result_info(info, SimpleNamespace(**capture['energy_result']), temperature_tol=actual.temperature_update_tolerance,
                            abi=6, version=version, state_update='per_side_energy_relation')
        state = info['_native_state']
        for i, side in enumerate('AB'):
            state['actual_conductivity_' + side] = _copy(capture['actual_conductivity'][i], (*shape, 1))
        state.update(energy_algorithm=info['energy_algorithm'], energy_algorithm_version=version, physical_boundary_complete=True,
            boundary_power={side: {k: v.copy() for k, v in s['boundary_power'].items()}
                            for side, s in zip('AB', true_h['sides'])}, boundary_power_units='W/m')
        out['main']['mode'] = 'conservative_energy'
        for row, data, e in zip(out['outer_history'], capture['settings'], capture['energy_results'], strict=True):
            settings = SimpleNamespace(**data)
            row['energy_info'] = entry = dict(effective_settings={})
            _executed_energy_settings(entry, settings, 6)
            _energy_result_info(entry, SimpleNamespace(**e), temperature_tol=settings.temperature_update_tolerance, abi=6, version=version)
    out['outer_index'] = evidence['outer_index']
    out['thermal_mass'] = [tuple(out['main'][key][i] if same else e for key, same, e in
        zip(('mass_x', 'mass_y'), matches, evidence['thermal']['sides'][i]['mass']))
        for i, matches in enumerate(capture['mass_matches'])]
    if out['main']['mode'] in ('temperature', 'model_h'):
        _set_native_metadata(out, 2, capture['algorithm'], capture['capture_scalars']['red_black'])
    return out, (fields, declarations), report


def _set_native_metadata(result, abi, algorithm, red_black):
    for level, stage in enumerate((result['main'], result['fine'])):
        if stage is not None:
            actual = stage['temperature_evidence']['algorithm'] if 'temperature_evidence' in stage else algorithm
            stage['native_metadata'] = dict(abi=abi, algorithm=actual, red_black=red_black[level])
    result['native_metadata'] = result['main']['native_metadata']
