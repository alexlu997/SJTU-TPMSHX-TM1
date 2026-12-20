from contextlib import closing, contextmanager
import json, os
from pathlib import Path
import numpy as np
from tm1.data_types.solver_fields import FULL_2D_FIELDS
from tm1.run_control.cancellation import CancelledError
from tm1.run_control.diagnostics import diagnostic_record, record_value
from tm1.run_control.module_ports import RunControl, resolve_control
from . import _native_result as core, extensions
from ._native_diagnostics import native_error
from ._native_result_stage import _zone_temperatures
from ._native_values import bounded_index
from .solver_library import saved_plane, stage_capture

_CAPTURE_KEYS = (
    'cancelled', 'converged', 'outer_converged', 'post_after_last_thermal', 'simple_ok', 'thermal_ok',
    'envelope_ok', 'pair_balance_ok', 'model_balance_ok', 'have_fine', 'fine_accepted', 'fine_extrapolated',
    'fine_warning', 'iterations', 'fine_duty', 'extrapolated_duty', 'pressure_drop', 'outlet_temperature',
    'inlet_mass', 'duty', 'q_total', 'q_solid', 'energy_imbalance', 'outer_history', 'capture_scalars',
    'simple_velocity_relaxation',
)
def _value(result, stacklevel):
    value, events, status, cause, number, _, message = result
    core.notify(events, stacklevel=stacklevel)
    core.check(status, cause, number, message)
    return value
def ports_complete(mass, direction, inlet, outlet, *, solver_library=None):
    if solver_library is None:
        solver_library = os.environ.get('TPMSHX_NATIVE_SOLVER_EXTENSION') or resolve_control(RunControl()).native_library
    if isinstance(solver_library, (str, os.PathLike)):
        solver_library = extensions.load('solver', Path(solver_library).expanduser().resolve()).module
    return _value(solver_library.ports_complete([core.array(v) for v in mass],
        bounded_index(direction, 2**32 - 1, 'port direction is outside uint32'),
        [core.array(np.asarray(v, dtype=np.float64)) for v in (inlet, outlet)]), 4)
def zone_temperatures(widths, temperatures, zone_id, zones, lengths, fractions, *, solver_library=None):
    if solver_library is None:
        return _zone_temperatures(widths, temperatures, zone_id, zones, lengths, fractions, stacklevel=5)
    rows, x, y = _value(solver_library.plane_zones(
        [core.array(v) for v in widths], [core.array(v) for v in temperatures], core.labels(zone_id),
        len(zones), *(core.scalar(v) for v in lengths), *(core.array(v) for v in fractions)), 5)
    return core.zone_report(zones, rows, x, y)
def _call(module, operation, fn, *args):
    try: return fn(*args)
    except module.PlaneError as error: problem = _stage_error(operation, *error.args)
    raise problem
def _stage_error(operation, status, message, side=0, details=()):
    ev = dict(side='AB'[side]) if status in (7, 8) else {}
    causes = [native_error('solver', operation, status, text, nested=True, kind=kind, **ev) for kind, text in details]
    problem = native_error('solver', operation, status, message, causes=[c.diagnostic for c in causes], **ev)
    for outer, inner in zip([problem, *causes], causes): outer.__cause__ = inner
    return problem

class StageDriver:
    def __init__(self, library, *, table_directory=None):
        path = Path(library)
        if not path.is_absolute(): raise ValueError('native full 2D library must be an absolute path')
        if table_directory is not None and not Path(table_directory).is_absolute():
            raise ValueError('native full 2D table directory must be an absolute path')
        self.path = path.resolve(strict=True)
        self.module = extensions.load('solver', self.path).module
        try: self.run_type = self.module.Run2D
        except AttributeError as error: raise ValueError('native solver lacks Run2D; rebuild the solver extension') from error
        self.table_directory = None if table_directory is None else str(table_directory)
    def mesh_shape(self, case): return saved_plane.mesh_shape(case, self.module)
    @contextmanager
    def packing(self, settings):
        try: yield
        except CancelledError: raise
        except Exception:
            if settings is not None:
                _call(self.module, 'tpmshx_stage_run_2d_admit_experiment_v1', self.module.admit_plane_experiment,
                      saved_plane.experiment(settings))
            raise
def _callbacks(control):
    def progress(done, total):
        control.report_progress(10 + int(80 * done / total))
        if control.iteration is not None: control.iteration(f'iter {done + 1}/{total}')
        if control.outer_iteration is not None: control.outer_iteration(done, total)
    return (lambda: control.cancel_check is not None and bool(control.cancel_check()), progress,
            lambda side, it, val: control.residual('AB'[side], it, val) if control.residual is not None else None)

def run_stage(driver, case, cfg, prepared, control, experiment_spec, *, resume_state=None, checkpoint=None, checkpoint_due=None):
    control.check_cancelled()
    module = driver.module
    with driver.packing(experiment_spec):
        saved, options = saved_plane.saved_case(case, cfg, prepared, experiment_spec), saved_plane.request(cfg)
        cpu, callbacks = control.native_cpu_threads(), _callbacks(control)
    ordinary, complete = checkpoint is None and resume_state is None, 'tpmshx_run_saved_case_2d_v6'
    create = f"tpmshx_stage_run_2d_{'create' if resume_state is None else 'restore'}_saved_v6"
    run = _call(module, complete if ordinary else create, driver.run_type, saved, options, case.case_id,
                driver.table_directory, cpu, *callbacks, stage_capture.state_dict(resume_state))
    with closing(run):
        pred = None if checkpoint is None else lambda: checkpoint_due is None or bool(checkpoint_due())
        while _call(module, complete if ordinary else 'tpmshx_stage_run_2d_drive_v1', run.drive, pred) == -1:
            checkpoint(_call(module, 'tpmshx_stage_run_2d_snapshot_v1', run.snapshot))
        capture = _call(module, complete if ordinary else 'tpmshx_stage_run_2d_take_result_v1', run.take_result)
    native, fields, report = copy_result(capture, control, cpu, resume_state)
    control.check_cancelled()
    native['_native_applicability'] = stage_capture.copy_applicability(
        capture['evidence']['applicability'], case.metadata.get('applicability_inputs', ()))
    props, area, htc = cfg['static_properties'], [], []
    for side in 'AB':
        a, h = (saved_plane.number(props[side][k]) for k in ('A_0', 'H_sf'))
        if a < 0 or h < 0: raise ValueError(f'A_0={a}, H_sf={h} must both be >= 0')
        area.append(a); htc.append(h)
    return native, fields, report, tuple(module.plane_application_hv(area, htc))
def _copy(array, shape=None):
    if array is None: return None
    value = array.copy()
    return value if shape is None else value.reshape(shape)

def _thermal(value, evidence, temperature, balance, actual, fields):
    shape, mode = value['shape'], ('temperature', 'model_h', 'true_h')[value['mode']]
    out = dict({k: value[k] for k in ('shape', 'stop', 'iterations', 'residual', 'q_b')},
               mode=mode, model_h=None, true_h=None, dx=_copy(value['dx']), dy=_copy(value['dy']),
               epsilon=_copy(value['epsilon'], shape),
               solid_conductivity=fields['K_ss'] if fields else _copy(value['solid_conductivity'], shape))
    selected = dict(temperature=('Ta', 'Tb', 'Ts'), hv=('h_vA', 'h_vB'), pressure=('P_thermal_A', 'P_thermal_B'))
    for name in ('temperature', 'hv', 'conductivity', 'pressure', 'rho_cp', 'enthalpy', 'uc', 'vc',
                 'mass_x', 'mass_y', 'inlet_capacity', 'inlet_profile', 'outlet_profile'):
        if fields and name in selected: out[name] = [fields[k] for k in selected[name]]
        else:
            extent = (tuple(n + int(ax == (name == 'mass_y')) for ax, n in enumerate(shape)) if name in ('mass_x', 'mass_y')
                      else None if name in ('inlet_capacity', 'inlet_profile', 'outlet_profile') else shape)
            out[name] = [_copy(x, extent) for x in value[name]]
    masses = list(zip(out['mass_x'], out['mass_y']))
    if mode == 'model_h':
        balance.update(dx_m=out['dx'].tolist(), dy_m=out['dy'].tolist(), energy_finishing_checks=value['finishing'])
        for lbl, side, mass in zip('AB', value['model_faces'], masses):
            balance[lbl].update(
                boundary_mass_out_kg_s_per_m=[x.tolist() for x in side['boundary_mass']],
                boundary_h_out_W_per_m=[x.tolist() for x in side['boundary_h']],
                mass_faces_kg_s_per_m=[x.tolist() for x in mass],
                h_faces_W_per_m=[x.reshape(m.shape).tolist() for x, m in zip(side['h_faces'], mass)],
                inlet_conduction_faces_W_per_m=side['inlet_conduction'].tolist())
        out['model_h'] = balance
    elif mode == 'true_h':
        h = value['enthalpy_info']
        out['true_h'] = info = stage_capture.full_enthalpy_info(h, actual, 6)
        mass3 = [(*[f[..., None] for f in pair], np.zeros((*shape, 2))) for pair in masses]
        info['_native_state'] = state = dict(h_A=out['enthalpy'][0][..., None], h_B=out['enthalpy'][1][..., None],
            h_in_A=h['inlet_enthalpy'][0], h_in_B=h['inlet_enthalpy'][1], mass_flux_A=mass3[0], mass_flux_B=mass3[1])
        if sides := [s for s, used in zip('AB', h['used_bicubic']) if used]:
            state['enthalpy_eos'] = dict(algorithm='bicubic_iteration_heos_polish_v2', iteration_backend='BICUBIC&HEOS',
                final_backend='HEOS', transport_backend='HEOS', coolprop_version=h['coolprop_version'],
                sides=sides, heos_polish=bool(h['heos_polish']))
    out['temperature_evidence' if 'temperature' in evidence else 'physical_ledger'] = stage_capture.stage_ledger(evidence, temperature)
    return out

def copy_result(capture, control, cpu, resume_state):
    report = json.loads(capture['report'])
    report['effective_settings'] = record_value(report['effective_settings'])
    evidence = capture['evidence']
    fields = {n: evidence['fields'][n] for n in FULL_2D_FIELDS}
    declarations = {n: dict(unit=evidence['field_metadata'][n][0], state=evidence['field_metadata'][n][1],
                            axes=('x', 'y'), location='cell') for n in fields}
    out = {k: capture[k] for k in _CAPTURE_KEYS}
    out['flow'] = [{k: v for k, v in dict(f, pressure=_copy(f['pressure'], f['shape']),
                    history={'legacy': _copy(f['history']['legacy'])}, absolute_pressure=fields['P_report_' + lbl],
                    uc=fields['uc' + lbl], vc=fields['vc' + lbl]).items() if k != 'shape'}
                   for f, lbl in zip(capture['flow'], 'AB')]
    actual = capture['last_settings']
    for i, key in enumerate(('main', 'fine')):
        out[key] = (None if capture[key] is None else _thermal(
            capture[key], evidence['thermal'] if i == 0 else evidence['fine']['thermal'],
            capture['temperature_records'][i], report['model_h'][i], actual, fields if i == 0 else None))
    shape = out['main']['shape']
    r_obs, r_warn, last_ranges = stage_capture.stage_closures((capture['observations'], capture['last_ranges']))
    out.update(
        {k: report[k] for k in ('effective_settings', 'property_sampling', 'model_h_iterations', 'enthalpy_update_normalization')},
        solver_notices=tuple(diagnostic_record(**row) for row in report['solver_notices']),
        convergence_gates={k: None if g[0] < 0 else bool(g[0]) for k, g in evidence['gates'].items()},
        range_observations=r_obs, range_warnings=r_warn, last_closure_ranges=last_ranges,
        sco2_nu_observations={s: stage_capture.nu_observation(val, shape, sc)
                              for s, val, sc in zip('AB', capture['nu_observations'], capture['capture_scalars']['nu'])},
        sco2_notices=tuple(capture['sco2_notices']), simple_flow=dict(zip('AB', capture['simple_flow'])),
        entry_version=6, outer_index=evidence['outer_index'],
        runtime_resources=dict(cpu_thread_limit=cpu, requested_cpu_threads=control.cpu_threads, policy='native_cpu_limit_v1'),
        thermal_mass=[tuple(out['main'][k][i] if same else e for k, same, e in
                      zip(('mass_x', 'mass_y'), matches, evidence['thermal']['sides'][i]['mass']))
                      for i, matches in enumerate(capture['mass_matches'])])
    if resume_state is not None:
        out['continuation'] = dict(format='full_2d_continuation_v1', build=resume_state['build'],
            completed_outer_steps=int(resume_state['state.result.outer_history.size'][0]), saved_phase=int(resume_state['state.phase'][0]))
    if actual['available']:
        true_h = evidence['thermal']['true_h']
        version, info = true_h['energy_algorithm_version'], out['main']['true_h']
        stage_capture.energy_result_info(info, capture['energy_result'],
            temperature_tol=actual['temperature_update_tolerance'], abi=6, version=version, state_update='per_side_energy_relation')
        info['_native_state'].update(
            **{f'actual_conductivity_{s}': _copy(capture['actual_conductivity'][i], (*shape, 1)) for i, s in enumerate('AB')},
            energy_algorithm=info['energy_algorithm'], energy_algorithm_version=version, physical_boundary_complete=True,
            boundary_power={s: {k: v.copy() for k, v in row['boundary_power'].items()} for s, row in zip('AB', true_h['sides'])},
            boundary_power_units='W/m')
        out['main']['mode'] = 'conservative_energy'
        for row, settings, e in zip(out['outer_history'], capture['settings'], capture['energy_results'], strict=True):
            row['energy_info'] = entry = dict(effective_settings={})
            stage_capture.executed_energy_settings(entry, settings, 6)
            stage_capture.energy_result_info(entry, e, temperature_tol=settings['temperature_update_tolerance'], abi=6, version=version)
    if out['main']['mode'] in ('temperature', 'model_h'):
        _set_native_metadata(out, 2, capture['algorithm'], capture['capture_scalars']['red_black'])
    return out, (fields, declarations), report
def _set_native_metadata(result, abi, algorithm, red_black):
    for level, stage in enumerate((result['main'], result['fine'])):
        if stage is not None:
            actual = stage['temperature_evidence']['algorithm'] if 'temperature_evidence' in stage else algorithm
            stage['native_metadata'] = dict(abi=abi, algorithm=actual, red_black=red_black[level])
    result['native_metadata'] = result['main']['native_metadata']
