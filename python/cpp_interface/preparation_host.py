from contextlib import contextmanager
from types import SimpleNamespace
import numpy as np
from tm1.data_types.compute_config import Sco2NuConfig
from tm1.run_control.run_warnings import RangeRecord, current_warnings, range_diagnostics
from . import _native_properties, extensions
from ._native_diagnostics import native_error
from ._native_values import TOPOLOGIES

FLUIDS = ('air', 'water', 'sco2', 'co2')
_OPERATIONS = {'prepare_inlet_mass_capacities': ('capacities', 'capacities'),
               'resolve_inlet_flow': ('resolve_flow', 'resolve_flow'), 'prepare_flow_case': ('case', 'prepare_case')}
def _sample(value, shape):
    have_finite, minimum, maximum, min_idx, max_idx, low, high, size, nonfinite = value
    ext = lambda s, i: (s, tuple(int(v) for v in np.unravel_index(i, shape))) if have_finite else None
    return dict(minimum=ext(minimum, min_idx), maximum=ext(maximum, max_idx), low=low, high=high, size=size, nonfinite=nonfinite)
def _range_record(value, bounds_list):
    source, side, stage, layout, label, quantity, unit, bounds_pair, shape, sample, last = value
    bounds = list(bounds_pair) if bounds_list else tuple(bounds_pair)
    return (*source, shape, (side, stage, layout)), RangeRecord(label, quantity, unit, bounds, **_sample(sample, shape), last=_sample(last, shape))
def _check_status(operation, status, message, failure, water_error, chi_error=None):
    if not status: return
    kind, side_code, _hp, _pf, raw_causes = failure
    side = 'AB'[side_code] if kind and side_code < 2 else None
    route = next((f'full_{d}' for d in ('2d', '3d') if operation.startswith(f'tpmshx_preparation_{d}_')), 'inlet')
    causes = [native_error('preparation', operation, status, msg, kind=ck, nested=True, side=side, water_error=water_error)
              for ck, msg in raw_causes]
    problem = native_error('preparation', operation, status, message, problem=chi_error if status != 2 and kind == 5 else None,
                           kind=kind, side=side, route=route, side_status='available' if side is not None else 'not_recorded',
                           observations=range_diagnostics(current_warnings() or {}, route),
                           causes=[c.diagnostic for c in causes], water_error=water_error)
    for outer, inner in zip([problem, *causes], causes): outer.__cause__ = inner
    raise problem
def _callback_tuple(validate_host_input, observe_range=None, observe_notice=None, observe_event=None, *, validate_grid_stage=False):
    on_event = (lambda k, lg, msg, code: observe_event(k, lg if k == 0 else '', msg if k in (0, 1, 2) else '',
                code, _native_properties._floating_events)) if observe_event is not None else None
    on_range = (lambda v, bl, cached, sc: observe_range(*_range_record(v, bool(bl)), bool(cached), sc)) if observe_range is not None else None
    return (on_event, validate_host_input, on_range, observe_notice, bool(validate_grid_stage))
def _loaded_module(): return extensions.load('preparation')
def _copy_bytes_1d(raw): return np.frombuffer(raw, dtype=np.float64).copy() if raw else np.empty(0, dtype=np.float64)
@contextmanager
def _owned_handle(diag_name, call, water_error, chi_error):
    handle = None
    try:
        status, message, failure, handle = call()
        _check_status(diag_name, status, message, failure, water_error, chi_error)
        yield handle
    finally:
        if handle is not None: handle.close()
def _call_2d(module, entry_name, source, options, callbacks, *, defer_lut=False):
    call, family = getattr(module, entry_name), source.family
    if family == 'uniform': return call(source.base, source.explicit_targets, options, callbacks)
    if family == 'continuous': return call(source.base, source.explicit_targets, source.controls, options, callbacks)
    if family == 'zoned':
        return call(source.base, source.explicit_targets, source.kind, source.axis, source.regions, source.model, options, callbacks)
    if family == 'sigmoid':
        return call(source.base, source.explicit_targets, source.kind, source.axis, source.regions, source.model,
                    source.controls, source.lut, bool(defer_lut), options, callbacks)
    raise TypeError(f'unsupported 2D preparation family {family!r}')
def _owned_result(loaded, entry_name, diag_name, source, options, callbacks, water_error, chi_error, *, defer_lut=False):
    return _owned_handle(diag_name, lambda: _call_2d(loaded.module, entry_name, source, options, callbacks, defer_lut=defer_lut),
                         water_error, chi_error)

@contextmanager
def _sigmoid_result(loaded, entry_name, diag_name, source, options, callbacks, water_error, chi_error, load_table):
    with _owned_result(loaded, entry_name, diag_name, source, options, callbacks, water_error, chi_error, defer_lut=True) as initial:
        if not isinstance(initial, loaded.module.SigmoidPrefix):
            yield initial; return
        table = load_table(TOPOLOGIES[source.topology], initial.resolution,
                           _copy_bytes_1d(initial.cell_mm_bytes()), _copy_bytes_1d(initial.wall_mm_bytes()), loaded)
        resumed = None
        try:
            if (native_table := getattr(table, '_native', None)) is not None:
                status, message, failure, resumed = initial.resume_table(native_table, callbacks)
            else:
                axes, (porosity, area) = (table.axis(0, False), table.axis(1, False)), table.arrays()
                status, message, failure, resumed = initial.resume_raw(
                    table.topology, table.resolution, axes[0], axes[1], porosity, area, *table.fast_flags, callbacks)
            _check_status(diag_name, status, message, failure, water_error, chi_error)
            yield resumed
        finally:
            if resumed is not None: resumed.close()
            table.close()
def operation(name, source, options, validate_host_input, water_error, observe_range=None, observe_notice=None,
              observe_event=None, *, chi_error=None, load_table=None):
    family = getattr(source, 'family', None)
    if family == 'zoned' and name == 'prepare_flow_case' and source.kind == 0: family = 'stripe'
    if family not in ('uniform', 'continuous', 'zoned', 'sigmoid', 'stripe'):
        raise TypeError(f'unsupported 2D preparation input type {type(source).__name__}')
    entry_sfx, diag_sfx = _OPERATIONS[name]
    entry_name, diag_name = f'prepare_2d_{family}_{entry_sfx}', f'tpmshx_preparation_2d_{family}_{diag_sfx}_v1'
    callbacks = _callback_tuple(validate_host_input, observe_range, observe_notice, observe_event,
                                validate_grid_stage=validate_host_input is not None)
    loaded = _loaded_module()
    if family == 'sigmoid' and load_table is not None:
        return _sigmoid_result(loaded, entry_name, diag_name, source, options, callbacks, water_error, chi_error, load_table)
    return _owned_result(loaded, entry_name, diag_name, source, options, callbacks, water_error, chi_error, defer_lut=False)
def _owned_volume_result(loaded, entry_name, diag_name, source, options, callbacks, water_error, chi_error):
    payload = source.controls if source.family == 'continuous' else source.cells
    return _owned_handle(diag_name, lambda: getattr(loaded.module, entry_name)(source.base, source.explicit_targets, payload, options, callbacks),
                         water_error, chi_error)
def volume_operation(name, source, options, validate_host_input, policy, water_error):
    family = getattr(source, 'family', None)
    if family not in ('continuous', 'spatial'):
        raise TypeError(f'unsupported 3D preparation input type {type(source).__name__}')
    entry_sfx, diag_sfx = _OPERATIONS[name]
    callbacks = _callback_tuple(validate_host_input, observe_range=policy.observe_range,
                                observe_notice=policy.observe_notice, observe_event=policy.observe_event, validate_grid_stage=False)
    return _owned_volume_result(_loaded_module(), f'prepare_3d_{family}_{entry_sfx}',
                                f'tpmshx_preparation_3d_{family}_{diag_sfx}_v1',
                                source, options, callbacks, water_error, policy.chi_error)
def pack_nu(s):
    return (int(s.mode == 'experimental'), (s.alpha_D, s.alpha_G), s.parameter_version, s.source, s.applicability)

def validate_saved_resources(case, settings):
    from tm1.data_types.model_refs import ModelRef
    roles, names = case.metadata['model_roles'], ('fluid_A', 'fluid_B', 'geometry', 'darcy_forchheimer')
    if set(roles) != set(names) or sorted(roles.values()) != list(range(len(case.model_refs))):
        raise ValueError(f"{case.grid['dimension']}D model roles must account for every recorded resource")
    recorded, resources = (case.parameters['sco2_nu'] if case.grid['dimension'] == 3 else vars(settings)), []
    for index, role in enumerate(names):
        ref = case.model_refs[roles[role]]
        if not isinstance(ref, ModelRef): raise TypeError('model resource must be a ModelRef')
        params = ref.parameters
        if index < 2:
            if set(params) - {'fluid', 'sco2_nu'} or 'fluid' not in params:
                raise ValueError('fluid model requires fluid and optional sco2_nu parameters')
            fluid = params['fluid']
            if (ref.name == 'co2_fluid') != (fluid == 'co2'): raise ValueError('CO2 requires its versioned fluid resource')
            norm = fluid.strip().lower() if hasattr(fluid, 'strip') else None
            if norm not in ('air', 'co2', 'sco2', 'water'):
                raise ValueError(f"unknown fluid {fluid!r}; known: ['air', 'co2', 'sco2', 'water']")
            if params['sco2_nu'] != recorded: raise ValueError(f'prepared Nu settings and fluid {"AB"[index]} resource disagree')
            resources.append((ref.name, ref.version, norm, Sco2NuConfig(**params['sco2_nu']).validate()))
        elif index == 2:
            if params: raise ValueError('geometry resource takes no fixed parameters')
            resources.append((ref.name, ref.version, None, None))
        else:
            if set(params) != {'topology'}: raise ValueError('Darcy-Forchheimer resource requires topology')
            resources.append((ref.name, ref.version, params['topology'], None))
    return resources
def model_evidence(raw_evidence):
    raw_nu, raw_co2 = raw_evidence
    mode, mv, alpha, interp, pver, src, app, coeffs = raw_nu
    nu = (SimpleNamespace(mode=mode, model_version=mv, alpha=tuple(alpha), interpretation=interp,
                          parameter_version=pver, source=src, applicability=app)
          if mode else SimpleNamespace(mode=mode, model_version=mv,
                                       coefficients=[(n, tuple(r)) for n, r in zip(TOPOLOGIES, coeffs, strict=True)]))
    if raw_co2 is None: return nu, None
    keys = ('sides', 'version', 'application_version', 'pressure_model', 'pressure_multiplier',
            'scale_K', 'scale_F', 'nu_multiplier', 'nu_floor_multiplier', 'correction_source',
            'property_model', 'common_geometry', 're_range', 'pr_range')
    co2_map = dict(zip(keys, raw_co2))
    for k in ('sides', 're_range', 'pr_range'): co2_map[k] = tuple(co2_map[k])
    return nu, SimpleNamespace(active=1, **co2_map)
def _summary_ns(raw): return SimpleNamespace(minimum=raw[0], maximum=raw[1], scalar=raw[2])

def drag_evidence(raw_drag):
    raw_base, raw_details, raw_ext = raw_drag
    base_K, base_cF, applied_K, applied_cF, scale_K, scale_cF, campaign, scope = raw_base
    value = SimpleNamespace(base_permeability=_summary_ns(base_K), base_forchheimer=_summary_ns(base_cF),
                            applied_permeability=_summary_ns(applied_K), applied_forchheimer=_summary_ns(applied_cF),
                            scale_permeability=scale_K, scale_forchheimer=scale_cF, campaign=campaign, scope=scope)
    app_scope, fluid, calibration, raw_sel = raw_details
    if raw_sel is None: selection = None
    else:
        sel = dict(zip(('branch', 'campaign', 'scope', 'flags', 'scale_K', 'scale_F',
                        'application_u', 'calibration_u', 'runtime_u'), raw_sel))
        for k in ('application_u', 'calibration_u', 'runtime_u'): sel[k] = tuple(sel[k])
        selection = SimpleNamespace(**sel)
    details = SimpleNamespace(application_scope=app_scope, fluid=fluid, calibration=list(calibration), selection=selection)
    if raw_ext is None: return value, details, None
    tp, ga, have_ref, ref_mm = raw_ext[:4]
    st, pt, ge, tf = raw_ext[4:8] if len(raw_ext) >= 8 else (False, False, False, ())
    sf_mode, raw_sf_sum = raw_ext[8:10] if len(raw_ext) >= 10 else ('', None)
    extension = SimpleNamespace(
        transfer_policy=tp, geometry_application=ga, have_reference_geometry=int(have_ref),
        reference_geometry_mm=tuple(ref_mm) if have_ref and ref_mm is not None else (0., 0.),
        size_transfer=bool(st), port_transfer=bool(pt), geometry_extrapolation=bool(ge), transfer_flags=tuple(tf),
        scale_forchheimer_mode=str(sf_mode) if sf_mode else '',
        scale_forchheimer_summary=_summary_ns(raw_sf_sum) if raw_sf_sum is not None else None)
    return value, details, extension
def port_2d_record(raw):
    return SimpleNamespace(**dict(zip(('direction', 'inlet_center_m', 'inlet_width_m',
                                       'outlet_center_m', 'outlet_width_m', 'uniform_inlet'), raw)))
def port_3d_record(raw):
    direction, active, values, present = raw
    return SimpleNamespace(direction=direction, active=active,
                           values=tuple(tuple(r) for r in values), present=tuple(tuple(r) for r in present))
def zone_region_record(raw):
    name, bounds, cell_mm, wall_mm = raw
    return SimpleNamespace(name=name, bounds=tuple(bounds), cell_length_mm=cell_mm, wall_thickness_mm=wall_mm)
