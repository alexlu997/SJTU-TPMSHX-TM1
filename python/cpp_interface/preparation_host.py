from contextlib import contextmanager
from types import SimpleNamespace
import numpy as np
from tm1.data_types.compute_config import Sco2NuConfig
from tm1.run_control.run_warnings import RangeRecord, current_warnings, range_diagnostics
from . import _native_properties, extensions
from ._native_diagnostics import native_error
from ._native_values import TOPOLOGIES

FLUIDS = ('air', 'water', 'sco2', 'co2')
_OPERATIONS = {
    'prepare_inlet_mass_capacities': ('capacities', 'capacities'),
    'resolve_inlet_flow': ('resolve_flow', 'resolve_flow'),
    'prepare_flow_case': ('case', 'prepare_case'),
}


def _sample(value, shape):
    have_finite, minimum, maximum, min_idx, max_idx, low, high, size, nonfinite = value
    ext = lambda s, i: (s, tuple(int(v) for v in np.unravel_index(i, shape))) if have_finite else None
    return dict(minimum=ext(minimum, min_idx), maximum=ext(maximum, max_idx),
                low=low, high=high, size=size, nonfinite=nonfinite)


def _range_record(value, bounds_list):
    source, side, stage, layout, label, quantity, unit, bounds_pair, shape, sample, last = value
    bounds = list(bounds_pair) if bounds_list else tuple(bounds_pair)
    return (*source, shape, (side, stage, layout)), RangeRecord(
        label, quantity, unit, bounds, **_sample(sample, shape), last=_sample(last, shape))


def _check_status(operation, status, message, failure, water_error, chi_error=None):
    if not status:
        return
    kind, side_code, _hp, _pf, raw_causes = failure
    side = 'AB'[side_code] if kind and side_code < 2 else None
    route = next((f'full_{d}' for d in ('2d', '3d') if operation.startswith(f'tpmshx_preparation_{d}_')), 'inlet')
    causes = [native_error('preparation', operation, status, msg, kind=ck, nested=True, side=side, water_error=water_error)
              for ck, msg in raw_causes]
    problem = native_error('preparation', operation, status, message, problem=chi_error if status != 2 and kind == 5 else None,
                           kind=kind, side=side, route=route, side_status='available' if side is not None else 'not_recorded',
                           observations=range_diagnostics(current_warnings() or {}, route),
                           causes=[c.diagnostic for c in causes], water_error=water_error)
    for outer, inner in zip([problem, *causes], causes):
        outer.__cause__ = inner
    raise problem


def _callback_tuple(validate_host_input, observe_range=None, observe_notice=None, observe_event=None, *, validate_grid_stage=False):
    on_event = (lambda k, lg, msg, code: observe_event(k, lg if k == 0 else '', msg if k in (0, 1, 2) else '',
                code, _native_properties._floating_events)) if observe_event is not None else None
    on_range = (lambda v, bl, cached, sc: observe_range(*_range_record(v, bool(bl)), bool(cached), sc)) if observe_range is not None else None
    return (on_event, validate_host_input, on_range, observe_notice, bool(validate_grid_stage))


def _loaded_module():
    return extensions.load('preparation')


def _copy_bytes_1d(raw):
    return np.frombuffer(raw, dtype=np.float64).copy() if raw else np.empty(0, dtype=np.float64)


@contextmanager
def _owned_handle(diag_name, call, water_error, chi_error):
    handle = None
    try:
        status, message, failure, handle = call()
        _check_status(diag_name, status, message, failure, water_error, chi_error)
        yield handle
    finally:
        if handle is not None:
            handle.close()


def _payload_2d(source):
    family = source.family
    if family == 'uniform':
        return None
    if family == 'continuous':
        return source.controls
    if family in ('zoned', 'stripe'):
        return dict(kind=source.kind, axis=source.axis, regions=source.regions, model=source.model)
    if family == 'sigmoid':
        return dict(kind=source.kind, axis=source.axis, regions=source.regions, model=source.model,
                    controls=source.controls, lut=source.lut)
    raise TypeError(f'unsupported 2D preparation family {family!r}')


def _owned_result(loaded, family, op_name, diag_name, source, options, callbacks, water_error, chi_error, *, defer_lut=False):
    payload = _payload_2d(source)
    return _owned_handle(
        diag_name,
        lambda: loaded.module.prepare_2d(
            family, op_name, source.base, source.explicit_targets, payload, options, callbacks, bool(defer_lut)),
        water_error, chi_error,
    )


@contextmanager
def _sigmoid_result(loaded, op_name, diag_name, source, options, callbacks, water_error, chi_error, load_table):
    with _owned_result(loaded, 'sigmoid', op_name, diag_name, source, options, callbacks,
                       water_error, chi_error, defer_lut=True) as initial:
        if not isinstance(initial, loaded.module.SigmoidPrefix):
            yield initial
            return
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
            if resumed is not None:
                resumed.close()
            table.close()


def operation(name, source, options, validate_host_input, water_error, observe_range=None, observe_notice=None,
              observe_event=None, *, chi_error=None, load_table=None):
    family = getattr(source, 'family', None)
    if family == 'zoned' and name == 'prepare_flow_case' and source.kind == 0:
        family = 'stripe'
    if family not in ('uniform', 'continuous', 'zoned', 'sigmoid', 'stripe'):
        raise TypeError(f'unsupported 2D preparation input type {type(source).__name__}')
    op_name, diag_sfx = _OPERATIONS[name]
    diag_name = f'tpmshx_preparation_2d_{family}_{diag_sfx}_v1'
    callbacks = _callback_tuple(validate_host_input, observe_range, observe_notice, observe_event,
                                validate_grid_stage=validate_host_input is not None)
    loaded = _loaded_module()
    if family == 'sigmoid' and load_table is not None:
        return _sigmoid_result(loaded, op_name, diag_name, source, options, callbacks, water_error, chi_error, load_table)
    return _owned_result(loaded, family, op_name, diag_name, source, options, callbacks, water_error, chi_error, defer_lut=False)


def volume_operation(name, source, options, validate_host_input, policy, water_error):
    family = getattr(source, 'family', None)
    if family not in ('continuous', 'spatial'):
        raise TypeError(f'unsupported 3D preparation input type {type(source).__name__}')
    op_name, diag_sfx = _OPERATIONS[name]
    diag_name = f'tpmshx_preparation_3d_{family}_{diag_sfx}_v1'
    callbacks = _callback_tuple(validate_host_input, observe_range=policy.observe_range,
                                observe_notice=policy.observe_notice, observe_event=policy.observe_event,
                                validate_grid_stage=False)
    payload = source.controls if family == 'continuous' else source.cells
    loaded = _loaded_module()
    return _owned_handle(
        diag_name,
        lambda: loaded.module.prepare_3d(family, op_name, source.base, source.explicit_targets, payload, options, callbacks),
        water_error, policy.chi_error,
    )


def pack_options(*, chi_error, chi, allow, per_cell_hx_transfer=False,
                 allow_nonuniform_cell_length=False, allow_coupled_lt_sensitivity=False):
    return {
        'chi_tag': 2 if chi_error is not None else int(chi is not None),
        'allow_extrapolation': bool(allow),
        'chi': 0. if chi is None else float(chi),
        'per_cell_hx_transfer': bool(per_cell_hx_transfer),
        'allow_nonuniform_cell_length': bool(allow_nonuniform_cell_length),
        'allow_coupled_lt_sensitivity': bool(allow_coupled_lt_sensitivity),
    }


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
        if not isinstance(ref, ModelRef):
            raise TypeError('model resource must be a ModelRef')
        params = ref.parameters
        if index < 2:
            if set(params) - {'fluid', 'sco2_nu'} or 'fluid' not in params:
                raise ValueError('fluid model requires fluid and optional sco2_nu parameters')
            fluid = params['fluid']
            if (ref.name == 'co2_fluid') != (fluid == 'co2'):
                raise ValueError('CO2 requires its versioned fluid resource')
            norm = fluid.strip().lower() if hasattr(fluid, 'strip') else None
            if norm not in ('air', 'co2', 'sco2', 'water'):
                raise ValueError(f"unknown fluid {fluid!r}; known: ['air', 'co2', 'sco2', 'water']")
            if params['sco2_nu'] != recorded:
                raise ValueError(f'prepared Nu settings and fluid {"AB"[index]} resource disagree')
            resources.append((ref.name, ref.version, norm, Sco2NuConfig(**params['sco2_nu']).validate()))
        elif index == 2:
            if params:
                raise ValueError('geometry resource takes no fixed parameters')
            resources.append((ref.name, ref.version, None, None))
        else:
            if set(params) != {'topology'}:
                raise ValueError('Darcy-Forchheimer resource requires topology')
            resources.append((ref.name, ref.version, params['topology'], None))
    return resources


def model_evidence(raw_evidence):
    raw_nu, raw_co2 = raw_evidence['nu'], raw_evidence['co2']
    if raw_nu['mode']:
        nu = SimpleNamespace(
            mode=raw_nu['mode'], model_version=raw_nu['model_version'],
            alpha=tuple(raw_nu['alpha']), interpretation=raw_nu['interpretation'],
            parameter_version=raw_nu['parameter_version'], source=raw_nu['source'],
            applicability=raw_nu['applicability'],
        )
    else:
        nu = SimpleNamespace(
            mode=raw_nu['mode'], model_version=raw_nu['model_version'],
            coefficients=[(n, tuple(r)) for n, r in zip(TOPOLOGIES, raw_nu['coefficients'], strict=True)],
        )
    if raw_co2 is None:
        return nu, None
    co2_map = dict(raw_co2)
    for k in ('sides', 're_range', 'pr_range'):
        co2_map[k] = tuple(co2_map[k])
    return nu, SimpleNamespace(active=1, **co2_map)


def _summary_ns(raw):
    return SimpleNamespace(**raw)


def drag_evidence(raw_drag):
    b, det, ext = raw_drag['base'], raw_drag['details'], raw_drag['extension']
    value = SimpleNamespace(
        base_permeability=_summary_ns(b['base_permeability']),
        base_forchheimer=_summary_ns(b['base_forchheimer']),
        applied_permeability=_summary_ns(b['applied_permeability']),
        applied_forchheimer=_summary_ns(b['applied_forchheimer']),
        scale_permeability=b['scale_permeability'],
        scale_forchheimer=b['scale_forchheimer'],
        campaign=b['campaign'],
        scope=b['scope'],
    )
    raw_sel = det['selection']
    if raw_sel is None:
        selection = None
    else:
        sel = dict(raw_sel)
        for k in ('application_u', 'calibration_u', 'runtime_u'):
            sel[k] = tuple(sel[k])
        selection = SimpleNamespace(**sel)
    details = SimpleNamespace(
        application_scope=det['application_scope'],
        fluid=det['fluid'],
        calibration=list(det['calibration']),
        selection=selection,
    )
    if ext is None:
        return value, details, None
    have_ref = bool(ext['have_reference_geometry'])
    ref_mm = ext['reference_geometry_mm']
    raw_sf_sum = ext['scale_forchheimer_summary']
    extension = SimpleNamespace(
        transfer_policy=ext['transfer_policy'],
        geometry_application=ext['geometry_application'],
        have_reference_geometry=int(have_ref),
        reference_geometry_mm=tuple(ref_mm) if have_ref and ref_mm is not None else (0., 0.),
        size_transfer=bool(ext['size_transfer']),
        port_transfer=bool(ext['port_transfer']),
        geometry_extrapolation=bool(ext['geometry_extrapolation']),
        transfer_flags=tuple(ext['transfer_flags']),
        scale_forchheimer_mode=str(ext['scale_forchheimer_mode']) if ext['scale_forchheimer_mode'] else '',
        scale_forchheimer_summary=_summary_ns(raw_sf_sum) if raw_sf_sum is not None else None,
    )
    return value, details, extension


def port_2d_record(raw):
    return SimpleNamespace(**raw)


def port_3d_record(raw):
    return SimpleNamespace(
        direction=raw['direction'],
        active=raw['active'],
        values=tuple(tuple(r) for r in raw['values']),
        present=tuple(tuple(r) for r in raw['present']),
    )


def zone_region_record(raw):
    return SimpleNamespace(
        name=raw['name'],
        bounds=tuple(raw['bounds']),
        cell_length_mm=raw['cell_length_mm'],
        wall_thickness_mm=raw['wall_thickness_mm'],
    )
