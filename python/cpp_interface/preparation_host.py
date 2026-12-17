"""Pack preparation callbacks and release their native results."""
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
    def extreme(scalar, flat_index):
        if not have_finite:
            return None
        index = tuple(int(item) for item in np.unravel_index(flat_index, shape))
        return scalar, index
    return dict(minimum=extreme(minimum, min_idx), maximum=extreme(maximum, max_idx),
                low=low, high=high, size=size, nonfinite=nonfinite)


def _range_record(value, bounds_list):
    (source, side, stage, layout, label, quantity, unit,
     bounds_pair, shape, sample, last) = value
    bounds = list(bounds_pair) if bounds_list else tuple(bounds_pair)
    record = RangeRecord(label, quantity, unit, bounds,
                         **_sample(sample, shape), last=_sample(last, shape))
    return (*source, shape, (side, stage, layout)), record


def _check_status(operation, status, message, failure, water_error, chi_error=None):
    if not status:
        return
    kind, side_code, _have_property, _prop_failure, raw_causes = failure
    side = 'AB'[side_code] if kind and side_code < 2 else None
    route = next((f'full_{dimension}' for dimension in ('2d', '3d')
                  if operation.startswith(f'tpmshx_preparation_{dimension}_')), 'inlet')
    causes = []
    for cause_kind, cause_message in raw_causes:
        cause = native_error('preparation', operation, status, cause_message, kind=cause_kind, nested=True,
                             side=side, water_error=water_error)
        causes.append(cause)
    host_error = chi_error if status != 2 and kind == 5 else None
    problem = native_error('preparation', operation, status, message, problem=host_error,
                           kind=kind, side=side, route=route,
                           side_status='available' if side is not None else 'not_recorded',
                           observations=range_diagnostics(current_warnings() or {}, route),
                           causes=[item.diagnostic for item in causes], water_error=water_error)
    for outer, inner in zip([problem, *causes], causes):
        outer.__cause__ = inner
    raise problem


def _callback_tuple(validate_host_input, observe_range=None, observe_notice=None, observe_event=None, *,
                    validate_grid_stage=False):
    """Build the 5-tuple passed to nanobind preparation entries."""
    def on_event(kind, logger, message, code):
        if observe_event is not None:
            observe_event(kind, logger if kind == 0 else '', message if kind in (0, 1, 2) else '',
                          code, _native_properties._floating_events)

    def on_range(value, bounds_list, cached, scalar):
        if observe_range is not None:
            observe_range(*_range_record(value, bool(bounds_list)), bool(cached), scalar)

    return (
        on_event if observe_event is not None else None,
        validate_host_input,
        on_range if observe_range is not None else None,
        observe_notice,
        bool(validate_grid_stage),
    )


def _loaded_module():
    return extensions.load('preparation')


def _copy_bytes_1d(raw):
    return np.frombuffer(raw, dtype=np.float64).copy() if raw else np.empty(0, dtype=np.float64)


def operation(name, source, options, validate_host_input, water_error, observe_range=None, observe_notice=None,
              observe_event=None, *, chi_error=None, load_table=None):
    family = getattr(source, 'family', None)
    if family == 'zoned' and name == 'prepare_flow_case' and source.kind == 0:
        family = 'stripe'
    if family not in ('uniform', 'continuous', 'zoned', 'sigmoid', 'stripe'):
        raise TypeError(f'unsupported 2D preparation input type {type(source).__name__}')
    entry_suffix, diag_suffix = _OPERATIONS[name]
    entry_name = f'prepare_2d_{family}_{entry_suffix}'
    diag_name = f'tpmshx_preparation_2d_{family}_{diag_suffix}_v1'
    callbacks = _callback_tuple(validate_host_input, observe_range, observe_notice,
                                observe_event, validate_grid_stage=validate_host_input is not None)
    loaded = _loaded_module()
    if family == 'sigmoid' and load_table is not None:
        return _sigmoid_result(loaded, entry_name, diag_name, source, options, callbacks, water_error, chi_error, load_table)
    return _owned_result(loaded, entry_name, diag_name, source, options, callbacks, water_error, chi_error, defer_lut=False)


def _call_2d(module, entry_name, source, options, callbacks, *, defer_lut=False):
    call = getattr(module, entry_name)
    family = source.family
    if family == 'uniform':
        return call(source.base, source.explicit_targets, options, callbacks)
    if family == 'continuous':
        return call(source.base, source.explicit_targets, source.controls, options, callbacks)
    if family == 'zoned':
        return call(source.base, source.explicit_targets, source.kind, source.axis,
                    source.regions, source.model, options, callbacks)
    if family == 'sigmoid':
        return call(source.base, source.explicit_targets, source.kind, source.axis,
                    source.regions, source.model, source.controls, source.lut,
                    bool(defer_lut), options, callbacks)
    raise TypeError(f'unsupported 2D preparation family {family!r}')


@contextmanager
def _owned_result(loaded, entry_name, diag_name, source, options, callbacks, water_error, chi_error, *, defer_lut=False):
    """Keep the native handle live until the consumer detaches it, then close deterministically."""
    handle = None
    try:
        status, message, failure, handle = _call_2d(loaded.module, entry_name, source, options, callbacks, defer_lut=defer_lut)
        _check_status(diag_name, status, message, failure, water_error, chi_error)
        yield handle
    finally:
        if handle is not None:
            handle.close()


@contextmanager
def _sigmoid_result(loaded, entry_name, diag_name, source, options, callbacks, water_error, chi_error, load_table):
    with _owned_result(loaded, entry_name, diag_name, source, options, callbacks,
                       water_error, chi_error, defer_lut=True) as initial:
        if not isinstance(initial, loaded.module.SigmoidPrefix):
            yield initial
            return
        table = load_table(TOPOLOGIES[source.topology], initial.resolution,
                           _copy_bytes_1d(initial.cell_mm_bytes()), _copy_bytes_1d(initial.wall_mm_bytes()), loaded)
        resumed = None
        try:
            native_table = getattr(table, '_native', None)
            if native_table is not None:
                status, message, failure, resumed = initial.resume_table(native_table, callbacks)
            else:
                axes = table.axis(0, False), table.axis(1, False)
                porosity, area = table.arrays()
                status, message, failure, resumed = initial.resume_raw(
                    table.topology, table.resolution, axes[0], axes[1],
                    porosity, area, *table.fast_flags, callbacks)
            _check_status(diag_name, status, message, failure, water_error, chi_error)
            yield resumed
        finally:
            if resumed is not None:
                resumed.close()
            table.close()


def volume_operation(name, source, options, validate_host_input, policy, water_error):
    family = getattr(source, 'family', None)
    if family not in ('continuous', 'spatial'):
        raise TypeError(f'unsupported 3D preparation input type {type(source).__name__}')
    entry_suffix, diag_suffix = _OPERATIONS[name]
    entry_name = f'prepare_3d_{family}_{entry_suffix}'
    diag_name = f'tpmshx_preparation_3d_{family}_{diag_suffix}_v1'
    callbacks = _callback_tuple(validate_host_input, observe_range=policy.observe_range,
                                observe_notice=policy.observe_notice, observe_event=policy.observe_event,
                                validate_grid_stage=False)
    loaded = _loaded_module()
    return _owned_volume_result(loaded, entry_name, diag_name, source, options, callbacks, water_error, policy.chi_error)


@contextmanager
def _owned_volume_result(loaded, entry_name, diag_name, source, options, callbacks, water_error, chi_error):
    """Keep the native 3D handle live until the consumer detaches it, then close deterministically."""
    handle = None
    try:
        call = getattr(loaded.module, entry_name)
        payload = source.controls if source.family == 'continuous' else source.cells
        status, message, failure, handle = call(source.base, source.explicit_targets, payload, options, callbacks)
        _check_status(diag_name, status, message, failure, water_error, chi_error)
        yield handle
    finally:
        if handle is not None:
            handle.close()


def pack_nu(settings):
    """Pack Sco2NuConfig into the 5-tuple accepted by nanobind preparation entries."""
    return (
        int(settings.mode == 'experimental'),
        (settings.alpha_D, settings.alpha_G),
        settings.parameter_version,
        settings.source,
        settings.applicability,
    )


def validate_saved_resources(case, settings):
    """Check the saved model roles and return the resources in solver order."""
    from tm1.data_types.model_refs import ModelRef

    roles = case.metadata['model_roles']
    names = ('fluid_A', 'fluid_B', 'geometry', 'darcy_forchheimer')
    if set(roles) != set(names) or sorted(roles.values()) != list(range(len(case.model_refs))):
        raise ValueError(f"{case.grid['dimension']}D model roles must account for every recorded resource")
    recorded_settings = case.parameters['sco2_nu'] if case.grid['dimension'] == 3 else vars(settings)
    resources = []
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
            try:
                normalized = fluid.strip().lower()
            except AttributeError:
                normalized = None
            if normalized not in ('air', 'co2', 'sco2', 'water'):
                raise ValueError(f"unknown fluid {fluid!r}; known: ['air', 'co2', 'sco2', 'water']")
            if params['sco2_nu'] != recorded_settings:
                raise ValueError(f'prepared Nu settings and fluid {"AB"[index]} resource disagree')
            selection = Sco2NuConfig(**params['sco2_nu']).validate()
            resources.append((ref.name, ref.version, normalized, selection))
        elif index == 2:
            if params:
                raise ValueError('geometry resource takes no fixed parameters')
            resources.append((ref.name, ref.version, None, None))
        elif index == 3:
            if set(params) != {'topology'}:
                raise ValueError('Darcy-Forchheimer resource requires topology')
            resources.append((ref.name, ref.version, params['topology'], None))
    return resources


def model_evidence(raw_evidence):
    """Unpack the nanobind model evidence tuple into host SimpleNamespaces."""
    raw_nu, raw_co2 = raw_evidence
    (mode, model_version, alpha, interpretation,
     parameter_version, source, applicability, coefficients) = raw_nu
    nu = SimpleNamespace(mode=mode, model_version=model_version)
    if mode:
        nu.alpha = tuple(alpha)
        nu.interpretation = interpretation
        nu.parameter_version = parameter_version
        nu.source = source
        nu.applicability = applicability
    else:
        nu.coefficients = [(name, tuple(row)) for name, row in zip(TOPOLOGIES, coefficients, strict=True)]
    if raw_co2 is None:
        co2 = None
    else:
        (sides, version, application_version, pressure_model,
         pressure_multiplier, scale_K, scale_F, nu_multiplier, nu_floor_multiplier,
         correction_source, property_model, common_geometry, re_range, pr_range) = raw_co2
        co2 = SimpleNamespace(
            active=1, sides=tuple(sides), version=version, application_version=application_version,
            pressure_model=pressure_model, pressure_multiplier=pressure_multiplier,
            scale_K=scale_K, scale_F=scale_F, nu_multiplier=nu_multiplier,
            nu_floor_multiplier=nu_floor_multiplier, correction_source=correction_source,
            property_model=property_model, common_geometry=common_geometry,
            re_range=tuple(re_range), pr_range=tuple(pr_range),
        )
    return nu, co2


def _summary_ns(raw):
    return SimpleNamespace(minimum=raw[0], maximum=raw[1], scalar=raw[2])


def drag_evidence(raw_drag):
    """Unpack one nanobind D-F evidence tuple into host SimpleNamespaces."""
    raw_base, raw_details, raw_ext = raw_drag
    (base_K, base_cF, applied_K, applied_cF,
     scale_K, scale_cF, campaign, scope) = raw_base
    value = SimpleNamespace(
        base_permeability=_summary_ns(base_K),
        base_forchheimer=_summary_ns(base_cF),
        applied_permeability=_summary_ns(applied_K),
        applied_forchheimer=_summary_ns(applied_cF),
        scale_permeability=scale_K,
        scale_forchheimer=scale_cF,
        campaign=campaign,
        scope=scope,
    )
    app_scope, fluid, calibration, raw_sel = raw_details
    if raw_sel is None:
        selection = None
    else:
        (branch, sel_campaign, sel_scope, flags, sel_scale_K, sel_scale_F,
         app_u, cal_u, run_u) = raw_sel
        selection = SimpleNamespace(
            branch=branch, campaign=sel_campaign, scope=sel_scope, flags=flags,
            scale_K=sel_scale_K, scale_F=sel_scale_F,
            application_u=tuple(app_u), calibration_u=tuple(cal_u), runtime_u=tuple(run_u),
        )
    details = SimpleNamespace(
        application_scope=app_scope, fluid=fluid,
        calibration=list(calibration), selection=selection,
    )
    if raw_ext is None:
        extension = None
    else:
        scale_f_mode = ''
        scale_f_summary = None
        if len(raw_ext) >= 10:
            (transfer_policy, geometry_application, have_ref, ref_mm,
             size_transfer, port_transfer, geometry_extrapolation, transfer_flags,
             scale_f_mode, raw_scale_summary) = raw_ext[:10]
            scale_f_summary = _summary_ns(raw_scale_summary) if raw_scale_summary is not None else None
        elif len(raw_ext) >= 8:
            (transfer_policy, geometry_application, have_ref, ref_mm,
             size_transfer, port_transfer, geometry_extrapolation, transfer_flags) = raw_ext
        else:
            transfer_policy, geometry_application, have_ref, ref_mm = raw_ext
            size_transfer = port_transfer = geometry_extrapolation = False
            transfer_flags = ()
        extension = SimpleNamespace(
            transfer_policy=transfer_policy,
            geometry_application=geometry_application,
            have_reference_geometry=int(have_ref),
            reference_geometry_mm=tuple(ref_mm) if have_ref and ref_mm is not None else (0., 0.),
            size_transfer=bool(size_transfer),
            port_transfer=bool(port_transfer),
            geometry_extrapolation=bool(geometry_extrapolation),
            transfer_flags=tuple(transfer_flags),
            scale_forchheimer_mode=str(scale_f_mode) if scale_f_mode else '',
            scale_forchheimer_summary=scale_f_summary,
        )
    return value, details, extension


def port_2d_record(raw):
    direction, in_ctr, in_w, out_ctr, out_w, uniform = raw
    return SimpleNamespace(
        direction=direction, inlet_center_m=in_ctr, inlet_width_m=in_w,
        outlet_center_m=out_ctr, outlet_width_m=out_w, uniform_inlet=uniform,
    )


def port_3d_record(raw):
    direction, active, values, present = raw
    return SimpleNamespace(
        direction=direction, active=active,
        values=tuple(tuple(row) for row in values),
        present=tuple(tuple(row) for row in present),
    )


def zone_region_record(raw):
    name, bounds, cell_mm, wall_mm = raw
    return SimpleNamespace(
        name=name, bounds=tuple(bounds),
        cell_length_mm=cell_mm, wall_thickness_mm=wall_mm,
    )
