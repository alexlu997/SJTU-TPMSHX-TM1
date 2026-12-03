"""Query a single inlet without a mesh or a prepared case."""
import numpy as np

from tm1.run_control.run_warnings import RangeRecord, current_warnings, range_diagnostics
from . import _native_properties, extensions
from ._native_diagnostics import native_error
from ._native_values import geometry_topology, real_scalar


_FLUIDS = ('air', 'water', 'sco2', 'co2')


def _sample_dict(sample_tuple, shape):
    have_finite, minimum, maximum, min_idx, max_idx, low, high, size, nonfinite = sample_tuple

    def extreme(value, index):
        if not have_finite:
            return None
        coords = tuple(int(item) for item in np.unravel_index(index, shape))
        return value, coords

    return dict(minimum=extreme(minimum, min_idx), maximum=extreme(maximum, max_idx),
                low=low, high=high, size=size, nonfinite=nonfinite)


def _range_record(range_tuple, bounds_list):
    source, side, stage, layout, label, quantity, unit, bounds, shape, sample, last = range_tuple
    context = (side, stage, layout)
    limits = list(bounds) if bounds_list else tuple(bounds)
    record = RangeRecord(label, quantity, unit, limits,
                         **_sample_dict(sample, shape), last=_sample_dict(last, shape))
    return (*source, shape, context), record


def _check_status(operation, status, text, kind, side_code, causes_data, water_error):
    if not status:
        return
    side = 'AB'[side_code] if kind and side_code < 2 else None
    causes = []
    for item_kind, message in causes_data:
        cause = native_error('preparation', operation, status, message, kind=item_kind, nested=True,
                             side=side, water_error=water_error)
        causes.append(cause)
    problem = native_error('preparation', operation, status, text, kind=kind, side=side, route='inlet',
                           side_status='available' if side is not None else 'not_recorded',
                           observations=range_diagnostics(current_warnings() or {}, 'inlet'),
                           causes=[item.diagnostic for item in causes], water_error=water_error)
    for outer, inner in zip([problem, *causes], causes):
        outer.__cause__ = inner
    raise problem


def query_values(topology, cell, wall, velocity, temperature, pressure, fluid_name,
                 selection, geometry, observe, notice, observe_event, property_error, water_error, *,
                 records, exact_co2_drag, co2_geometry=False, validate_geometry=None, validate_model=None):
    """Return the inlet values. A cached query also returns geometry and copies the source evidence into records."""
    def real(value, name):
        return real_scalar(value, name=name, allow_nonfinite=True)

    cached = geometry is None
    if not cached:
        diameter, epsilon = real(geometry['D_h'], 'D_h'), real(geometry['epsilon_A'], 'epsilon_A')
    length, thickness = real(cell, 'L_cell_mm'), real(wall, 't_mm')
    speed, temp = real(velocity, 'u'), real(temperature, 'T')
    press = real(pressure, 'P')
    nu_tuple = None
    if selection is not None:
        mode = {'cfd_smooth': 0, 'experimental': 1}.get(selection.mode, 2)
        alphas = tuple(real(getattr(selection, name), name) if getattr(selection, name) is not None else None
                       for name in ('alpha_D', 'alpha_G'))
        nu_tuple = (mode, alphas, selection.parameter_version, selection.source, selection.applicability)
    key = (geometry_topology(topology), length, thickness, _FLUIDS.index(fluid_name),
           speed, temp, press, nu_tuple, bool(co2_geometry))

    def validate(stage, step):
        if stage != 4:
            raise RuntimeError(f'unknown property query host stage {stage}')
        if step == 10 and validate_geometry is not None:
            validate_geometry()
        elif cached and step == 0 and validate_model is not None:
            validate_model()

    def on_event(kind, logger, message, floating_event):
        if observe_event is not None:
            observe_event(kind, logger if kind == 0 else '', message if kind in (0, 1, 2) else '',
                          floating_event, _native_properties._floating_events)

    def on_range(range_tuple, bounds_list, is_cached, scalar):
        if observe is not None:
            observe(*_range_record(range_tuple, bool(bounds_list)), bool(is_cached), scalar)

    def on_notice(kind, side, value, message):
        if notice is not None:
            notice(kind, side, value, message)

    callbacks = (
        on_event if observe_event is not None else None,
        validate,
        on_range if observe is not None else None,
        on_notice if notice is not None else None,
    )
    module = extensions.load('preparation').module
    operation = 'tpmshx_preparation_cached_inlet_v1' if cached else 'tpmshx_query_inlet_properties_v2'
    if cached:
        status, text, failure, payload = module.query_cached_inlet(key, callbacks)
    else:
        status, text, failure, payload = module.query_inlet_properties(
            key, diameter, epsilon, bool(exact_co2_drag), callbacks)
    if status:
        kind, side, have_property, prop_failure, causes_data = failure
        if have_property:
            reason, _, _, _, _, _, _, _, fp_cause, fp_events, _ = prop_failure
            if cached and status == 1 and reason in (1, 2, 3, 4) and not fp_cause:
                _native_properties.raise_geometry_error(operation, reason, topology, cell, wall, text)
            _native_properties._floating_events(fp_events)
            if fp_cause:
                raise native_error('preparation', operation, status, text,
                                   cause=fp_cause, events=tuple(fp_events))
            try:
                cause = causes_data[0][1] if causes_data else None
                property_error(status, text, cause)
            except ValueError as problem:
                native_error('preparation', operation, status, text, problem=problem,
                             T_K=temp, P_abs_Pa=press, state_reason=reason)
                raise
        _check_status(operation, status, text, kind, side, causes_data, water_error)
    if not cached:
        return list(payload)
    geom, values, ranges, warnings_list = payload
    for range_tuple, bounds_list in ranges:
        range_key, record = _range_record(range_tuple, bool(bounds_list))
        records[range_key[:-1]] = record
    for i, warning_text in enumerate(warnings_list):
        records['native-preparation', i] = warning_text
    return tuple(geom), list(values)
