"""Adapt numerical checks to the native result module."""
import math
import operator
from typing import NamedTuple

import numpy as np

from tm1.data_types.numeric_inputs import reject_boolean
from tm1.run_control import run_warnings

from . import _native_result as native


class _RangeSample(NamedTuple):
    minimum: float
    maximum: float
    minimum_index: int
    maximum_index: int
    low: int
    high: int
    size: int
    nonfinite: int
    have_finite: bool


class _RangeDecision(NamedTuple):
    relative_extrapolation: float
    numerical_case: int
    relative_present: bool


_CONDITION_METRICS = ('T_out_hot_K', 'T_out_cold_K', 'Q_hot_W', 'Q_cold_W',
                      'dP_hot_frac', 'dP_cold_frac', 'Re_hot', 'Re_cold')


def _raw(name, *values):
    return native.call(name, *(reject_boolean(value) for value in values))


def collect_range(values, lower, upper):
    return _RangeSample(*_raw('collect_range', native.array(values), lower, upper))


def record_range(source, values, bounds, *, label, quantity, unit, absolute_tolerance=0.):
    """Record a model range with the native result collector."""
    def collect_with_tolerance(array, lower, upper):
        return collect_range(array, lower - absolute_tolerance, upper + absolute_tolerance)

    return run_warnings.record_range(source, values, bounds, label=label, quantity=quantity,
                                     unit=unit, collect=collect_with_tolerance if absolute_tolerance else collect_range)


def scalar_samples(values, lower, upper):
    return _raw('scalar_samples', native.array(values), lower, upper)


def parameter_bounds(lower, upper):
    return tuple(_raw('parameter_bounds', lower, upper))


def source_bounds(lower, upper):
    return _raw('source_bounds', lower, upper)


def range_values(lower, upper, minimum, maximum, hard):
    return _RangeDecision(*native.call('range_values', *(reject_boolean(value) for value in
                       (lower, upper, minimum, maximum)), int(hard) & 0xffffffff))


def array_checks(values):
    return native.call('array_checks', native.array(values))


def all_finite(values):
    field = native.array(values)
    return not field.size or native.call('array_checks', field)[0]


def phase2a(active_b, ratios, source_a, source_b, coupling_b, ledger_complete):
    reject_boolean(ratios)
    coupling_error = None
    try:
        coupling = native.array(coupling_b() if not active_b else ())
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        coupling_error = error
        coupling = native.array(())
    gates, epsilon, residual, normalization, checked = native.call(
        'phase2a', operator.index(active_b) & 0xffffffff, ratios, reject_boolean(source_a), reject_boolean(source_b),
        coupling, ledger_complete)
    if checked:
        if coupling_error is not None:
            raise coupling_error
        label, passed = gates[2]
        gates[2] = label, np.bool_(passed)
    return dict(gates=gates, eps_LTNE=epsilon, source_residual_W=residual, source_normalization_W=normalization)


def final_condition(values, *, converged, temperature_target, duty_target, pressure_limits, re_bounds, degeneration):
    """Return ordered rejection codes, warning flags and nonfinite metric names."""
    if temperature_target is None:
        kind, target = 2, duty_target
    else:
        kind, target = 1, temperature_target() if all_finite(values) else math.nan
    codes, low, high, degraded, exceeded, nonfinite = native.call(
        'final_condition', reject_boolean(values), bool(converged), kind,
        reject_boolean(target) if target is not None else math.nan, reject_boolean(pressure_limits),
        reject_boolean(re_bounds), reject_boolean(degeneration))
    flags = low[0], high[0], low[1], high[1], *degraded
    return codes, tuple(map(bool, flags)), tuple(map(bool, exceeded)), tuple(
        name for name, flag in zip(_CONDITION_METRICS, nonfinite) if flag)


def energy_ratio(ratio, tolerance):
    ratio, tolerance = native.scalar(ratio), native.scalar(tolerance)
    return math.isfinite(ratio) and math.isfinite(tolerance) and native.call('energy_ratio', ratio, tolerance)


def pressure_square(inlet):
    return _raw('pressure_square', inlet)


def outlet_pressure_squared(square, gas_constant, temperature, drag, length):
    return _raw('outlet_pressure_squared', square, gas_constant, temperature, drag, length)


def sound_speed(gamma, gas_constant, temperature):
    return _raw('sound_speed', gamma, gas_constant, temperature)


def mach_from_sound(speed, sound):
    return _raw('mach_from_sound', speed, sound)


def _field_output(name, values, *scalars):
    field = native.array(values)
    buffer = np.empty(field.size, dtype=np.float64)
    native.call(name, field, *(reject_boolean(value) for value in scalars), buffer)
    return buffer.reshape(field.shape)


def field_temperature_floor(temperature):
    return _field_output('field_temperature_floor', temperature)


def field_sound_speed(temperature, gamma, gas_constant):
    return _field_output('field_sound_speed', temperature, gamma, gas_constant)


def field_mach_max(speed, sound):
    return native.call('field_mach_max', native.array(speed), native.array(sound))


def pressure_flags(pressure, floor, allowance):
    return native.call('pressure_flags', native.scalar(pressure), native.scalar(floor), native.scalar(allowance))


def mach_limit_flags(mach, limit):
    mach = native.scalar(mach)
    if not math.isfinite(mach):
        return 1
    if isinstance(limit, np.ndarray) and limit.ndim:
        field = native.array(limit)
        result = native.call('mach_limit_array_flags', mach, field)
        if field.size != 1:
            bool(np.empty(field.shape, dtype=bool))
        return result
    return native.call('mach_limit_flags', mach, native.scalar(limit))


def _box(name, *values):
    if any(isinstance(value, (np.ndarray, list, tuple)) and np.ndim(value) > 0 for value in values):
        fields = [native.array(value) for value in values]
        try:
            shape = np.broadcast_shapes(*(field.shape for field in fields))
        except ValueError:
            # The native stage reports the shape error after its earlier operations.
            shape = (0,)
        output = np.empty(shape, dtype=np.float64)
        native.call(name + '_array', *fields, output)
        return output
    return native.call(name, *(native.scalar(value) for value in values))


def box_density_length(density, length):
    return _box('box_density_length', density, length)


def box_bulk_mass(density_length, height, depth):
    return _box('box_bulk_mass', density_length, height, depth)


def box_solid_mass(bulk_mass, epsilon):
    return _box('box_solid_mass', bulk_mass, epsilon)
