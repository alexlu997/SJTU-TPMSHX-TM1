"""Adapt numerical check inputs to the independent result library."""
import ctypes as ct
import math

import numpy as np

from tm1.run_control import run_warnings

from . import _native_result as native

_Array = native._Array
_Size, _UInt = native._Size, native._UInt
_Double = ct.c_double
_DoubleP = ct.POINTER(_Double)


class _RangeSample(ct.Structure):
    _fields_ = [('minimum', _Double), ('maximum', _Double),
                ('minimum_index', _Size), ('maximum_index', _Size),
                ('low', _Size), ('high', _Size), ('size', _Size), ('nonfinite', _Size),
                ('have_finite', _UInt)]


class _ScalarSamples(ct.Structure):
    _fields_ = [('indices', _Size * 8), ('count', _Size)]


class _SourceBounds(ct.Structure):
    _fields_ = [('lower', _Double), ('upper', _Double), ('allowance_fraction', _Double), ('positive', _UInt)]


class _RangeDecision(ct.Structure):
    _fields_ = [('relative_extrapolation', _Double), ('numerical_case', _UInt), ('relative_present', _UInt)]


class _ArrayChecks(ct.Structure):
    _fields_ = [('all_finite', _UInt), ('all_zero', _UInt)]


class _RecordedRatio(ct.Structure):
    _fields_ = [('present', _UInt), ('value', _Double)]


class _Gate(ct.Structure):
    _fields_ = [('label', ct.c_char_p), ('passed', _UInt)]


class _Phase2a(ct.Structure):
    _fields_ = [('gates', _Gate * 6), ('gate_count', _Size), ('source_residual', _Double),
                ('source_normalization', _Double), ('epsilon_ltne', _Double), ('coupling_checked', _UInt)]


class _Condition(ct.Structure):
    _fields_ = [(name, _Double) for name in ('T_out_hot_K', 'T_out_cold_K', 'Q_hot_W', 'Q_cold_W',
                'dP_hot_frac', 'dP_cold_frac', 'Re_hot', 'Re_cold')] + [
        ('converged', _UInt), ('target_kind', _UInt), ('target', _Double), ('pressure_limit_frac', _Double * 2),
        ('re_bounds', (_Double * 2) * 2), ('degeneration_frac', _Double)]


class _ConditionResult(ct.Structure):
    _fields_ = [('reasons', ct.c_char_p * 3), ('reason_count', _Size), ('re_low', _UInt * 2),
                ('re_high', _UInt * 2), ('pressure_degraded', _UInt * 2), ('pressure_exceeded', _UInt * 2),
                ('nonfinite', _UInt * 8)]


def _call(name, signature, *arguments, version=1):
    native.call(f'tpmshx_result_{name}_v{version}', signature, *arguments)


def _output(name, signature, arguments, kind, *, version=1):
    result = kind()
    _call(name, [*signature, ct.POINTER(kind)], *arguments, ct.byref(result), version=version)
    return result


def _pointer(array):
    return array.ctypes.data_as(_DoubleP) if array.size else None


def saved_gate_names(library):
    """Read the ordered names once for this result image."""
    if not hasattr(library, 'saved_gate_names'):
        read = library.bind('tpmshx_result_saved_gate_name_v1', [_Size], ct.c_char_p)
        names = []
        while (name := read(len(names))) is not None:
            names.append(name.decode('utf-8'))
        library.saved_gate_names = tuple(names)
    return library.saved_gate_names


def ports_complete(mass, direction, inlet, outlet, *, solver_library=None):
    """Read port completeness from the selected image."""
    faces = [native.array(value) for value in mass]
    masks = [native.array(np.asarray(value, dtype=np.float64)) for value in (inlet, outlet)]
    complete = _UInt()
    symbol = 'tpmshx_result_ports_complete_v1' if solver_library is None else 'tpmshx_stage_ports_complete_v1'
    native.call(symbol, [ct.POINTER(_Array), _Size, _UInt, ct.POINTER(_Array), ct.POINTER(_UInt)],
                (_Array * len(faces))(*(face.raw for face in faces)), len(faces), direction,
                (_Array * 2)(*(mask.raw for mask in masks)), ct.byref(complete), library=solver_library)
    return bool(complete.value)


def collect_range(values, lower, upper):
    packed = native.array(values)
    return _output('collect_range', [_Array, _Double, _Double], (packed.raw, lower, upper), _RangeSample)


def record_range(source, values, bounds, *, label, quantity, unit):
    """Record a model range with the native result collector."""
    return run_warnings.record_range(source, values, bounds, label=label, quantity=quantity,
                                     unit=unit, collect=collect_range)


def scalar_samples(values, lower, upper):
    packed = native.array(values)
    result = _output('scalar_samples', [_Array, _Double, _Double], (packed.raw, lower, upper), _ScalarSamples)
    return tuple(int(index) for index in result.indices[:result.count])


def parameter_bounds(lower, upper):
    output = (_Double * 2)()
    _call('parameter_bounds', [_Double, _Double, _DoubleP, _Size], lower, upper, output, 2)
    return tuple(output)


def source_bounds(lower, upper):
    result = _output('source_bounds', [_Double, _Double], (lower, upper), _SourceBounds)
    return (result.lower, result.upper), bool(result.positive), result.allowance_fraction


def range_values(lower, upper, minimum, maximum, hard):
    return _output('range_values', [_Double] * 4 + [_UInt],
                   (lower, upper, minimum, maximum, int(hard)), _RangeDecision)


def array_checks(values):
    packed = native.array(values)
    result = _output('array_checks', [_Array], (packed.raw,), _ArrayChecks)
    return bool(result.all_finite), bool(result.all_zero)


def all_finite(values):
    packed = native.array(values)
    if not packed.owner.size:
        return True
    result = _output('array_checks', [_Array], (packed.raw,), _ArrayChecks)
    return bool(result.all_finite)


def phase2a(active_b, ratios, source_a, source_b, coupling_b, ledger_complete):
    values = (_RecordedRatio * 4)(*(_RecordedRatio(value is not None, value if value is not None else math.nan)
                                     for value in ratios))
    coupling_error = None
    try:
        coupling = native.array(coupling_b() if not active_b else ())
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        coupling_error = error
        coupling = native.array(())
    result = _output('phase2a', [_UInt, ct.POINTER(_RecordedRatio), _Double, _Double, _Array, ct.c_int32],
                     (active_b, values, source_a, source_b, coupling.raw, ledger_complete), _Phase2a)
    gates = [(gate.label.decode('utf-8'), bool(gate.passed)) for gate in result.gates[:result.gate_count]]
    if result.coupling_checked:
        if coupling_error is not None:
            raise coupling_error
        label, passed = gates[2]
        gates[2] = label, np.bool_(passed)
    return dict(gates=gates,
                eps_LTNE=result.epsilon_ltne, source_residual_W=result.source_residual,
                source_normalization_W=result.source_normalization)


def final_condition(values, *, converged, temperature_target, duty_target, pressure_limits, re_bounds, degeneration):
    """Return ordered rejection codes and independent warning flags for one final forward run.

    Also return the hot and cold pressure rejection flags and the names of the nonfinite metrics.
    """
    if temperature_target is None:
        kind, target = 2, duty_target
    else:
        kind, target = 1, temperature_target() if all_finite(values) else math.nan
    pair = _Double * 2
    row = _Condition(*values, bool(converged), kind, target if target is not None else math.nan,
                     pair(*pressure_limits), (pair * 2)(*(pair(*limits) for limits in re_bounds)), degeneration)
    result = _output('final_condition', [ct.POINTER(_Condition)], (ct.byref(row),), _ConditionResult, version=2)
    codes = [code.decode('utf-8') for code in result.reasons[:result.reason_count]]
    flags = (result.re_low[0], result.re_high[0], result.re_low[1], result.re_high[1], *result.pressure_degraded)
    nonfinite = tuple(name for (name, _), flag in zip(_Condition._fields_, result.nonfinite) if flag)
    return codes, tuple(map(bool, flags)), tuple(map(bool, result.pressure_exceeded)), nonfinite


def energy_ratio(ratio, tolerance):
    ratio_value = native.scalar(ratio)
    tolerance_value = native.scalar(tolerance)
    if not math.isfinite(ratio_value) or not math.isfinite(tolerance_value):
        return False
    result = _output('energy_ratio', [_Double, _Double], (ratio_value, tolerance_value), _UInt)
    return bool(result.value)


def pressure_square(inlet):
    return _output('pressure_square', [_Double], (inlet,), _Double).value


def outlet_pressure_squared(square, gas_constant, temperature, drag, length):
    return _output('outlet_pressure_squared', [_Double] * 5,
                   (square, gas_constant, temperature, drag, length), _Double).value


def sound_speed(gamma, gas_constant, temperature):
    return _output('sound_speed', [_Double] * 3, (gamma, gas_constant, temperature), _Double).value


def mach_from_sound(speed, sound):
    return _output('mach_from_sound', [_Double] * 2, (speed, sound), _Double).value


def _field_output(name, values, scalars=()):
    packed = native.array(values)
    buffer = np.empty(packed.owner.size, dtype=np.float64)
    _call(name, [_Array, *([_Double] * len(scalars)), _DoubleP, _Size],
          packed.raw, *scalars, _pointer(buffer), buffer.size)
    return buffer.reshape(packed.owner.shape)


def field_temperature_floor(temperature):
    return _field_output('field_temperature_floor', temperature)


def field_sound_speed(temperature, gamma, gas_constant):
    return _field_output('field_sound_speed', temperature, (gamma, gas_constant))


def field_mach_max(speed, sound):
    left, right = native.array(speed), native.array(sound)
    return _output('field_mach_max', [_Array, _Array], (left.raw, right.raw), _Double).value


def pressure_flags(pressure, floor, allowance):
    result = _output('pressure_flags', [_Double, _Double, _Double],
                     (native.scalar(pressure), native.scalar(floor), native.scalar(allowance)), _UInt)
    return int(result.value)


def mach_limit_flags(mach, limit):
    mach_value = native.scalar(mach)
    if not math.isfinite(mach_value):
        return 1
    if isinstance(limit, np.ndarray) and limit.ndim:
        packed = native.array(limit)
        result = _output('mach_limit_array_flags', [_Double, _Array],
                         (mach_value, packed.raw), _UInt)
        if packed.owner.size != 1:
            bool(np.empty(packed.owner.shape, dtype=bool))
        return int(result.value)
    result = _output('mach_limit_flags', [_Double, _Double],
                     (mach_value, native.scalar(limit)), _UInt)
    return int(result.value)


def _box_shape(owners):
    try:
        return np.broadcast_shapes(*(owner.owner.shape for owner in owners))
    except ValueError:
        # The native stage reports shape errors after its earlier arithmetic.
        return (0,)


def _box_array_call(name, values):
    owners = [native.array(value) for value in values]
    shape = _box_shape(owners)
    output = np.empty(shape, dtype=np.float64)
    target = native.array(output)
    _call(name, [_Array] * len(owners) + [ct.POINTER(_Array)],
          *(owner.raw for owner in owners), ct.byref(target.raw))
    return output


def _has_array_operand(values):
    return any(isinstance(value, (np.ndarray, list, tuple)) and np.ndim(value) > 0 for value in values)


def box_density_length(density, length):
    values = (density, length)
    if _has_array_operand(values):
        return _box_array_call('box_density_length_array', values)
    result = _output('box_density_length', [_Double] * 2,
                     (native.scalar(density), native.scalar(length)), _Double)
    return result.value


def box_bulk_mass(density_length, height, depth):
    values = (density_length, height, depth)
    if _has_array_operand(values):
        return _box_array_call('box_bulk_mass_array', values)
    result = _output('box_bulk_mass', [_Double] * 3,
                     (native.scalar(density_length), native.scalar(height), native.scalar(depth)), _Double)
    return result.value


def box_solid_mass(bulk_mass, epsilon):
    values = (bulk_mass, epsilon)
    if _has_array_operand(values):
        return _box_array_call('box_solid_mass_array', values)
    result = _output('box_solid_mass', [_Double] * 2,
                     (native.scalar(bulk_mass), native.scalar(epsilon)), _Double)
    return result.value
