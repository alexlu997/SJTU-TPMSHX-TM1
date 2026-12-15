"""Adapt property data and error policy for the native preparation extension."""
from collections import namedtuple
import sys
import warnings

import numpy as np

from tm1.data_types.numeric_inputs import reject_boolean
from . import extensions
from ._native_diagnostics import native_error
from ._native_values import count, geometry_topology, real_scalar


_EVENTS = 32
_SIZE_T_MAX = sys.maxsize * 2 + 1
GEOMETRY_CACHE, CO2_CACHE, SCO2_CACHE = range(3)

_Failure = namedtuple('_Failure',
                      'reason input index first_t_index first_p_index temperature pressure detail')


class StateError(ValueError):
    """Carry native state diagnostics to the original public error context."""
    def __init__(self, status, text, failure):
        super().__init__(text)
        self.status, self.failure = status, failure


def _module():
    return extensions.load('preparation').module


def _operation(name):
    version = 2 if name == 'co2_pt' else 1
    return f'tpmshx_preparation_{name}_v{version}'


def _call_fn(native_fn, name, *arguments, geometry=None):
    status, text, failure_data, value = native_fn(*arguments)
    if not status:
        return value
    reason, inp, index, first_t, first_p, temp, press, detail, fp_cause, fp_events, cause_text = failure_data
    _floating_events(fp_events)
    operation = _operation(name)
    if geometry is not None and status == 1 and reason:
        raise_geometry_error(operation, reason, *geometry, text)
    problem = native_error('preparation', operation, status, text,
                           cause=fp_cause, events=tuple(fp_events))
    if status in (10, 11, 12):
        failure = _Failure(reason, inp, index, first_t, first_p, temp, press, detail)
        state = StateError(status, text, failure)
        state.diagnostic = problem.diagnostic
        state.native_cause = cause_text if cause_text is not None else text
        raise state
    raise problem


def _call(name, *arguments, geometry=None):
    return _call_fn(getattr(_module(), name), name, *arguments, geometry=geometry)


def property_backend():
    """Return the compiled CoolProp (version, gitrevision) from the preparation extension."""
    return tuple(_call('property_backend'))


def _operand(value):
    """Normalize one real property operand; NaN and Inf propagate."""
    if not isinstance(value, np.ndarray):
        reject_boolean(value)
    if np.ndim(value) == 0:
        return np.asarray(real_scalar(value, allow_nonfinite=True))
    array = np.asarray(value)
    if array.dtype.kind not in 'fiu':
        raise TypeError(f'property operands must contain real numbers, got {array.dtype}')
    return array


def _ufunc_shape_error(*shapes):
    text = ' '.join('(' + ','.join(map(str, shape)) + (',' if len(shape) == 1 else '') + ')'
                    for shape in shapes)
    return ValueError(f'operands could not be broadcast together with shapes {text} ')


def _inputs(values, *, ufunc_shapes=False):
    arrays = [_operand(value) for value in values]
    try:
        broadcast = np.broadcast_arrays(*arrays)
    except ValueError:
        if ufunc_shapes:
            raise _ufunc_shape_error(*(item.shape for item in arrays)) from None
        raise
    buffers = [np.ascontiguousarray(value.reshape(-1), dtype=np.float64) for value in broadcast]
    return broadcast[0].shape, buffers


def _restore(values, events, shape):
    _floating_events(events)
    result = values.reshape(shape)
    return result if shape else float(result[()])


_OPERATIONS = {1: 'add', 2: 'subtract', 3: 'multiply', 4: 'divide',
               5: 'power', 6: 'log', 7: 'exp'}
_FLAGS = ((2, 'divide', 'divide by zero'), (4, 'over', 'overflow'),
          (8, 'under', 'underflow'), (1, 'invalid', 'invalid value'))


def _floating_events(events, *, warn=None):
    """Replay ordered native FP events with the NumPy 'ignore', 'warn', 'raise' and 'print' modes."""
    policy = np.geterr()
    for encoded in events:
        value = int(encoded)
        if not value:
            continue
        operation = _OPERATIONS.get((value >> 8) & 255, 'operation')
        for flag, category, label in _FLAGS:
            mode = policy[category]
            if not value & flag or mode not in ('warn', 'raise', 'print'):
                continue
            text = f'{label} encountered in {operation}'
            if mode == 'warn':
                if warn is None:
                    warnings.warn(text, RuntimeWarning, stacklevel=4)
                else:
                    warn(text)
            elif mode == 'raise':
                raise FloatingPointError(text)
            else:
                print('Warning: ' + text, file=sys.stderr)


def empirical(getter, temperature, pressure=101325.0):
    values = (temperature, pressure) if getter == 2 else (temperature,)
    shape, buffers = _inputs(values)
    output = np.empty(1 if getter == 7 else buffers[0].size, dtype=np.float64)
    events = _call('empirical', getter, buffers[0], buffers[1] if getter == 2 else None, output)
    return _restore(output, events, () if getter == 7 else shape)


def _derived(name, values, out_count):
    shape, buffers = _inputs(values)
    outputs = [np.empty(buffers[0].size, dtype=np.float64) for _ in range(out_count)]
    events = _call(name, *buffers, *outputs)
    if out_count == 1:
        return _restore(outputs[0], events, shape)
    return tuple(_restore(out, ev, shape) for out, ev in zip(outputs, events))


def reynolds(rho, speed, diameter_m, mu):
    return _derived('reynolds', (rho, speed, diameter_m, mu), 1)


def reynolds_caller():
    """Verify the preparation extension once and return a bound native reynolds callable for one pool."""
    native_fn = _module().reynolds

    def _bound_reynolds(rho, speed, diameter_m, mu):
        shape, buffers = _inputs((rho, speed, diameter_m, mu))
        output = np.empty(buffers[0].size, dtype=np.float64)
        events = _call_fn(native_fn, 'reynolds', *buffers, output)
        return _restore(output, events, shape)

    return _bound_reynolds


_UNPATCHED_REYNOLDS = reynolds


def prandtl(mu, cp, k):
    return _derived('prandtl', (mu, cp, k), 1)


def surface_transfer(nu, k, diameter_m):
    return _derived('surface_transfer', (nu, k, diameter_m), 1)


def inlet_re_pr(rho, mu, k, cp, speed, diameter_m):
    return _derived('inlet_re_pr', (rho, mu, k, cp, speed, diameter_m), 2)


def inlet_transfer(nu, k, diameter_m, area_density, epsilon_side):
    return _derived('inlet_transfer', (nu, k, diameter_m, area_density, epsilon_side), 3)


def volumetric_transfer(surface_coefficient, area_density):
    return _derived('volumetric_transfer', (surface_coefficient, area_density), 1)


def pore_conductivity(epsilon, k):
    return _derived('pore_conductivity', (epsilon, k), 1)


def paired_state(name, temperature, pressure):
    shape, buffers = _inputs((temperature, pressure))
    _call(name, buffers[0], buffers[1])
    return shape, buffers


_CacheInfo = namedtuple('CacheInfo', 'hits misses maxsize currsize')


def cache_controls(cache_id):
    """Attach the cache controls of the selected preparation image."""
    def info():
        return _CacheInfo(*_call('read_cache_info', cache_id))

    def clear():
        _call('clear_cache', cache_id)

    def attach(function):
        function.cache_info = info
        function.cache_clear = clear
        function.cache_parameters = lambda: {'maxsize': info().maxsize, 'typed': False}
        return function
    return attach


def raise_geometry_error(operation, reason, topology, cell, wall, text):
    evidence = dict(topology=topology, L_cell_mm=float(cell), t_wall_mm=float(wall),
                    reason={1: 'cell', 2: 'wall', 3: 'no_pore', 4: 'degenerate'}[reason])
    if reason == 1:
        message = f'{text}, got {cell}'
    elif reason == 2:
        message = f'{text}, got {wall}'
    elif reason == 3:
        message = f"{text} (t={evidence['t_wall_mm']}mm, L={evidence['L_cell_mm']}mm)"
    else:
        message = (f'Degenerate TPMS geometry: {topology} L={cell}mm t={wall}mm '
                   'has no usable pore space. Reduce t or increase L.')
        cause = native_error('preparation', operation, 1, text, **evidence)
        raise native_error('preparation', operation, 1, message, causes=(cause.diagnostic,), **evidence) from cause
    raise native_error('preparation', operation, 1, message, **evidence)


def cached_geometry(topology, cell, wall, resolution):
    output = np.empty(5, dtype=np.float64)
    n = count(resolution, name='N')
    if n < 0 or n > _SIZE_T_MAX:
        raise ValueError('geometry resolution N must be a positive integer within size_t')
    _call('cached_geometry', geometry_topology(topology), real_scalar(cell, allow_nonfinite=True),
          real_scalar(wall, allow_nonfinite=True), n, output, geometry=(topology, cell, wall))
    return output


def cached_co2(temperature, pressure):
    output = np.empty(5, dtype=np.float64)
    _call('cached_co2', real_scalar(temperature, allow_nonfinite=True),
          real_scalar(pressure, allow_nonfinite=True), output)
    return tuple(float(value) for value in output)


def cached_sco2(key, temperature, pressure):
    return float(_call('cached_sco2', key, real_scalar(temperature, allow_nonfinite=True),
                       real_scalar(pressure, allow_nonfinite=True)))


def _check_buffer_format(view):
    fmt = view.format.lstrip('@=<>!')
    if fmt == '?':
        raise TypeError('boolean values are not valid numeric inputs')
    if fmt == 'O':
        _reject_key_booleans(np.asarray(view))


def _reject_key_booleans(value):
    reject_boolean(value)
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            for item in value.flat:
                _reject_key_booleans(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_key_booleans(item)
    elif isinstance(value, memoryview):
        _check_buffer_format(value)
    elif not isinstance(value, (bytes, bytearray, str)):
        try:
            view = memoryview(value)
        except TypeError:
            return
        try:
            _check_buffer_format(view)
        finally:
            view.release()


def co2_pt(keys, temperature, pressure):
    _reject_key_booleans(keys)
    shape, buffers = _inputs((temperature, pressure))
    indices = np.ascontiguousarray(np.asarray(keys, dtype=np.uint32).reshape(-1))
    output = np.empty((len(keys),) + shape, dtype=np.float64)
    _call('co2_pt', buffers[0], buffers[1], indices, output)
    return tuple(output[index] for index in range(len(keys)))


def sco2_validate(temperature, pressure):
    reject_boolean(temperature)
    reject_boolean(pressure)
    first = np.ascontiguousarray(np.asarray(temperature, dtype=np.float64).reshape(-1))
    second = np.ascontiguousarray(np.asarray(pressure, dtype=np.float64).reshape(-1))
    _call('sco2_validate', first, second)


def sco2_scalar_pressure(pressure):
    """Check scalar HP pressure before the original enthalpy conversion."""
    try:
        sco2_validate(np.empty(0, dtype=np.float64), pressure)
    except StateError:
        from tm1.model_configs.model_parameters import load_model_parameters
        lo, hi = load_model_parameters()['sco2']['pressure_range_Pa']
        raise ValueError(f'sCO2 pressure must be within {lo/1e6:g}..{hi/1e6:g} MPa') from None


def sco2_pt(key, temperature, pressure):
    keys = (key,) if isinstance(key, str) else tuple(key)
    shape, buffers = _inputs((temperature, pressure))
    output = np.empty((len(keys),) + shape, dtype=np.float64)
    form = 1 if isinstance(key, str) else 2
    _call('sco2_pt', form, keys, buffers[0], buffers[1], output)
    if not keys and not buffers[0].size:
        # The original empty tuple path fails at this shape operation.
        output.reshape(-1, 0)
    return output[0] if isinstance(key, str) else output


def sco2_hp(enthalpy, pressure, *, scalar=False):
    shape, buffers = _inputs((enthalpy, pressure))
    if scalar:
        return float(_call('sco2_hp_scalar', float(buffers[0][0]), float(buffers[1][0])))
    output = np.empty(shape, dtype=np.float64)
    _call('sco2_hp', buffers[0], buffers[1], output)
    return output


def nu_inputs(route, re, *, pr=None, cell=None, diameter=None, re_floor=10.0):
    if route == 4:
        shape, buffers = _inputs((re, pr, cell, diameter))
        args = (*buffers, None)
    elif route == 1:
        shape, paired = _inputs((re, re_floor), ufunc_shapes=True)
        args = (paired[0], None, None, None, paired[1])
    else:
        shape, buffers = _inputs((re,))
        args = (buffers[0], None, None, None, None)
    output = np.empty(args[0].size, dtype=np.float64)
    extrema = np.empty(4, dtype=np.float64)
    events = _call('nu_inputs', route, *args, output, extrema)
    return _restore(output, events, shape), extrema


def nusselt(route, topology, re, pr, cell=None, diameter=None, *, alpha=1.0):
    values = (re, pr) if route == 2 else (re, pr, cell, diameter)
    shape, buffers = _inputs(values)
    cell_buf, diam_buf = (None, None) if route == 2 else (buffers[2], buffers[3])
    output = np.empty(buffers[0].size, dtype=np.float64)
    events = _call('nu', route, topology, buffers[0], buffers[1], cell_buf, diam_buf,
                   real_scalar(alpha, name='alpha', allow_nonfinite=True), output)
    return _restore(output, events, shape)
