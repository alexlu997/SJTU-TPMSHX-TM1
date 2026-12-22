from types import SimpleNamespace

import numpy as np

from tm1.data_types.numeric_inputs import reject_boolean
from . import extensions
from ._native_diagnostics import native_error
from ._native_values import count, real_scalar

def _module():
    return extensions.load('preparation').module

def _check_status(operation, status, error):
    if status:
        text = error if isinstance(error, str) else error.value.decode('utf-8', errors='replace')
        raise native_error('preparation', operation, status, text or f'native preparation failed with code {status}')

def _scalar(value):
    return real_scalar(value, allow_nonfinite=True)

def _values(value, *, shape=None):
    if not isinstance(value, np.ndarray):
        reject_boolean(value)
    array = np.asarray(value)
    if array.dtype.kind not in 'fiu':
        raise TypeError(f'inlet buffers require real numbers, got {array.dtype}')
    return np.ascontiguousarray(array if shape is None else np.broadcast_to(array, shape), dtype=np.float64).ravel()

def _call(name, fn, *arguments):
    status, message, result = fn(*arguments)
    _check_status(f'tpmshx_preparation_{name}_v1', status, message)
    return result

def capacity_2d(epsilon, opening, geometric, widths, density, depth):
    for item in (epsilon, opening, geometric, widths):
        if not isinstance(item, np.ndarray):
            reject_boolean(item)
    shape = np.broadcast(np.asarray(epsilon), np.asarray(opening), np.asarray(geometric), np.asarray(widths)).shape
    packed = [_values(value, shape=shape) for value in (epsilon, opening, geometric, widths)]
    return float(_call('inlet_capacity_2d', _module().inlet_capacity_2d, *packed, _scalar(density), _scalar(depth)))

def capacity_3d(epsilon, direction, widths1, widths2, opening, density):
    for item in (epsilon, widths1, widths2, opening):
        if not isinstance(item, np.ndarray):
            reject_boolean(item)
    epsilon_arr = np.asarray(epsilon)
    if epsilon_arr.ndim != 3:
        raise ValueError('3D inlet epsilon needs three physical axes')
    face_shape = (np.size(widths1), np.size(widths2))
    e, w1, w2 = (_values(value) for value in (epsilon_arr, widths1, widths2))
    o = _values(opening, shape=face_shape)
    return float(_call('inlet_capacity_3d', _module().inlet_capacity_3d, e, tuple(epsilon_arr.shape),
                       count(direction, name='direction'), w1, w2, o, _scalar(density)))

def inlet_speeds(targets, capacities):
    targets, capacities = tuple(targets), tuple(capacities)
    if len(targets) != len(capacities):
        raise ValueError('inlet target and capacity counts differ')
    packed_targets = np.array([_scalar(value) for value in targets], dtype=np.float64)
    packed_capacities = np.array([_scalar(value) for value in capacities], dtype=np.float64)
    return tuple(_call('inlet_speeds', _module().inlet_speeds, packed_targets, packed_capacities))

def _flag(value, operation):
    code = int(value)
    if code not in (0, 1):
        raise native_error('preparation', operation, 1, 'preparation flag must be zero or one')
    return bool(code)

def quick_design_sections(epsilon, width, length, height, cross):
    packed = tuple(map(_scalar, (epsilon, width, length, height)))
    flag = _flag(cross, 'tpmshx_preparation_quick_design_sections_v1')
    values = _call('quick_design_sections', _module().quick_design_sections, *packed, flag)
    return values[0], length, values[2], width if cross else length

def quick_design_flow(mass_flow, area, density, air):
    packed = tuple(map(_scalar, (mass_flow, area, density)))
    flag = _flag(air, 'tpmshx_preparation_quick_design_flow_v1')
    values = _call('quick_design_flow', _module().quick_design_flow, *packed, flag)
    return values[0], None if air else values[1]

def relative_pressure(pressure_drop, inlet_pressure):
    return float(_call('relative_pressure', _module().relative_pressure, *map(_scalar, (pressure_drop, inlet_pressure))))

def temperature_target(temperature, delta, duty, mass_flow, heat_capacity):
    values = (delta, 0., 0., 0.) if delta is not None else (0., duty, mass_flow, heat_capacity)
    return float(_call('design_temperature_target', _module().design_temperature_target,
                       _scalar(temperature), delta is not None, *map(_scalar, values)))

def cooling_proxy(hot, cold, target, mass_flow):
    return float(_call('design_cooling_proxy', _module().design_cooling_proxy,
                       *map(_scalar, (hot, cold, target, mass_flow)))[0])

def cooling_proxy_needs_target(hot, cold):
    return bool(_call('design_cooling_proxy', _module().design_cooling_proxy,
                      *map(_scalar, (hot, cold, 0., 1.)))[1])

def volume(width, height, length):
    return float(_call('design_volume', _module().design_volume, *map(_scalar, (width, height, length))))

def closure_geometry_ratio(diameter_m, cell_mm):
    for item in (diameter_m, cell_mm):
        if not isinstance(item, np.ndarray):
            reject_boolean(item)
    shape = np.broadcast(np.asarray(diameter_m), np.asarray(cell_mm)).shape
    d, l = (_values(value, shape=shape) for value in (diameter_m, cell_mm))
    output = np.empty(d.size, dtype=np.float64)
    _call('closure_geometry_ratio', _module().closure_geometry_ratio, d, l, output)
    result = output.reshape(shape)
    return result if result.ndim else float(result)

def collect_range(values, lower, upper, *, module=None):
    storage = np.require(reject_boolean(values), dtype=np.float64, requirements=['C', 'A']).ravel()
    target = _module() if module is None else module
    status, message, result = target.collect_range(storage, _scalar(lower), _scalar(upper))
    _check_status('tpmshx_preparation_collect_range_v1', status, message)
    have_finite, minimum, maximum, min_idx, max_idx, low, high, size, nonfinite = result
    return SimpleNamespace(have_finite=int(have_finite), minimum=minimum, maximum=maximum,
                           minimum_index=min_idx, maximum_index=max_idx,
                           low=low, high=high, size=size, nonfinite=nonfinite)
