import os
import warnings

import numpy as np

from . import extensions
from ._native_values import _OPERATIONS, _normalize_float64 as array, _normalize_int32 as labels

__all__ = ['array', 'labels', 'scalar', 'notify', 'check', 'call']

def scalar(value):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f'native result scalar requires a real number, got {type(value).__name__}')
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if isinstance(value, np.ndarray):
        if value.ndim:
            raise TypeError('native result scalar requires a scalar or a zero-dimensional array')
        if value.dtype.kind not in ('i', 'u', 'f'):
            raise TypeError(f'native result scalar requires a real number, got {value.dtype}')
        return float(value[()])
    raise TypeError(f'native result scalar requires a real number, got {type(value).__name__}')

def notify(events, *, stacklevel=4):
    categories = ((1, 'divide by zero'), (2, 'overflow'), (8, 'invalid value'))
    for flags, operation, scalar_event in events:
        name = _OPERATIONS[operation]
        if scalar_event and operation in (1, 2, 3, 4, 5, 8):
            name = 'scalar ' + name
        for flag, label in categories:
            if flags & flag:
                warnings.warn(f'{label} encountered in {name}', RuntimeWarning, stacklevel=stacklevel)

def check(status, cause, error_number, message):
    if not status:
        return
    text = message or f'native result failed with status {status}'
    if status == 1:
        raise ValueError(text)
    if status == 2:
        raise MemoryError(text)
    if status == 4:
        exception = {1: ZeroDivisionError, 2: OverflowError, 3: ValueError, 4: TypeError, 5: IndexError}.get(
            cause)
        if exception is None:
            raise RuntimeError('native result returned an invalid numerical cause')
        if error_number and exception is OverflowError:
            raise OverflowError(error_number, os.strerror(error_number))
        raise exception(text)
    raise RuntimeError(text)

_RESULT_DISPATCH = {
    'array_checks': lambda m: m.array_checks,
    'box_bulk_mass': lambda m: m.box_bulk_mass,
    'box_bulk_mass_array': lambda m: m.box_bulk_mass_array,
    'box_density_length': lambda m: m.box_density_length,
    'box_density_length_array': lambda m: m.box_density_length_array,
    'box_solid_mass': lambda m: m.box_solid_mass,
    'box_solid_mass_array': lambda m: m.box_solid_mass_array,
    'capture_area': lambda m: m.capture_area,
    'capture_area_weights': lambda m: m.capture_area_weights,
    'collect_range': lambda m: m.collect_range,
    'energy_ratio': lambda m: m.energy_ratio,
    'field_mach_max': lambda m: m.field_mach_max,
    'field_sound_speed': lambda m: m.field_sound_speed,
    'field_temperature_floor': lambda m: m.field_temperature_floor,
    'final_condition': lambda m: m.final_condition,
    'mach_from_sound': lambda m: m.mach_from_sound,
    'mach_limit_array_flags': lambda m: m.mach_limit_array_flags,
    'mach_limit_flags': lambda m: m.mach_limit_flags,
    'outlet_pressure_squared': lambda m: m.outlet_pressure_squared,
    'parameter_bounds': lambda m: m.parameter_bounds,
    'phase2a': lambda m: m.phase2a,
    'pressure_face': lambda m: m.pressure_face,
    'pressure_flags': lambda m: m.pressure_flags,
    'pressure_ratio': lambda m: m.pressure_ratio,
    'pressure_square': lambda m: m.pressure_square,
    'query': lambda m: m.query,
    'range_values': lambda m: m.range_values,
    'scalar_samples': lambda m: m.scalar_samples,
    'sound_speed': lambda m: m.sound_speed,
    'source_bounds': lambda m: m.source_bounds,
    'zone_cv': lambda m: m.zone_cv,
    'zone_maximum': lambda m: m.zone_maximum,
    'zone_mean': lambda m: m.zone_mean,
    'zone_minimum': lambda m: m.zone_minimum,
    'zone_power_two': lambda m: m.zone_power_two,
    'zone_speed_from_squared': lambda m: m.zone_speed_from_squared,
    'zone_spread': lambda m: m.zone_spread,
    'zone_std': lambda m: m.zone_std,
    'zone_temperatures': lambda m: m.zone_temperatures,
}

def call(name, *arguments, stacklevel=4):
    resolver = _RESULT_DISPATCH.get(name)
    if resolver is None:
        raise ValueError(f'unknown native result entry: {name!r}')
    function = resolver(extensions.load('result').module)
    value, events, status, cause, error_number, _, message = function(*arguments)
    notify(events, stacklevel=stacklevel)
    check(status, cause, error_number, message)
    return value

def zone_report(zones, rows, x, y):
    stats = []
    for (name, length, wall), (cells, mean, deviation, minimum, maximum) in zip(zones, rows):
        item = dict(name=name, n_cells=cells)
        if cells:
            item.update(L_mm=length, t_mm=wall)
            for phase, name in enumerate(('Ta', 'Tb', 'Ts')):
                item[name + '_mean'] = mean[phase]
                item[name + '_std'] = deviation[phase]
                if phase < 2:
                    item[name + '_min'] = minimum[phase]
                    item[name + '_max'] = maximum[phase]
        stats.append(item)
    return stats, list(x), list(y)
