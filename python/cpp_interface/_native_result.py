"""Normalize result inputs and translate native numerical events and errors."""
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
    """Emit the recorded RuntimeWarnings in operation order."""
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


def call(name, *arguments, stacklevel=4):
    function = getattr(extensions.load('result').module, name)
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
