"""Normalize native float64 scalars, arrays, and integer counts."""
import math
import operator
import struct

import numpy as np

from tm1.data_types.numeric_inputs import reject_boolean

_SIZE_MAX = (1 << (struct.calcsize('N') * 8)) - 1


# The order matches tpmshx::Topology in the C++ interface.
TOPOLOGIES = ('Diamond', 'Gyroid')
TOPOLOGY_CODES = {name: index for index, name in enumerate(TOPOLOGIES)}


def geometry_topology(name):
    try:
        return TOPOLOGY_CODES[name]
    except (KeyError, TypeError) as error:
        raise ValueError(f'TPMS geometry supports Diamond and Gyroid only: {name!r}') from error


def bounded_index(value, maximum, error, *, minimum=0):
    value = count(value, name='count')
    if not minimum <= value <= maximum:
        raise ValueError(error)
    return value


def grid_count(value):
    return bounded_index(value, _SIZE_MAX, 'grid count must be within size_t')


def real_scalar(value, *, name='value', allow_nonfinite=False):
    """Return one real number as a Python float.

    Raw numerical kernels set allow_nonfinite so that NaN and Inf propagate.
    """
    if isinstance(value, np.ndarray):
        if value.ndim:
            raise TypeError(f'{name} must be a real scalar, not an array')
        value = value[()]
    if (isinstance(value, (bool, np.bool_, complex, np.complexfloating, str, bytes))
            or not isinstance(value, (int, float, np.integer, np.floating))):
        raise TypeError(f'{name} must be a real number, got {type(value).__name__}')
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f'{name} is outside the float64 range') from error
    if not allow_nonfinite and not math.isfinite(result):
        raise ValueError(f'{name} must be finite, got {result}')
    return result


def real_array(value, *, name='values', allow_nonfinite=False):
    """Return a C-contiguous float64 copy of a real array."""
    if not isinstance(value, np.ndarray):
        reject_boolean(value)
    array = np.asarray(value)
    if array.dtype.kind not in 'fiu':
        raise TypeError(f'{name} must contain real numbers, got {array.dtype}')
    try:
        result = np.array(array, dtype=np.float64, order='C', copy=True)
    except OverflowError as error:
        raise ValueError(f'{name} is outside the float64 range') from error
    if not allow_nonfinite and not np.isfinite(result).all():
        raise ValueError(f'{name} must be finite')
    return result


def count(value, *, name='count'):
    """Return a non-boolean integer count."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f'{name} must be an integer, not bool')
    return operator.index(value)


_OPERATIONS = {1: 'add', 2: 'subtract', 3: 'multiply', 4: 'divide', 5: 'power', 6: 'log',
               7: 'exp', 8: 'cast', 9: 'log10', 10: 'sqrt', 11: 'reduce', 12: 'absolute',
               13: 'maximum', 14: 'minimum', 15: 'square'}

_FLOAT64 = np.dtype(np.float64)
_INT32 = np.dtype(np.int32)
_INT32_INFO = np.iinfo(np.int32)


def _normalize_float64(value):
    if not isinstance(value, np.ndarray):
        reject_boolean(value)
    if isinstance(value, (int, float)):
        return np.array(float(value), dtype=_FLOAT64)
    arr = np.asarray(value)
    if arr.dtype.kind not in ('i', 'u', 'f'):
        raise TypeError(f'native result buffers require real numeric data, got {arr.dtype}')
    if (type(arr) is np.ndarray and arr.dtype == _FLOAT64 and arr.dtype.isnative
            and arr.flags['C_CONTIGUOUS'] and arr.flags['ALIGNED']):
        return arr
    return np.array(arr, dtype=_FLOAT64, order='C', copy=True, subok=False)


def _normalize_int32(value):
    if not isinstance(value, np.ndarray):
        reject_boolean(value)
    if isinstance(value, int):
        if not _INT32_INFO.min <= value <= _INT32_INFO.max:
            raise ValueError('native result labels must fit in int32')
        return np.array(value, dtype=_INT32)
    arr = np.asarray(value)
    if arr.dtype.kind not in ('i', 'u'):
        raise TypeError(f'native result labels require integer data, got {arr.dtype}')
    if arr.size:
        if arr.dtype.kind == 'u':
            if int(arr.max()) > _INT32_INFO.max:
                raise ValueError('native result labels must fit in int32')
        elif int(arr.min()) < _INT32_INFO.min or int(arr.max()) > _INT32_INFO.max:
            raise ValueError('native result labels must fit in int32')
    if (type(arr) is np.ndarray and arr.dtype == _INT32 and arr.dtype.isnative
            and arr.flags['C_CONTIGUOUS'] and arr.flags['ALIGNED']):
        return arr
    return np.array(arr, dtype=_INT32, order='C', copy=True, subok=False)
