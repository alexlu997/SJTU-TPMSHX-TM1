import warnings

import numpy as np

from . import _native_geometry
from ._native_continuous import _call
from ._native_values import real_scalar
from tm1.data_types.numeric_inputs import reject_boolean

def _scalar(value):
    return real_scalar(value, allow_nonfinite=True)

def _scalars(values):
    return [_scalar(value) for value in values]

def _array(value):
    if not isinstance(value, np.ndarray):
        reject_boolean(value)
    values = np.asarray(value)
    if values.dtype.kind not in 'fiu':
        raise TypeError(f'sigmoid fields require real coordinates and layers, got {values.dtype}')
    if values.ndim == 0:
        return np.asarray(values, dtype=np.float64)
    return np.ascontiguousarray(values, dtype=np.float64)

def _exp_warnings(flags):
    mode = np.geterr()['over']
    for overflow in flags:
        if overflow and mode == 'warn':
            warnings.warn('overflow encountered in exp', RuntimeWarning, stacklevel=3)
        elif overflow and mode == 'raise':
            raise FloatingPointError('overflow encountered in exp')

def _output(result, shape):
    result = result.reshape(shape)
    return result[()] if result.ndim == 0 else result

def values(x, center, width):
    source = _array(x)
    result = np.empty(source.size)
    flags = _call('sigmoid_values', _native_geometry._module().sigmoid_values, source, _scalar(center), _scalar(width), result)
    _exp_warnings(flags)
    return _output(result, source.shape)

def blend(x, boundaries, layers, width):
    boundaries, layers = tuple(boundaries), tuple(layers)
    if not layers or len(boundaries) != len(layers) - 1:
        raise ValueError('incorrect sigmoid layer count')
    if not boundaries and hasattr(layers[0], 'copy'):
        return _array(layers[0]).copy()
    arrays = [_array(value) if hasattr(value, 'copy') else np.broadcast_to(_scalar(value), np.shape(x))
              for value in layers]
    original_x = _array(x)
    inputs = np.broadcast_arrays(original_x, *arrays)
    source = np.ascontiguousarray(inputs[0])
    packed = np.stack([np.ascontiguousarray(value).ravel() for value in inputs[1:]])
    result = np.empty(source.size)
    flags = _call('sigmoid_blend', _native_geometry._module().sigmoid_blend, source, _scalars(boundaries), packed, _scalar(width), result)
    _exp_warnings(flags)
    if not source.size and original_x.size:
        for boundary in boundaries:
            values(original_x, boundary, width)
    return _output(result, source.shape)

def field(x, y, inlet, outlet, uniform, boundaries, width_x, width_y):
    boundaries = tuple(boundaries)
    original_x, original_y = _array(x), _array(y)
    x, y = (value if value.ndim == 0 else np.ascontiguousarray(value)
            for value in np.broadcast_arrays(original_x, original_y))
    inlet = _scalars(inlet[row][column] for row in range(3) for column in range(3))
    outlet = _scalars(outlet[row][column] for row in range(3) for column in range(3))
    result = np.empty(x.size)
    flags = _call('sigmoid_field', _native_geometry._module().sigmoid_field, x, y, inlet, outlet, _scalar(uniform), _scalars(boundaries),
                  _scalar(width_x), _scalar(width_y), result)
    _exp_warnings(flags)
    if not x.size:
        if original_x.size:
            values(original_x, 1.0 / 3, width_x)
            values(original_x, 2.0 / 3, width_x)
        if original_y.size:
            for boundary in boundaries:
                values(original_y, boundary, width_y)
    return _output(result, x.shape)

def clip(values, lower, upper):
    source = _array(values)
    result = np.empty(source.size)
    _call('clip', _native_geometry._module().clip, source, _scalar(lower), _scalar(upper), result)
    return _output(result, source.shape)
